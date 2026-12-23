"""run_experiment — единственная точка входа (§4.1 п. 1).

Ни один эксперимент не запускается в обход этой функции. Всё, что она делает,
делается одинаково для всех шести лабораторных: сид, устройство, точность,
цикл, замеры, чекпоинт, запись json.
"""

from __future__ import annotations

import os
import time
from uuid import uuid4

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from ..core import config as cfg_mod
from ..core import device as dev_mod
from ..core import metrics as metrics_mod
from ..core import results as results_mod
from ..core import seeding, segmentation
from ..core.registry import build_dataset, build_model, count_params
from .callbacks import Checkpointer, EarlyStopping


class RULMSE(nn.Module):
    def forward(self, pred, target):
        return ((pred.float() - target) / 150).square().mean()


class WeightedBCE(nn.Module):
    def forward(self, pred, target):
        weights = torch.where(target == 1, 0.5, 2.0)
        return nn.functional.binary_cross_entropy_with_logits(pred, target, weight=weights)


_LOSSES = {
    "bbbp_bce": WeightedBCE,
    "seg_ce": segmentation.SegLoss,
    "seg_dice": lambda: segmentation.SegLoss(dice=True),
    "rul_mse": RULMSE,
    "mse": nn.MSELoss,
    "l1": nn.L1Loss,
    "ce": nn.CrossEntropyLoss,
    "bce": nn.BCEWithLogitsLoss,
}

_OPTIMIZERS = {
    "adam": torch.optim.Adam,
    "adamw": torch.optim.AdamW,
    "sgd": torch.optim.SGD,
    "rmsprop": torch.optim.RMSprop,
}


def _resolve_workers(requested: int, dataset_size: int) -> int:
    """Не просим больше воркеров, чем есть ядер, и не плодим их на крошечных
    датасетах: на двенадцати точках накладные расходы больше самой работы.
    """
    cores = os.cpu_count() or 1
    if dataset_size < 512:
        return 0
    return max(0, min(requested, cores))


def _make_loader(dataset, cfg: dict, *, shuffle: bool) -> DataLoader | None:
    if dataset is None:
        return None
    batch_size = min(cfg["train"]["batch_size"], len(dataset))
    workers = _resolve_workers(cfg["num_workers"], len(dataset))
    generator = seeding.make_generator(cfg["seed"])
    sampler = None
    if hasattr(dataset, "batch_sampler"):
        sampler = dataset.batch_sampler(batch_size, generator, shuffle)
    options = dict(batch_sampler=sampler) if sampler is not None else dict(
        batch_size=batch_size, shuffle=shuffle
    )
    return DataLoader(
        dataset,
        **options,
        collate_fn=getattr(dataset, "collate", None),
        num_workers=workers,
        worker_init_fn=seeding.worker_init_fn if workers > 0 else None,
        generator=generator,
        drop_last=False,
        pin_memory=False,
    )


def _run_epoch(model, loader, loss_fn, optimizer, precision, scaler, limit_batches=None, clip_norm=None, regions=False):
    """Одна эпоха. optimizer=None -> режим оценки."""
    training = optimizer is not None
    model.train(training)

    total_loss, total_n = 0.0, 0
    preds, targets = [], []
    matrices = None
    image_mse = False

    with torch.set_grad_enabled(training):
        for i, (x, y) in enumerate(loader):
            if limit_batches is not None and i >= limit_batches:
                break
            inputs = x if isinstance(x, tuple) else (x,)
            x = inputs[0].to(precision.device, non_blocking=True)
            y = y.to(precision.device, non_blocking=True)

            if training:
                optimizer.zero_grad(set_to_none=True)

            with torch.autocast(
                device_type=precision.device.type,
                dtype=precision.dtype,
                enabled=precision.use_amp,
            ):
                out = model(x, *inputs[1:])
                loss = loss_fn(out, y)
                if training and getattr(model, "l1", 0):
                    loss = loss + model.penalty()

            if training:
                if scaler is not None:
                    scaler.scale(loss).backward()
                    if clip_norm:
                        scaler.unscale_(optimizer)
                        nn.utils.clip_grad_norm_(model.parameters(), clip_norm)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    if clip_norm:
                        nn.utils.clip_grad_norm_(model.parameters(), clip_norm)
                    optimizer.step()

            batch_n = y.size(0)
            total_loss += loss.item() * batch_n
            total_n += batch_n
            if isinstance(loss_fn, segmentation.SegLoss):
                matrices = segmentation.update(matrices, out, y, regions)
                continue
            if isinstance(loss_fn, nn.MSELoss) and y.ndim == 4:
                image_mse = True
                continue
            preds.append(out.detach().float().cpu().numpy())
            targets.append(y.detach().cpu().numpy())

    if image_mse:
        # Изображения одного размера. Не храним все пиксели эпохи в памяти.
        mse = total_loss / total_n
        return mse, {"rmse": mse**0.5, "psnr": float(-10 * np.log10(max(mse, 1e-10)))}, None
    if matrices is not None:
        return total_loss / max(total_n, 1), segmentation.scores(matrices), None
    return (
        total_loss / max(total_n, 1),
        np.concatenate(preds),
        np.concatenate(targets),
    )


def _metric(name, pred, true):
    return pred[name] if isinstance(pred, dict) else metrics_mod.compute(name, pred, true)


def run_experiment(cfg: dict, *, verbose: bool = True) -> dict:
    cfg = cfg_mod.apply_smoke(cfg)
    run_id = cfg_mod.run_id(cfg)
    tcfg = cfg["train"]

    seeding.seed_everything(cfg["seed"])
    device = dev_mod.resolve_device(cfg["device"])
    precision = dev_mod.precision_policy(device, amp_allowed=cfg["amp"])
    dev_mod.reset_peak_memory(device)

    if device.type == "cpu":
        torch.set_num_threads(min(8, torch.get_num_threads()))

    bundle = build_dataset(cfg)
    train_loader = _make_loader(bundle.train, cfg, shuffle=tcfg.get("shuffle", True))
    val_loader = _make_loader(bundle.val, cfg, shuffle=False)
    test_loader = None
    if cfg.get("evaluate_test", True) and not (cfg["smoke"] and cfg["data"]["name"] in ("pet37", "reuters", "fd001", "pet_masks", "fire_masks")):
        test_loader = _make_loader(bundle.test, cfg, shuffle=False)
    train_eval = (_make_loader(bundle.meta["train_eval"], cfg, shuffle=False)
                  if "train_eval" in bundle.meta else train_loader)

    model = build_model(cfg, bundle.meta).to(device)
    if cfg["model"]["name"] == "pix2pix":
        from .pix2pix import run_steps

        return run_steps(cfg, bundle, model, precision, verbose)
    loss_fn = _LOSSES[tcfg["loss"]]()
    params = model.optimizer_groups(tcfg["encoder_lr"]) if "encoder_lr" in tcfg else model.parameters()
    optimizer = _OPTIMIZERS[tcfg["optimizer"]](params, lr=tcfg["lr"], **tcfg.get("optimizer_options", {}))
    scaler = torch.amp.GradScaler(device.type) if precision.use_scaler else None

    metric_name = tcfg["metric"]
    metric_mode = tcfg["metric_mode"]

    history: dict[str, list] = {"x_unit": tcfg["log_unit"], "x": [], "loss": []}
    if val_loader is not None:
        history["val_loss"] = []
        history[f"val_{metric_name}"] = []
    history[f"train_{metric_name}"] = []

    # ---- возобновление (§4.1 п. 6) -------------------------------------------
    ckpt = Checkpointer(run_id, every=tcfg["checkpoint_every"])
    start_epoch, resumed_from = 0, 0
    checkpoint_used = False
    if not cfg["smoke"] and cfg["resume"] and ckpt.exists():
        payload = ckpt.load(model, optimizer, scaler, map_location=device)
        checkpoint_used = True
        start_epoch = payload["epoch"]
        resumed_from = start_epoch
        history = payload["history"]
        if verbose:
            print(f"[{run_id}] продолжаем с эпохи {start_epoch}")

    stopper = None
    if tcfg["early_stopping"] and val_loader is not None:
        stopper = EarlyStopping(mode=metric_mode, **tcfg["early_stopping"])

    if resumed_from:
        if stopper and payload.get("stopper"):
            vars(stopper).update(payload["stopper"])
        if "shuffle_state" in payload:
            train_loader.generator.set_state(payload["shuffle_state"].cpu())

    phase = tcfg.get("finetune")
    limit = tcfg.get("limit_batches")
    started = time.perf_counter()
    epoch = start_epoch

    for epoch in range(start_epoch + 1, tcfg["epochs"] + 1):
        if phase and epoch == max(start_epoch, phase["after"]) + 1:
            model.unfreeze(phase["first"])
            for group in optimizer.param_groups:
                if "encoder_lr" not in tcfg or group.get("encoder"):
                    group["lr"] = phase["lr"]
        train_loss, tr_pred, tr_true = _run_epoch(
            model, train_loader, loss_fn, optimizer, precision, scaler, limit, tcfg.get("clip_norm")
        )
        history["x"].append(epoch)
        history["loss"].append(train_loss)
        history[f"train_{metric_name}"].append(
            _metric(metric_name, tr_pred, tr_true)
        )

        if val_loader is not None:
            val_loss, va_pred, va_true = _run_epoch(
                model, val_loader, loss_fn, None, precision, None, limit
            )
            val_metric = _metric(metric_name, va_pred, va_true)
            history["val_loss"].append(val_loss)
            history[f"val_{metric_name}"].append(val_metric)
            if stopper is not None and stopper.step(val_metric, epoch, model):
                if verbose:
                    print(f"[{run_id}] ранняя остановка на эпохе {epoch}")
                break

        if not cfg["smoke"] and ckpt.should_save(epoch) and epoch < tcfg["epochs"]:
            checkpoint_used = True
            ckpt.save(
                epoch=epoch, model=model, optimizer=optimizer,
                scaler=scaler, history=history,
                extra={"stopper": vars(stopper) if stopper else None,
                       "shuffle_state": train_loader.generator.get_state()},
            )

    if stopper is not None:
        stopper.restore(model)

    wall_time = time.perf_counter() - started

    # ---- финальная оценка -----------------------------------------------------
    final: dict[str, float] = {}
    for split, loader in (("train", train_eval), ("val", val_loader), ("test", test_loader)):
        if loader is None:
            continue
        loss_value, pred, true = _run_epoch(
            model, loader, loss_fn, None, precision, None, limit, regions=split != "train"
        )
        if isinstance(pred, dict):
            final.update({f"{split}_{k}": v for k, v in pred.items()})
        if metric_name == "roc_auc":
            final[f"{split}_accuracy"] = float(((pred >= 0) == true).mean())
        if cfg["data"]["name"] == "cora":
            final[f"{split}_macro_f1"] = metrics_mod.macro_f1(pred, true)
        if tcfg["loss"] == "rul_mse":
            final[f"{split}_mae"] = metrics_mod.mae(pred,true)
            if split == "test":
                diff = pred.astype(np.float64) - true
                final["test_nasa_score"] = float(np.expm1(np.where(diff < 0, -diff / 13, diff / 10)).sum())
        final[f"{split}_loss"] = loss_value
        final[f"{split}_{metric_name}"] = _metric(metric_name, pred, true)

    if cfg.get("save_weights") and not cfg["smoke"]:
        ckpt.dir.mkdir(parents=True, exist_ok=True)
        weights = ckpt.dir / "best.pt"
        if weights.exists():
            weights = ckpt.dir / f"best-{uuid4().hex}.pt"
        torch.save(model.state_dict(), weights)

    record = results_mod.RunRecord(
        exp_id=cfg["exp_id"],
        name=cfg.get("name", cfg["exp_id"]),
        seed=cfg["seed"],
        config_hash=cfg_mod.config_hash(cfg),
        data={"name": cfg["data"]["name"], **bundle.sizes(), **bundle.meta.get("audit", {})},
        model={"name": cfg["model"]["name"], **count_params(model)},
        train={
            **({"weights": weights.name} if cfg.get("save_weights") and not cfg["smoke"] else {}),
            "epochs_run": epoch,
            "epochs_planned": tcfg["epochs"],
            "early_stopped": bool(stopper and stopper.stopped),
            "best_epoch": stopper.best_epoch if stopper else None,
            "wall_time_s": round(wall_time, 2),
            "wall_time_per_epoch_s": round(wall_time / max(epoch - start_epoch, 1), 3),
            "peak_mem_mb": dev_mod.peak_memory_mb(device),
            "resumed_from_step": resumed_from,
        },
        metrics=final,
        history=history,
        env={
            **results_mod.base_env(),
            "device": device.type,
            "device_name": dev_mod.device_name(device),
            "host": dev_mod.detect_host(),
            "precision": precision.label,
            "num_workers": _resolve_workers(cfg["num_workers"], len(bundle.train)),
        },
        config=cfg,
    )

    path = results_mod.save(record, run_id, smoke=cfg["smoke"])
    # Сохраняем последний чекпоинт для разбора, не подхватываем его повторно.
    if checkpoint_used:
        ckpt.path.rename(ckpt.dir / f"completed-{uuid4().hex}.pt")

    if verbose:
        summary = "  ".join(f"{k}={v:.4f}" for k, v in final.items())
        print(f"[{run_id}] {summary}  ({wall_time:.1f} c, {precision.label}, {device.type})")
        display = path.relative_to(results_mod.REPO_ROOT) if path.is_relative_to(results_mod.REPO_ROOT) else path
        print(f"    -> {display}")

    return record.to_dict()
