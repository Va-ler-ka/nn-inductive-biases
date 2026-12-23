"""ЛР5. Парный шаг G и D, EMA и возобновление обеих траекторий."""

import copy
import math
import time
from uuid import uuid4

import torch
from torch.utils.data import DataLoader, Subset

from ..core import device as dev, results
from ..core.config import config_hash, run_id
from ..core.registry import count_params
from ..data.pix2pix import train_pair
from ..models.pix2pix import generator_loss, discriminator_loss
from .callbacks import Checkpointer


class StatePair:
    """Интерфейс Checkpointer для пары оптимизаторов или скейлеров."""

    def __init__(self, g, d):
        self.g, self.d = g, d

    def state_dict(self):
        return {"G": self.g.state_dict(), "D": self.d.state_dict()}

    def load_state_dict(self, state):
        self.g.load_state_dict(state["G"])
        self.d.load_state_dict(state["D"])


def train_step(models, opt, scalers, x, y, precision):
    g, d = models["G"], models["D"]
    g.train()
    d.train()
    opt.g.zero_grad(set_to_none=True)
    opt.d.zero_grad(set_to_none=True)
    # Отдельные контексты без кэша. У D сначала отключены градиенты весов,
    # затем включены для собственного шага. Обе сети видят одни и те же веса.
    with torch.autocast(
        x.device.type, precision.dtype, enabled=precision.use_amp, cache_enabled=False
    ):
        fake = g(x)
        d.requires_grad_(False)
        try:
            for_g = d(x, fake)
        finally:
            d.requires_grad_(True)
        real = d(x, y)
        generated = d(x, fake.detach())
    loss_g, gan, l1 = generator_loss(for_g.float(), fake.float(), y)
    loss_d = discriminator_loss(real.float(), generated.float())
    scalers.g.scale(loss_g).backward()
    scalers.d.scale(loss_d).backward()
    scalers.g.step(opt.g)
    scalers.d.step(opt.d)
    scalers.g.update()
    scalers.d.update()
    return torch.stack([loss_g, loss_d, gan, l1]).detach()


@torch.no_grad()
def val_l1(model, dataset, precision):
    # Dropout включён, последовательность масок фиксирована для G и EMA.
    device = precision.device
    total = torch.zeros((), device=device)
    with torch.random.fork_rng(devices=[torch.cuda.current_device()] if precision.is_cuda else []):
        torch.manual_seed(12345)
        for x, y in DataLoader(dataset, batch_size=16):
            x, y = [t.to(device).float() / 127.5 - 1 for t in (x, y)]
            with torch.autocast(device.type, precision.dtype, enabled=precision.use_amp):
                fake = model(x)
            total += (fake.float() - y).abs().mean((1, 2, 3)).sum()
    return total.item() / len(dataset)


def save_weights(directory, model, step, label):
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{label}-{step}-{uuid4().hex[:8]}.pt"
    torch.save(model.state_dict(), path)
    return path.name


def run_steps(cfg, bundle, models, precision, verbose):
    t = cfg["train"]
    if (
        t["batch_size"] != 1
        or t["optimizer"] != "adam"
        or t["loss"] != "pix2pix"
        or t["metric"] != "l1"
    ):
        raise ValueError("Для ЛР5 нужны пакет 1, Adam, потери pix2pix и выбор по L1")
    if min(t[k] for k in ("steps", "validate_every", "checkpoint_every", "log_every")) < 1:
        raise ValueError("Шаги и интервалы должны быть положительными")
    smoke = cfg["smoke"]
    device = precision.device
    rid = run_id(cfg)
    ckpt = Checkpointer(rid, every=t["checkpoint_every"])
    opt = StatePair(
        *(
            torch.optim.Adam(models[k].parameters(), lr=t["lr"], betas=(0.5, 0.999))
            for k in ("G", "D")
        )
    )
    scalers = StatePair(
        *(torch.amp.GradScaler(device.type, enabled=precision.use_scaler) for _ in range(2))
    )
    models["ema"] = copy.deepcopy(models["G"]).requires_grad_(False)
    val = Subset(bundle.val, [0, 1]) if smoke else bundle.val
    keys = ["loss", "disc_loss", "gan", "l1"]
    history = {
        "x_unit": "step",
        "x": [],
        "val_steps": [],
        "val_l1": [],
        "val_ema_l1": [],
        **{k: [] for k in keys},
    }
    start = 0
    best_path = None
    if not smoke and not cfg["resume"] and ckpt.exists():
        # При запуске с нуля оставляем незаконченный эксперимент доступным.
        ckpt.path.rename(ckpt.dir / f"interrupted-{uuid4().hex}.pt")
    resumed = False
    if not smoke and cfg["resume"] and ckpt.exists():
        state = ckpt.load(models, opt, scalers, device)
        start, history, best_path = state["epoch"], state["history"], state["best_path"]
        resumed = True
        del state
    began = time.perf_counter()
    pending = []
    for step in range(start + 1, t["steps"] + 1):
        x, y = train_pair(bundle.train, step - 1, cfg["seed"])
        pending.append(train_step(models, opt, scalers, x.to(device), y.to(device), precision))
        with torch.no_grad():
            decay = min(t["ema_decay"], (1 + step) / (10 + step))
            for avg, current in zip(models["ema"].parameters(), models["G"].parameters()):
                avg.lerp_(current, 1 - decay)
        last = step == t["steps"]
        checkpoint = not smoke and not last and ckpt.should_save(step)
        if last or step % t["log_every"] == 0 or checkpoint:
            means = torch.stack(pending).mean(0).tolist()
            if not all(map(math.isfinite, means)):
                raise FloatingPointError((rid, step))
            history["x"].append(step)
            for k, v in zip(keys, means):
                history[k].append(v)
            pending.clear()
        if last or step % t["validate_every"] == 0:
            g, ema = [val_l1(models[k], val, precision) for k in ("G", "ema")]
            if not math.isfinite(g + ema):
                raise FloatingPointError((rid, step))
            if not smoke and g < min(history["val_l1"], default=math.inf):
                best_path = save_weights(ckpt.dir, models["G"], step, "best")
            history["val_steps"].append(step)
            history["val_l1"].append(g)
            history["val_ema_l1"].append(ema)
            if verbose:
                print(f"{rid}  {step}/{t['steps']}  L1 {g:.5f}  EMA {ema:.5f}", flush=True)
        if checkpoint:
            ckpt.save(
                epoch=step,
                model=models,
                optimizer=opt,
                scaler=scalers,
                history=history,
                extra={"best_path": best_path},
            )
    elapsed = time.perf_counter() - began
    weights = (
        {}
        if smoke
        else dict(best=best_path, last=save_weights(ckpt.dir, models["G"], step, "last-G"))
    )
    best = min(history["val_l1"])
    record = results.RunRecord(
        exp_id=cfg["exp_id"],
        name=cfg["name"],
        seed=cfg["seed"],
        config_hash=config_hash(cfg),
        data={**bundle.sizes(), "name": cfg["data"]["source"], "n_val_evaluated": len(val)},
        model={
            "name": "pix2pix",
            "params_trainable": sum(
                count_params(models[k])["params_trainable"] for k in ("G", "D")
            ),
            "params_G": count_params(models["G"])["params_total"],
            "params_D": count_params(models["D"])["params_total"],
        },
        train={
            "steps_run": step,
            "steps_planned": t["steps"],
            "resumed_from_step": start,
            "weights": weights,
            "best_step": history["val_steps"][history["val_l1"].index(best)],
            "wall_time_s": round(elapsed, 2),
            "peak_mem_mb": dev.peak_memory_mb(device),
        },
        metrics={
            "val_l1": best,
            "last_val_l1": history["val_l1"][-1],
            "last_val_ema_l1": history["val_ema_l1"][-1],
        },
        history=history,
        config=cfg,
        env={
            **results.base_env(),
            "device": device.type,
            "device_name": dev.device_name(device),
            "precision": precision.label,
            "host": dev.detect_host(),
            "num_workers": 0,
        },
    )
    results.save(record, rid, smoke=smoke)
    if not smoke and ckpt.exists() and (resumed or t["steps"] > t["checkpoint_every"]):
        ckpt.path.rename(ckpt.dir / f"completed-{uuid4().hex}.pt")
    return record.to_dict()
