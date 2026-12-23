"""Однократная оценка зафиксированных моделей E2 на официальной выборке Pet."""

import json

import numpy as np
import torch
from torch.utils.data import DataLoader

from nnlab.core.config import load_config, run_id
from nnlab.core.registry import build_dataset, build_model
from nnlab.core.results import load_all, REPO_ROOT
from nnlab.train.callbacks import CKPT_DIR
from scripts.pet_results import EXPS, compare


def verify_split(bundle, features, expected):
    with np.load(features, allow_pickle=False) as d:
        if str(d["run_id"]) != expected or d["classes"].tolist() != bundle.meta["classes"]:
            raise ValueError("Энкодер или набор классов E2.6 не совпадает")
        for part in ("train", "val"):
            subset = getattr(bundle, part)
            labels = [subset.base._labels[i] for i in subset.indices]
            if d[part + "_ids"].tolist() != subset.ids or d[part + "_labels"].tolist() != labels:
                raise ValueError(f"Разбиение E2.6 не совпадает с локальным {part}")
    if set(bundle.test.ids) & set(bundle.train.ids + bundle.val.ids):
        raise ValueError("Повторные изображения в test")


@torch.inference_mode()
def evaluate():
    runs = load_all()
    _, winner = compare(runs)
    bundle = build_dataset(winner["config"])
    selected = run_id(winner["config"])
    verify_split(bundle, "data/pet37.npz", selected)
    models = {}
    for exp in EXPS:
        for seed in range(3):
            cfg = load_config(exp, [f"seed={seed}"])
            key = run_id(cfg)
            if "pretrained" in cfg["model"]:
                cfg["model"]["pretrained"] = False
            model = build_model(cfg, bundle.meta)
            weights = torch.load(CKPT_DIR / key / "best.pt", map_location="cpu", weights_only=True)
            model.load_state_dict(weights)
            models[key] = model.eval().to(memory_format=torch.channels_last)

    scores = dict.fromkeys(models, 0)
    n = 0
    for x, y in DataLoader(bundle.test, batch_size=32, shuffle=False):
        x = x.contiguous(memory_format=torch.channels_last)
        for key, model in models.items():
            logits = model(x)
            if not torch.isfinite(logits).all():
                raise ValueError(f"Нечисловые предсказания {key}")
            scores[key] += int((logits.argmax(1) == y).sum())
        n += len(y)
        if n % 512 == 0:
            print(n, flush=True)
    return {
        "selected_before_test": selected,
        "n_test": n,
        "device": "cpu",
        "precision": "fp32",
        "torch": str(torch.__version__),
        "correct": scores,
    }


if __name__ == "__main__":
    torch.set_num_threads(min(4, torch.get_num_threads()))
    path = REPO_ROOT / "results/pet_test.json"
    if path.exists():
        raise FileExistsError("Итоговая оценка уже сохранена")
    report = evaluate()
    with path.open("x", encoding="utf8") as f:
        json.dump(report, f, indent=2)
    print(report)
