"""E2.5–E2.6. Выбор архитектуры по val до обращения к тестовым изображениям."""

import argparse
import json
from pathlib import Path
from statistics import mean, pstdev

import numpy as np
import torch
from torch.utils.data import DataLoader

import nnlab.data  # noqa: F401
import nnlab.models  # noqa: F401
from nnlab.core.config import config_hash, load_config, run_id
from nnlab.core.registry import build_dataset, build_model
from nnlab.core.results import load_all, REPO_ROOT
from nnlab.train.callbacks import CKPT_DIR

EXPS = ("E2.1", "E2.2", "E2.3", "E2.4")


def compare(runs):
    rows = {}
    for exp in EXPS:
        expected = config_hash(load_config(exp))
        group = [r for r in runs if r["exp_id"] == exp and r["config_hash"] == expected]
        if sorted(r["seed"] for r in group) != [0, 1, 2]:
            raise ValueError(f"{exp}: нужны по одному полному запуску с сидами 0, 1, 2")
        rows[exp] = sorted(group, key=lambda r: r["seed"])
    envs = {
        (r["env"]["device_name"], r["env"]["precision"]) for group in rows.values() for r in group
    }
    if len(envs) != 1:
        raise ValueError("Разные устройства или точность. Соберите однородную серию")
    lines = [
        "# Pet-37 · E2.5",
        "",
        " / ".join(next(iter(envs))),
        "",
        "| ID | Параметры на последней фазе | Val accuracy ± σ | Время обучения, с |",
        "|---|---:|---:|---:|",
    ]
    scores = {}
    for exp, group in rows.items():
        acc = [r["metrics"]["val_accuracy"] for r in group]
        scores[exp] = mean(acc)
        elapsed = mean(r["train"]["wall_time_s"] for r in group)
        params = group[0]["model"]["params_trainable"]
        lines.append(f"| {exp} | {params} | {mean(acc):.4f} ± {pstdev(acc):.4f} | {elapsed:.1f} |")
    winner = max(scores, key=scores.get)
    lines += ["", f"Выбрана {winner} по средней val accuracy. Для E2.6 фиксируем сид 0."]
    return "\n".join(lines) + "\n", rows[winner][0]


@torch.inference_mode()
def export(record, output, device):
    cfg = record["config"]
    bundle = build_dataset(cfg)
    spec = dict(cfg["model"])
    if "pretrained" in spec:
        spec["pretrained"] = False
    model = build_model({**cfg, "model": spec}, bundle.meta)
    path = CKPT_DIR / run_id(cfg) / Path(record["train"]["weights"]).name
    model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
    model.to(device).eval()
    layer = [m for m in model.modules() if isinstance(m, torch.nn.Linear)][-1]
    chunks = []
    handle = layer.register_forward_pre_hook(lambda module, inputs: chunks.append(inputs[0].cpu()))
    arrays = {"run_id": run_id(cfg), "classes": bundle.meta["classes"]}
    try:
        # Только trainval. Официальный test остаётся закрытым для выбора модели.
        for key, subset in (("train", bundle.meta["train_eval"]), ("val", bundle.val)):
            chunks.clear()
            labels = []
            for x, y in DataLoader(subset, batch_size=32, shuffle=False):
                model(x.to(device))
                labels.append(y)
            arrays[key + "_features"] = torch.cat(chunks).numpy()
            arrays[key + "_labels"] = torch.cat(labels).numpy()
            arrays[key + "_ids"] = subset.ids
    finally:
        handle.remove()
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as f:
        np.savez_compressed(f, **arrays)


def test_table(report, chosen):
    if report["selected_before_test"] != run_id(chosen["config"]) or report["n_test"] != 3669:
        raise ValueError("Неверная выборка или модель E2.6")
    lines = [
        "",
        "## Официальный test · 3669 изображений",
        "",
        "Оценка на CPU в FP32 после выбора модели по val. [Число верных ответов](pet_test.json).",
        "",
        "| ID | Модель | Сид 0 | Сид 1 | Сид 2 | Accuracy ± σ |",
        "|---|---|---:|---:|---:|---:|",
    ]
    names = ("MLP", "CNN", "MobileNetV2, заморозка", "MobileNetV2, дообучение")
    for exp, name in zip(EXPS, names):
        keys = [run_id(load_config(exp, [f"seed={s}"])) for s in range(3)]
        acc = [100 * report["correct"][key] / report["n_test"] for key in keys]
        scores = " | ".join(f"{v:.2f}%" for v in acc)
        lines.append(f"| {exp} | {name} | {scores} | {mean(acc):.2f} ± {pstdev(acc):.2f}% |")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", type=Path, help="Новый файл .npz в data/")
    args = parser.parse_args()
    report, chosen = compare(load_all())
    test_path = REPO_ROOT / "results/pet_test.json"
    if test_path.exists():
        report += test_table(json.loads(test_path.read_text(encoding="utf8")), chosen)
    print(report)
    (REPO_ROOT / "results/pets.md").write_text(report, encoding="utf8")
    if args.export:
        export(chosen, args.export, "cuda" if torch.cuda.is_available() else "cpu")


if __name__ == "__main__":
    main()
