"""Сверка серии E4.1–3 и парного теста E4.13."""

import argparse
import numpy as np
import json
import math
from pathlib import Path
from statistics import mean, pstdev
from zipfile import ZipFile

from nnlab.core.results import REPO_ROOT
from nnlab.core.config import run_id
from scripts.denoising_series import plan, validate
from scripts.pix2pix_test import paired, SNAPSHOTS

ROOT = REPO_ROOT / "results/colab_denoising"
PET = ROOT.parent / "pix2pix/pets_test.json"


def store(path, r):
    if path.exists():
        if json.loads(path.read_text(encoding="utf8")) != r:
            raise FileExistsError(path)
        return
    with path.open("x", encoding="utf8") as f:
        json.dump(r, f, ensure_ascii=False, allow_nan=False, indent=2)
        f.write("\n")


def check_pet(r):
    if (
        r["steps"] != [1000, 26000]
        or r["name"] != "pets"
        or r["comparison"] != "best_lpips"
        or r["sha256"] != [SNAPSHOTS[f"pets-{step}"] for step in r["steps"]]
        or r["seed"] != 12345
        or not r["dropout"]
        or r["batch_size"] != 16
        or r["n"] != 3669
    ):
        raise ValueError("Другие параметры теста Pet")
    for k in ("l1", "psnr", "ssim"):
        a, b = [row[k] for row in r["per_image"]]
        if len(a) != 3669:
            raise ValueError(k)
        stats = paired(a, b)
        for key in ["first", "second", "delta", "ci95"]:
            np.testing.assert_allclose(stats[key], r["metrics"][k][key], atol=1e-10, rtol=0)


def read(archive=None):
    expected = {run_id(c) + ".json": c for c in plan(True)}
    if archive:
        prefix = "results/colab_denoising/"
        with ZipFile(archive) as z:
            if sorted(z.namelist()) != sorted(prefix + k for k in expected):
                raise ValueError("Ожидаются 12 журналов")
            rows = {k: json.loads(z.read(prefix + k)) for k in expected}
    else:
        rows = {k: json.loads((ROOT / k).read_text(encoding="utf8")) for k in expected}
    env = set()
    for k, c in expected.items():
        r = rows[k]
        validate(c, r)
        t = r["train"]
        if (
            k != f"{r['exp_id']}__{r['config_hash']}__seed{r['seed']}.json"
            or t["resumed_from_step"]
            or t["epochs_planned"] != t["epochs_run"]
            or not t["weights"]
            or any(
                len(v) != t["epochs_run"] or not all(map(math.isfinite, v))
                for v in r["history"].values()
                if isinstance(v, list)
            )
            or not all(map(math.isfinite, r["metrics"].values()))
        ):
            raise ValueError(k)
        env.add((r["env"]["device_name"], r["env"]["precision"]))
    if len(env) != 1:
        raise ValueError("Разные устройства или точность")
    return rows, env.pop()


def render(rows, device):
    lines = [
        "# Подавление шума · M4",
        "",
        f"{device[0]}, {device[1]} по журналам. Три сида на вариант. RMSE и PSNR рассчитаны по общей MSE в диапазоне яркости [0, 1]. Выше PSNR — лучше.",
        "",
        "| Опыт | Модель | Выборка | RMSE ± σ | PSNR ± σ, дБ | Эпохи отбора |",
        "|---|---|---|---:|---:|---|",
    ]
    for i, name in enumerate(
        ["Две свёртки", "Три свёртки", "Без сквозных соединений", "Со сквозными соединениями"]
    ):
        g = list(rows.values())[i * 3 : i * 3 + 3]
        split = "test" if i < 2 else "val"
        scores = []
        for key in ("rmse", "psnr"):
            vals = [r["metrics"][split + "_" + key] for r in g]
            scores.append(f"{mean(vals):.4f} ± {pstdev(vals):.4f}")
        epochs = ", ".join(str(r["train"]["best_epoch"] or r["train"]["epochs_run"]) for r in g)
        lines.append(
            f"| {g[0]['exp_id']} | {name} | {'MNIST · test' if i<2 else 'Pet · val'} | {' | '.join(scores)} | {epochs} |"
        )
    lines += [
        "",
        "На MNIST использованы веса после 30 эпох. На Pet 128 × 128 выбиралась лучшая эпоха из 20 по RMSE на 736 изображениях валидации. Для Pet исходная яркость зашумлена с σ = 0,25. Одна реализация шума на снимок общая для обеих моделей. Декодер со связями получает больше каналов. Контроль числа параметров проведён отдельно в [сегментации](../colab_segmentation/README.md).",
    ]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--pix", type=Path, default=PET)
    args = parser.parse_args()
    rows, device = read(args.archive)
    pet = json.loads(args.pix.read_text(encoding="utf8"))
    check_pet(pet)
    ROOT.mkdir(exist_ok=True)
    for k, r in rows.items():
        store(ROOT / k, r)
    store(PET, pet)
    report = render(rows, device)
    (ROOT / "README.md").write_text(report, encoding="utf8")
    print(report)
