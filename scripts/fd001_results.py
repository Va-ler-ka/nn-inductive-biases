"""Сверка архива Colab с планом FD001 без смешивания с CPU."""

import argparse
import json
from pathlib import Path
from statistics import mean, pstdev
from zipfile import ZipFile

from nnlab.core.config import run_id
from nnlab.core.results import REPO_ROOT
from scripts.fd001_series import plan, validate

ROOT = REPO_ROOT / "results/colab_fd001"


def records(archive=None):
    expected = {run_id(cfg) + ".json": (label, cfg) for label, cfg in plan(True)}
    if archive:
        prefix = "results/colab_fd001/"
        with ZipFile(archive) as z:
            if sorted(z.namelist()) != sorted(prefix + k for k in expected):
                raise ValueError("Набор файлов не совпадает с планом FD001")
            data = {k: json.loads(z.read(prefix + k)) for k in expected}
    else:
        data = {k: json.loads((ROOT / k).read_text(encoding="utf8")) for k in expected}
    groups = {}
    envs = set()
    for k, (label, cfg) in expected.items():
        r = data[k]
        validate(cfg, r)
        if (
            r["seed"] != cfg["seed"]
            or r["exp_id"] != cfg["exp_id"]
            or r["config_hash"] != k.split("__")[1]
            or r["train"]["resumed_from_step"]
        ):
            raise ValueError(k)
        envs.add((r["env"]["device_name"], r["env"]["precision"]))
        groups.setdefault(label, []).append(r)
        if (
            archive
            and (ROOT / k).exists()
            and json.loads((ROOT / k).read_text(encoding="utf8")) != r
        ):
            raise FileExistsError(k)
    if len(envs) != 1:
        raise ValueError("Разные устройства или точность")
    if archive:
        ROOT.mkdir(exist_ok=True)
        for k, r in data.items():
            if not (ROOT / k).exists():
                with (ROOT / k).open("x", encoding="utf8") as f:
                    json.dump(r, f, ensure_ascii=False, indent=2, allow_nan=False)
    return groups, envs.pop()


def render(groups, env):
    lines = [
        "# FD001 · прогноз остаточного ресурса",
        "",
        f"{env[0]}, режим по журналу {env[1]}. Валидация по 3289 окнам 20 двигателей. "
        "Ошибка измеряется в тактах, меньше — лучше. Тестовые метрики не вычислялись.",
        "",
        "| Вариант | Параметры | RMSE ± σ | MAE | Эпох по сидам 0, 1, 2 |",
        "|---|---:|---:|---:|---|",
    ]
    timings = {}
    for label, group in groups.items():
        r = group[0]
        if r["exp_id"] == "E3.8":
            timings[label] = r["train"]["wall_time_per_epoch_s"]
            continue
        scores = [v["metrics"]["val_rmse"] for v in group]
        mae = mean(v["metrics"]["val_mae"] for v in group)
        epochs = ", ".join(str(v["train"]["epochs_run"]) for v in group)
        lines.append(
            f"| {label} | {r['model']['params_trainable']} | {mean(scores):.3f} ± {pstdev(scores):.3f} | {mae:.3f} | {epochs} |"
        )
    lines += [
        "",
        "У MLP и первой LSTM одинаковый контекст в 50 тактов. Остальные LSTM видят до 150 тактов. "
        "Последние три строки сравнивают варианты LSTM шириной 256 при сортировке окон. "
        "В строке «40 эпох» взяты последние веса, в остальных — лучшие на валидации.",
        "",
        "## E3.8 · секунды на эпоху с валидацией",
        "",
        "Один сид, три эпохи на вариант. Замер включает подготовку пакетов и не даёт оценки разброса.",
        "",
        "| Пакет | Глобальное дополнение | По пакету | Сортировка по длине |",
        "|---:|---:|---:|---:|",
    ]
    for size in (32, 64, 128):
        times = " | ".join(
            f"{timings[f'{scheme} {size}']:.3f}" for scheme in ("global", "batch", "bucket")
        )
        lines.append(f"| {size} | {times} |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path)
    args = parser.parse_args()
    report = render(*records(args.archive))
    (ROOT / "README.md").write_text(report, encoding="utf8")
