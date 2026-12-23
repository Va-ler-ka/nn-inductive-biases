"""Проверка серии Reuters из Colab и отдельная сводка без смешивания с CPU."""

import argparse
import json
import math
from pathlib import Path
from statistics import mean, pstdev
from zipfile import ZipFile

from nnlab.core.config import load_config, run_id
from nnlab.core.results import REPO_ROOT

DIRECTORY = REPO_ROOT / "results/colab_reuters"
VARIANTS = [
    ("E3.1", [], "MLP без L1"),
    ("E3.1", ["model.l1=0.001"], "MLP с L1"),
    ("E3.2", [], "BiLSTM, 4 эпохи"),
    ("E3.5", [], "BiLSTM с регуляризацией и ранней остановкой"),
]


def expected():
    for exp, options, title in VARIANTS:
        for seed in range(3):
            cfg = load_config(exp, options + [f"seed={seed}"])
            yield run_id(cfg) + ".json", cfg, title


def validate(record, cfg):
    key = run_id(cfg)
    if (
        record["config"] != cfg
        or record["config_hash"] != key.split("__")[1]
        or record["seed"] != cfg["seed"]
        or record["exp_id"] != cfg["exp_id"]
        or record["data"] != dict(name="reuters", n_train=4129, n_val=1032, n_test=2063)
    ):
        raise ValueError(f"{key}: другое разбиение или конфигурация")
    train, history = record["train"], record["history"]
    n = train["epochs_run"]
    values = history["val_macro_f1"]
    if (
        not 0 < n <= cfg["train"]["epochs"]
        or len(values) != n
        or history["x"] != list(range(1, n + 1))
        or not all(0 <= v <= 1 for v in values)
        or any(k.startswith("test_") for k in record["metrics"])
    ):
        raise ValueError(f"{key}: неполная история или обращение к test")
    if cfg["train"]["early_stopping"]:
        epoch = values.index(max(values)) + 1
        if train["best_epoch"] != epoch or n != min(
            epoch + cfg["train"]["early_stopping"]["patience"], cfg["train"]["epochs"]
        ):
            raise ValueError(f"{key}: проверьте раннюю остановку")
    else:
        epoch = cfg["train"]["epochs"]
        if n != epoch:
            raise ValueError(f"{key}: недостающие эпохи")
    if not math.isclose(values[epoch - 1], record["metrics"]["val_macro_f1"]):
        raise ValueError(f"{key}: несовпадение macro-F1")


def import_archive(path):
    files = list(expected())
    with ZipFile(path) as archive:
        prefix = "results/colab_reuters/"
        if sorted(archive.namelist()) != sorted(prefix + k for k, _, _ in files):
            raise ValueError("Ожидаются 12 JSON из reuters_on_colab")
        records = {k: json.loads(archive.read(prefix + k)) for k, _, _ in files}
    for key, cfg, _ in files:
        validate(records[key], cfg)
        target = DIRECTORY / key
        if target.exists() and json.loads(target.read_text(encoding="utf8")) != records[key]:
            raise FileExistsError(target)
    DIRECTORY.mkdir(exist_ok=True)
    for name, r in records.items():
        if not (DIRECTORY / name).exists():
            with (DIRECTORY / name).open("x", encoding="utf8") as f:
                json.dump(r, f, ensure_ascii=False, indent=2, allow_nan=False)


def render():
    groups = {}
    devices = set()
    for key, cfg, title in expected():
        r = json.loads((DIRECTORY / key).read_text(encoding="utf8"))
        validate(r, cfg)
        groups.setdefault(title, []).append(r)
        devices.add((r["env"]["device_name"], r["env"]["precision"]))
    if len(devices) != 1:
        raise ValueError("Нельзя сравнивать время в разных средах")
    device, precision = devices.pop()
    lines = [
        "# Reuters · серия Colab",
        "",
        f"{device}, режим по журналу {precision}, сиды 0, 1, 2. Обучение на 4129 новостях, "
        "валидация на 1032. Оценка на test отключена. Время дано за весь прогон.",
        "",
        "| Модель | Val macro-F1 ± σ | Эпох по сидам | Среднее время, с |",
        "|---|---:|---|---:|",
    ]
    for title, group in groups.items():
        scores = [r["metrics"]["val_macro_f1"] for r in group]
        epochs = ", ".join(str(r["train"]["epochs_run"]) for r in group)
        seconds = mean(r["train"]["wall_time_s"] for r in group)
        lines.append(
            f"| {title} | {mean(scores):.4f} ± {pstdev(scores):.4f} | {epochs} | {seconds:.1f} |"
        )
    lines += [
        "",
        "![Разброс по трём сидам](scores.png)",
        "",
        "Для E3.5 взяты веса с лучшим macro-F1 на валидации. Для остальных "
        "вариантов использована последняя эпоха. В E3.5 одновременно изменены размер "
        "модели, оптимизатор, регуляризация, размер пакета и бюджет обучения. "
        "Выделить эффект одного изменения по этому сравнению нельзя.",
    ]
    return "\n".join(lines) + "\n"


def plot():
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 3.8), layout="constrained")
    labels = ["MLP без L1", "MLP с L1", "BiLSTM, 4 эпохи", "BiLSTM с настройкой"]
    records = list(expected())
    for i in range(4):
        scores = [
            json.loads((DIRECTORY / k).read_text(encoding="utf8"))["metrics"]["val_macro_f1"]
            for k, _, _ in records[i * 3 : i * 3 + 3]
        ]
        color = "#126479" if i < 2 else "#af421f"
        ax.plot([min(scores), max(scores)], [i, i], color=color, lw=2)
        ax.scatter(scores, [i - 0.09, i, i + 0.09], color=color, s=44)
        ax.text(1.02, i, f"{mean(scores):.4f}", va="center", weight="bold", color=color)
    ax.set_yticks(range(4), labels)
    ax.set(xlim=(0, 1.14), ylim=(3.6, -0.6), xlabel="Macro-F1 на валидации")
    ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1])
    ax.set_title(
        "Reuters  /  Три запуска каждой модели и среднее справа", loc="left", weight="bold"
    )
    ax.grid(axis="x", alpha=0.22)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    fig.savefig(DIRECTORY / "scores.png", dpi=145)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path)
    args = parser.parse_args()
    if args.archive:
        import_archive(args.archive)
    (DIRECTORY / "README.md").write_text(render(), encoding="utf8")
    plot()
