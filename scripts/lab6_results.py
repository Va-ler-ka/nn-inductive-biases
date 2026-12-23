"""Независимая сверка журналов и предсказаний исходной ЛР6."""

from collections import Counter
import io
import json
import math
from pathlib import Path
from statistics import mean, pstdev, median
from zipfile import ZipFile

import numpy as np
from sklearn.metrics import f1_score, roc_auc_score
from nnlab.core.results import REPO_ROOT
from scripts.graph_lab import plan, validate, run_id

ROOT = REPO_ROOT / "results/lab6"
NAMES = {
    "cora_mlp_original": "MLP · dropout 0,5",
    "cora_mlp_matched": "MLP · dropout 0,2",
    "cora_gnn_final": "GNN · 4 слоя",
    "bbbp_original": "MPNN",
    "bbbp_final": "Маска и остановка",
    "bbbp_fixed100": "Маска, 100 эпох",
}


def audit(path):
    selected = []
    seen = set()
    truth = {}
    with ZipFile(path) as z:
        if z.testzip():
            raise ValueError("Повреждённый архив")
        benchmark = json.loads(z.read("benchmark.json"))["rows"]
        split = json.loads(z.read("bbbp_split.json"))
        for file in sorted(z.namelist()):
            if not (file.startswith("runs/") and file.endswith(".json")):
                continue
            r = json.loads(z.read(file))
            name, seed, h = r["name"], r["seed"], r["config_hash"]
            tag = (name, seed)
            cora = name.startswith("cora_")
            key = "val_acc" if cora else "val_auc"
            scores = [e[key] for e in r["history"]]
            if (
                r["smoke"]
                or tag in seen
                or file != f"runs/{r['exp_id']}__{h}__seed{seed}.json"
                or r["data"]["split_hash"] != ("713f4dafaf7be776" if cora else "05ca1223332bf345")
                or (not cora and r["data"] != split["info"])
                or len(scores) != r["timing"]["epochs_run"]
                or [e["epoch"] for e in r["history"]] != list(range(1, len(scores) + 1))
                or r["best_epoch"] != scores.index(max(scores)) + 1
                or not math.isclose(max(scores), r["metrics"][key])
            ):
                raise ValueError(file)
            seen.add(tag)
            if "test_acc" in r["metrics"]:
                with np.load(
                    io.BytesIO(z.read(f"runs/pred_{h}_seed{seed}.npz")), allow_pickle=False
                ) as p:
                    y, x = p["y"], p["logits"]
                if x.shape != ((1355, 7) if cora else (21,)) or not np.isfinite(x).all():
                    raise ValueError(tag)
                np.testing.assert_array_equal(y, truth.setdefault(cora, y))
                pred = x.argmax(1) if cora else x >= 0
                score = f1_score(y, pred, average="macro") if cora else roc_auc_score(y, x)
                if not math.isclose(
                    float((y == pred).mean()), r["metrics"]["test_acc"]
                ) or not math.isclose(score, r["metrics"]["test_f1" if cora else "test_auc"]):
                    raise ValueError(tag)
            selected.append(
                {
                    k: r[k]
                    for k in (
                        "name",
                        "seed",
                        "exp_id",
                        "config_hash",
                        "model",
                        "train",
                        "metrics",
                        "best_epoch",
                        "timing",
                        "model_params",
                    )
                }
            )
    if len(selected) != 58 or sum("test_acc" in r["metrics"] for r in selected) != 15:
        raise ValueError("Неполная серия")
    if len(benchmark) != 8 or any(
        median(r["epoch_times_s"]) != r["median_epoch_s"] for r in benchmark
    ):
        raise ValueError("Замер времени")
    return dict(runs=selected, benchmark=benchmark)


def stat(rows, k):
    vals = [r["metrics"][k] for r in rows]
    return f"{mean(vals):.4f} ± {pstdev(vals):.4f}"


def render(data):
    runs = data["runs"]
    counts = Counter(r["exp_id"] for r in runs)
    lines = [
        "# ЛР6 · графы",
        "",
        "Проверены 58 журналов из архива ЛР6, включая поиск по валидации. "
        + ", ".join(f"{k} — {counts[k]}" for k in sorted(counts))
        + ". Для 15 финальных оценок accuracy и macro-F1 либо ROC-AUC пересчитаны по сохранённым предсказаниям. [Числовая сводка](archive.json).",
        "",
        "## Cora · исходная серия на T4",
        "",
        "2708 статей, 10556 направленных рёбер, 1433 признака. Обучение на 1151 метке, валидация на 202, тест на 1355. Граф доступен целиком, метки отложенных вершин исключены из обучения.",
        "",
        "| Модель | Val accuracy | Test accuracy | Test macro-F1 |",
        "|---|---:|---:|---:|",
    ]
    for name, title in NAMES.items():
        group = [r for r in runs if r["name"] == name]
        if sorted(r["seed"] for r in group) != [0, 1, 2]:
            raise ValueError(name)
        if name == "bbbp_original":
            lines += [
                "",
                "## BBBP · исходная серия на T4",
                "",
                "Разбиение по строкам, 1640 / 389 / 21. Для 11 молекул применена частичная санитизация RDKit. В обучении встречаются 19 канонических SMILES из валидации и 2 из теста. Предусмотрен отдельный контроль с исключением 23 строк из обучения при тех же val и test.",
                "",
                "| Модель | Val ROC-AUC | Test ROC-AUC | Test accuracy |",
                "|---|---:|---:|---:|",
            ]
        keys = (
            ["val_acc", "test_acc", "test_f1"]
            if name.startswith("cora")
            else ["val_auc", "test_auc", "test_acc"]
        )
        vals = [stat(group, k) if k in group[0]["metrics"] else "—" for k in keys]
        lines.append(f"| {title} | " + " | ".join(vals) + " |")
    lines += [
        "",
        "Порог ROC-AUC выше 0,95 одновременно на валидации и тесте не достигнут. На тесте из 21 молекулы один ответ меняет accuracy на 4,76 п. п. По этой серии нельзя судить о переносе на независимые химические структуры.",
        "",
        "## Время эпохи MPNN, с",
        "",
        "Медиана трёх обучающих эпох после прогрева в одной сессии Colab, FP32. CPU использовал один поток. Валидация в замер не входит.",
        "",
        "| Усреднение | Пакет | CPU | T4 | Ускорение |",
        "|---|---:|---:|---:|---:|",
    ]
    times = {
        (r["pooling"], r["batch_size"], r["device"]): r["median_epoch_s"] for r in data["benchmark"]
    }
    for kind, bs in [("unmasked", 32), ("masked", 32), ("masked", 128), ("masked", 512)]:
        cpu, gpu = [times[kind, bs, d] for d in ("cpu", "cuda")]
        lines.append(f"| {kind} | {bs} | {cpu:.3f} | {gpu:.3f} | {cpu/gpu:.2f}× |")
    return "\n".join(lines) + "\n"


def plot_cora(out):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 4.2), layout="constrained")
    colors = ["#5979A6", "#8B5796", "#007C76"]
    for i, (name, cfg) in enumerate(plan("cora")):
        r = json.loads((out / (run_id(cfg) + ".json")).read_text(encoding="utf8"))
        y = np.maximum.accumulate(r["history"]["val_accuracy"]) * 100
        x = np.arange(1, len(y) + 1)
        ax.step(
            x,
            y,
            where="post",
            color=colors[i // 3],
            linewidth=1.6,
            alpha=0.72,
            label=name if not i % 3 else None,
        )
        ax.scatter(len(y), y[-1], s=22, color=colors[i // 3])
    ax.set(
        title="Cora   /   Лучший результат на валидации к каждой эпохе",
        xlabel="Эпоха",
        ylabel="Accuracy, %",
    )
    ax.grid(axis="y", alpha=0.22)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="lower right")
    fig.savefig(out / "curves.png", dpi=150)
    plt.close(fig)


def local():
    groups = {}
    for name, c in plan("cora"):
        r = json.loads(
            (ROOT.parent / "cora_cpu" / (run_id(c) + ".json")).read_text(encoding="utf8")
        )
        validate(c, r)
        groups.setdefault(name, []).append(r)
    lines = [
        "# Cora · повтор в общем движке",
        "",
        "CPU, FP32, по три сида. Разбиение исходной ЛР6, выбор по валидации, тест отключён. Порядок мини-пакетов задаётся общим движком.",
        "",
        "| Модель | Val accuracy | Val macro-F1 | Лучшие эпохи |",
        "|---|---:|---:|---|",
    ]
    for name, g in groups.items():
        epochs = ", ".join(str(r["train"]["best_epoch"]) for r in g)
        lines.append(f"| {name} | {stat(g,'val_accuracy')} | {stat(g,'val_macro_f1')} | {epochs} |")
    lines += [
        "",
        "![Лучшие значения по эпохам](curves.png)",
        "",
        "Каждая линия соответствует одному сиду и показывает максимум к данной эпохе. Точка отмечает окончание обучения. Такой график отражает отбор эпохи по валидации, а не текущую accuracy.",
    ]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    if args.cpu:
        out = ROOT.parent / "cora_cpu"
        report = local()
        plot_cora(out)
    else:
        out = ROOT
        out.mkdir(exist_ok=True)
        path = out / "archive.json"
        if args.archive:
            data = audit(args.archive)
            if path.exists() and json.loads(path.read_text(encoding="utf8")) != data:
                raise FileExistsError(path)
            if not path.exists():
                path.write_text(
                    json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf8",
                )
        report = render(json.loads(path.read_text(encoding="utf8")))
    (out / "README.md").write_text(report, encoding="utf8")
    print(report)
