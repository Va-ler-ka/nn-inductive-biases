"""Воспроизведение парных серий E5.5 и E5.6 и отчёт без загрузки весов."""

import argparse
from statistics import mean, pstdev

from nnlab.core.config import load_config, run_id
from nnlab.core.results import REPO_ROOT, RUNS_DIR, load_all

FRACTIONS = (0.05, 0.1, 0.25, 1.0)
TASKS = {"E5.5": "Pet-37", "E5.6": "Плоскость"}


def configs(task):
    for fraction in FRACTIONS:
        for seed in range(3):
            for variant in "ab":
                yield load_config(task + variant, [f"data.fraction={fraction}", f"seed={seed}"])


def train(task):
    import nnlab.data  # noqa: F401
    import nnlab.models  # noqa: F401
    from nnlab.train.engine import run_experiment

    for cfg in configs(task):
        if not (RUNS_DIR / (run_id(cfg) + ".json")).exists():
            run_experiment(cfg)


def summarize(runs, task):
    records = {run_id(r["config"]): r for r in runs if r["exp_id"].startswith(task)}
    grouped = {f: {"a": [], "b": []} for f in FRACTIONS}
    for cfg in configs(task):
        key = run_id(cfg)
        if key not in records or records[key]["config"] != cfg:
            raise ValueError(f"Нет исходного прогона {key}")
        r = records[key]
        grouped[cfg["data"]["fraction"]][cfg["exp_id"][-1]].append(r)
    rows = []
    for fraction, group in grouped.items():
        series = group["a"] + group["b"]
        if len({r["model"]["params_trainable"] for r in series}) != 1:
            raise ValueError("Разные бюджеты параметров")
        a, b = [[100 * r["metrics"]["val_accuracy"] for r in group[m]] for m in "ab"]
        rows.append(
            (fraction, series[0]["data"]["n_train"], mean(a), pstdev(a), mean(b), pstdev(b))
        )
    return rows


def render(tables):
    lines = [
        "# Граф ближайших соседей и доля разметки",
        "",
        "Accuracy на валидации в процентах, среднее ± σ по сидам 0, 1, 2. "
        "Доля относится к меткам train для нового классификатора. "
        "Выборка стратифицирована с округлением внутри класса.",
        "",
        "![Кривые качества](graphs.png)",
    ]
    for task, rows in tables.items():
        lines += [
            "",
            f"## {task} · {TASKS[task]}",
            "",
            "| Доля | Меток | MLP | Графовая сеть | Разница, п. п. |",
            "|---:|---:|---:|---:|---:|",
        ]
        for f, n, a, sa, b, sb in rows:
            lines.append(
                f"| {f:.0%} | {n} | {a:.2f} ± {sa:.2f} | {b:.2f} ± {sb:.2f} | {b-a:+.2f} |"
            )
    lines += [
        "",
        "## Протокол",
        "",
        "Граф строится на train и val без доступа к меткам при выборе рёбер. Для каждой "
        "вершины берём 10 других ближайших вершин. На Pet используем косинусное сходство "
        "нормированных эмбеддингов E2.4 (сид 0), на плоскости E1.3 — евклидово расстояние. "
        "Веса соседей суммарно равны 0,5, вес самой вершины равен 0,5. "
        "Входы фиксированы, поэтому усреднение перед первым линейным слоем вычисляется один раз.",
        "",
        "Пары получают одинаковые начальные веса, маски и число параметров. "
        "При смене сида меняются веса и маска. Скрытый слой содержит 64 нейрона. "
        "На Pet обучаем 40 эпох, на плоскости 80, без выбора эпохи по val. "
        "Это трансдуктивная оценка. Энкодер уже обучался со всеми метками train и выбирался "
        "по val. Результат не оценивает обучение с нуля на малом числе меток.",
    ]
    return "\n".join(lines) + "\n"


def plot(tables):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for ax, (task, rows) in zip(axes, tables.items()):
        x = [100 * r[0] for r in rows]
        for i, label, color in [(2, "MLP", "#1b6678"), (4, "Графовая сеть", "#b34320")]:
            ax.errorbar(
                x,
                [r[i] for r in rows],
                yerr=[r[i + 1] for r in rows],
                color=color,
                marker="o",
                capsize=4,
                label=label,
            )
        ax.set_xscale("log")
        ax.set_xticks(x, [f"{f:g}%" for f in x], minor=False)
        ax.minorticks_off()
        ax.set_title(TASKS[task], loc="left", fontweight="bold")
        ax.set(xlabel="Доля меток train", ylabel="Accuracy на валидации, %")
        ax.grid(axis="y", alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False, loc="lower right")
    fig.savefig(REPO_ROOT / "results/graphs.png", dpi=140)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", choices=TASKS, nargs="+")
    args = parser.parse_args()
    for task in args.train or []:
        train(task)
    runs = load_all()
    tables = {task: summarize(runs, task) for task in TASKS}
    (REPO_ROOT / "results/graphs.md").write_text(render(tables), encoding="utf8")
    plot(tables)
