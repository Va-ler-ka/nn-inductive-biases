"""График по локальным прогонам E1.4 без импорта torch."""

import matplotlib.pyplot as plt
import numpy as np

from nnlab.core.results import REPO_ROOT, load_all


def main():
    runs = [r for r in load_all() if r["exp_id"] == "E1.4" and r["config_hash"] == "51e18a"]
    if sorted(r["seed"] for r in runs) != [0, 1, 2]:
        raise ValueError("Для рисунка нужны исходные E1.4 с сидами 0, 1, 2")
    x = runs[0]["history"]["x"]
    fig, ax = plt.subplots(figsize=(9, 3.8), layout="constrained")
    for key, label, color in [
        ("val_loss", "Валидация", "#b74721"),
        ("loss", "Обучение", "#006e75"),
    ]:
        ys = np.array([r["history"][key] for r in runs])
        ax.fill_between(x, ys.min(0), ys.max(0), color=color, alpha=0.15)
        ax.plot(x, ys.mean(0), color=color, label=label, linewidth=2)
    ax.set(xlabel="Эпоха", ylabel="Перекрёстная энтропия", xlim=(0, 3000))
    ax.set_title(
        "E1.4  /  Ошибка на новых точках растёт после первых 250 эпох",
        loc="left",
        pad=14,
        fontweight="bold",
    )
    ax.grid(axis="y", alpha=0.2)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="upper right")
    fig.savefig(REPO_ROOT / "results" / "plane.png", dpi=150)


if __name__ == "__main__":
    main()
