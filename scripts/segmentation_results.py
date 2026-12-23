"""Проверка журналов ЛР4 и сводка отдельных серий Pet и огня."""

import argparse
import json
import math
from pathlib import Path
from statistics import mean, pstdev
from zipfile import ZipFile

from nnlab.core.config import run_id
from nnlab.core.results import REPO_ROOT
from scripts.segmentation_series import plan, validate

ROOT = REPO_ROOT / "results"


def check(cfg, r):
    validate(cfg, r)
    pet = cfg["data"]["name"] == "pet_masks"
    sizes = (2944, 736, 3669) if pet else (105, 23, 22)
    history, train = r["history"], r["train"]
    n = cfg["train"]["epochs"]
    metric = cfg["train"]["metric"]
    vals = history["val_" + metric]
    if (
        run_id(cfg) != f"{r['exp_id']}__{r['config_hash']}__seed{r['seed']}"
        or r["data"]
        != dict(name=cfg["data"]["name"], n_train=sizes[0], n_val=sizes[1], n_test=sizes[2])
        or history["x"] != list(range(1, n + 1))
        or train["epochs_planned"] != n
        or train["early_stopped"]
        or train["best_epoch"] != vals.index(max(vals)) + 1
        or not train.get("weights")
        or any(
            len(history[k]) != n or not all(map(math.isfinite, history[k]))
            for k in ("loss", "val_loss", "train_" + metric, "val_" + metric)
        )
        or not all(map(math.isfinite, r["metrics"].values()))
    ):
        raise ValueError(run_id(cfg))


def read_series(pet, archive=None):
    configs = [c for c in plan(True) if (c["data"]["name"] == "pet_masks") == pet]
    directory = ROOT / ("colab_segmentation" if pet else "fire_cpu")
    expected = {run_id(c) + ".json": c for c in configs}
    if archive:
        prefix = "results/colab_segmentation/"
        with ZipFile(archive) as z:
            if not pet or sorted(z.namelist()) != sorted(prefix + k for k in expected):
                raise ValueError("Ожидается архив из 18 запусков Pet")
            records = {k: json.loads(z.read(prefix + k)) for k in expected}
    else:
        records = {k: json.loads((directory / k).read_text(encoding="utf8")) for k in expected}
    groups = {}
    devices = set()
    for k, c in expected.items():
        r = records[k]
        check(c, r)
        groups.setdefault(c["exp_id"], []).append(r)
        devices.add((r["env"]["device_name"], r["env"]["precision"]))
        if (
            archive
            and (directory / k).exists()
            and json.loads((directory / k).read_text(encoding="utf8")) != r
        ):
            raise FileExistsError(k)
    if len(devices) != 1:
        raise ValueError("Устройство или точность различаются внутри серии")
    if archive:
        directory.mkdir(exist_ok=True)
        for k, r in records.items():
            if not (directory / k).exists():
                with (directory / k).open("x", encoding="utf8") as f:
                    json.dump(r, f, ensure_ascii=False, indent=2, allow_nan=False)
    return groups, devices.pop()


def values(group, key):
    return [r["metrics"]["val_" + key] for r in group]


def stats(xs):
    return f"{mean(xs):.4f} ± {pstdev(xs):.4f}"


def render(pet, groups, device):
    title = "Pet" if pet else "Огонь"
    metric = "miou" if pet else "iou_c1"
    lines = [
        f"# {title} · сегментация",
        "",
        f"{device[0]}, {device[1]} по журналу. Валидация, среднее ± σ по сидам 0, 1, 2. Тест отключён.",
        "Для каждого сида взяты веса лучшей эпохи по " + ("mIoU." if pet else "IoU огня."),
        "",
        "| Опыт | Вариант | "
        + ("mIoU" if pet else "IoU огня")
        + " | mIoU у границ | mIoU вне границ | Лучшие эпохи | с/эпоха |",
        "|---|---|---:|---:|---:|---|---:|",
    ]
    for key, g in groups.items():
        epochs = ", ".join(str(r["train"]["best_epoch"]) for r in g)
        sec = (
            "—"
            if any(r["train"]["resumed_from_step"] for r in g)
            else f"{mean(r['train']['wall_time_per_epoch_s'] for r in g):.2f}"
        )
        lines.append(
            f"| {key} | {g[0]['name']} | {stats(values(g,metric))} | {mean(values(g,'boundary_miou')):.4f} | {mean(values(g,'inner_miou')):.4f} | {epochs} | {sec} |"
        )
    lines += [
        "",
        "У границы в окрестности 5 × 5 встречаются разные классы. Вне границ учитывается и однородный фон. Метка 255 исключена.",
        "",
    ]
    if pet:
        lines += [
            "## Вклад сквозных соединений",
            "",
            "![Три сида и среднее значение](regions.png)",
            "",
            "E4.4 также служит контролем E4.7b. В E4.7a убраны соединения при тех же ширинах слоёв. В E4.7c число обучаемых параметров расширенного декодера близко к E4.4.",
            "",
        ]
        for key in ["E4.7a", "E4.7c"]:

            def delta(k, control=key):
                return stats(
                    [x - y for x, y in zip(values(groups["E4.4"], k), values(groups[control], k))]
                )

            lines.append(
                f"- E4.4 минус {key} по парным сидам. mIoU {delta('miou')}, у границ {delta('boundary_miou')}, вне границ {delta('inner_miou')}."
            )
        lines += [
            "",
            "Разбиение фиксировано. Три сида характеризуют разброс обучения на этих 736 изображениях валидации. Для вывода о других выборках нужны независимые разбиения.",
        ]
    else:
        lines += [
            "На 23 изображениях валидации сравниваются инициализация из ImageNet и перенос одной фиксированной U-Net с Pet. Разброс по сидам не учитывает выбор исходной модели Pet.",
            "",
        ]
        for k, g in groups.items():
            lines.append(f"- {k} · Dice огня {stats(values(g,'dice_c1'))}.")
        lines += [
            "",
            "## Источник масок",
            "",
            "150 пар из KeenForgeAI/DBA_Fire_Smoke-corrected. По правилам архива fire_seg.zip, модель SAM (facebook/sam-vit-base) использовала рамки пламени. Для всех 150 масок журнал labeling_stats.csv указывает IoU 1 с черновиком. 20 изображений без пламени, пикселей с меткой 255 нет. Это автоматическая разметка.",
            "",
            "## Внешние сцены",
            "",
            "[Доли по моделям](external.json). На трёх отдельных снимках ЛР4 измеряется доля кадра с вероятностью огня от 0,5 после увеличения логитов до исходного разрешения. Это не IoU. Пиксельных эталонов для этих снимков нет.",
        ]
    return "\n".join(lines) + "\n"


def plot_regions(groups, path):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    names = ["E4.4", "E4.7a", "E4.7c"]
    labels = ["U-Net", "Без связей", "Без связей, шире"]
    for ax, key, title in zip(axes, ["boundary_miou", "inner_miou"], ["У границ", "Вне границ"]):
        scores = [values(groups[k], key) for k in names]
        ax.bar(
            range(3), list(map(mean, scores)), width=0.63, color=["#117970", "#5D78AD", "#5D78AD"]
        )
        for j, vals in enumerate(scores):
            ax.scatter(
                [j - 0.09, j, j + 0.09],
                vals,
                s=23,
                facecolor="white",
                edgecolor="#172942",
                zorder=3,
            )
            ax.text(
                j,
                max(vals) + 0.045,
                f"{mean(vals):.3f}",
                ha="center",
                weight="bold",
                color="#172942",
            )
        ax.set_xticks(range(3), labels, fontsize=9)
        ax.set_ylim(0, 0.9)
        ax.set_title(title, loc="left", weight="bold")
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#dae1e6")
    axes[0].set_ylabel("mIoU на валидации")
    fig.suptitle("Pet   /   Сквозные соединения и ширина декодера", fontsize=15, weight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--fire", action="store_true")
    args = parser.parse_args()
    directory = ROOT / ("fire_cpu" if args.fire else "colab_segmentation")
    groups, device = read_series(not args.fire, args.archive)
    report = render(not args.fire, groups, device)
    if not args.fire:
        plot_regions(groups, directory / "regions.png")
    (directory / "README.md").write_text(report, encoding="utf8")
    print(report)
