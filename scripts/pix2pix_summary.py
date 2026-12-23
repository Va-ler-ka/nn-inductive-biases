"""Валидационные кривые ЛР5 из двух Colab summary.json. Веса не нужны."""

import json
from pathlib import Path
from math import isclose

ROOT = Path(__file__).resolve().parents[1] / "results" / "pix2pix"


def read_run(name):
    run = json.loads((ROOT / f"{name}.json").read_text(encoding="utf-8"))
    val = run["history"]["val"]
    steps = val["step"]
    if run["name"] != name or steps != list(range(1000, run["train"]["steps_run"] + 1, 1000)):
        raise ValueError(f"{name}: неполная история")
    for metric, best in run["metrics"]["best"].items():
        values = val[metric]
        if (
            len(values) != len(steps)
            or not isclose(min(values), best["value"])
            or not isclose(values[steps.index(best["step"])], best["value"])
            or not isclose(values[-1], run["metrics"]["last"][metric])
        ):
            raise ValueError(f"{name}: сводка не совпадает с историей {metric}")
    return run


def render():
    lines = [
        "# ЛР5 · Выбор шага pix2pix",
        "",
        "Валидация каждые 1000 шагов. Один сид (0), Tesla T4, FP16, размер пакета 1. "
        "G — генератор, EMA — экспоненциальное усреднение его весов. "
        "Для каждой версии шаг выбран по минимальной L1. Для обеих ошибок меньше — лучше.",
        "",
        "| Данные | Версия | Шаг | L1 на шаге | L1 в конце | LPIPS на шаге | LPIPS в конце |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for name in ("facades", "pets"):
        run = read_run(name)
        val = run["history"]["val"]
        for model in ("G", "EMA"):
            l1, lpips = val[model + "/l1"], val[model + "/lpips"]
            i = l1.index(min(l1))
            lines.append(
                f"| [{name}]({name}.json) | {model} | {val['step'][i]} | "
                f"{l1[i]:.5f} | {l1[-1]:.5f} | {lpips[i]:.5f} | {lpips[-1]:.5f} |"
            )
    lines += [
        "",
        "![Ошибка по шагам](validation.png)",
        "",
        "На обоих наборах последний генератор лучше по LPIPS и хуже по L1, "
        "чем генератор на выбранном шаге. Для Pet минимум L1 попал в первую "
        "сохранённую точку. Поведение до неё неизвестно.",
        "",
        "## Парный тест facades · 106 изображений",
        "",
        "[Данные по парам](facades_test.json). Снимки G шагов 18 000 и 30 000 сохранены в FP16. "
        "Оценка на CPU в FP32, 16 пар в пакете. Dropout включён, для обоих снимков сид равен 12345 плюс номер пакета с нуля. "
        "Дельта равна последнему значению минус выбранное. 95%-й интервал получен парным бутстрепом по изображениям, 2000 повторов.",
        "",
        "| Метрика | 18 000 | 30 000 | Δ | 95% интервал |",
        "|---|---:|---:|---:|---|",
    ]
    test = json.loads((ROOT / "facades_test.json").read_text(encoding="utf8"))
    for name, row in test["metrics"].items():
        lo, hi = row["ci95"]
        lines.append(
            f"| {name.upper()} | {row['first']:.5f} | {row['second']:.5f} | {row['delta']:+.5f} | [{lo:+.5f}, {hi:+.5f}] |"
        )
    lines += [
        "",
        "Выбор по валидации сохранил преимущество по L1 и PSNR. Для SSIM интервал включает ноль. "
        "Интервалы характеризуют разброс по изображениям при одном обучении и фиксированном шуме. "
        "L1 измерена в диапазоне от −1 до 1, PSNR и SSIM на изображениях в диапазоне от 0 до 1.",
        "",
        "## Парный тест Pet · 3669 изображений",
        "",
        "[Данные по парам](pets_test.json). На валидации минимум L1 достигнут на шаге 1000, минимум LPIPS на шаге 26 000. Сравнение двух критериев выбора проведено с включённым dropout в FP32. Разность равна второй оценке минус первая. Интервалы рассчитаны так же, как для facades.",
        "",
        "| Метрика | 1000 | 26 000 | Δ | 95% интервал |",
        "|---|---:|---:|---:|---|",
    ]
    pet = json.loads((ROOT / "pets_test.json").read_text(encoding="utf8"))
    for name, row in pet["metrics"].items():
        lo, hi = row["ci95"]
        lines.append(
            f"| {name.upper()} | {row['first']:.5f} | {row['second']:.5f} | {row['delta']:+.5f} | [{lo:+.5f}, {hi:+.5f}] |"
        )
    lines += [
        "",
        "Шаг 1000 лучше по всем трём измеренным тестовым метрикам. LPIPS на тесте не измерялась. Для сравнения с финалом нужен снимок Pet шага 30 000.",
    ]
    return "\n".join(lines) + "\n"


def plot():
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(10, 5.4), layout="constrained")
    for col, name in enumerate(("facades", "pets")):
        val = read_run(name)["history"]["val"]
        steps = [x / 1000 for x in val["step"]]
        for row, metric in enumerate(("l1", "lpips")):
            ax = axes[row, col]
            for model, color in (("G", "#006e75"), ("EMA", "#b74721")):
                ys = val[f"{model}/{metric}"]
                ax.plot(steps, ys, color=color, label=model)
                i = val[model + "/l1"].index(min(val[model + "/l1"]))
                ax.scatter(steps[i], ys[i], color=color, edgecolor="white", zorder=4)
            ax.set_ylabel(metric.upper())
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(axis="y", alpha=0.2)
            if row:
                ax.set_xlabel("Тысячи шагов")
            else:
                ax.set_title(("Facades", "Oxford-IIIT Pet")[col], loc="left")
                ax.legend(frameon=False, ncol=2)
    fig.suptitle("Валидация pix2pix  /  Точками отмечен выбор по L1", fontweight="bold")
    fig.savefig(ROOT / "validation.png", dpi=130)


if __name__ == "__main__":
    (ROOT / "README.md").write_text(render(), encoding="utf-8")
    plot()
