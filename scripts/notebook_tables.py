"""Воспроизводимое извлечение таблиц без исполнения кода Colab."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TABLES = {
    2: [(17, "Породы Pet"), (29, "MNIST"), (38, "Яркость Pet")],
    3: [(37, "Темы Reuters"), (83, "Ресурс двигателя")],
    4: [(31, "Сегментация Pet"), (51, "Огонь")],
    6: [(16, "Cora"), (32, "BBBP")],
}


def render():
    lines = [
        "# Сохранённые результаты Colab",
        "",
        "Таблицы извлечены командой `python -m scripts.notebook_tables`. "
        "Нумерация ячеек начинается с нуля. Для ЛР6 взяты таблицы из авторских выводов. "
        "Локальные запуски ЛР1 собраны [отдельно](summary.md). "
        "Для ЛР5 отдельно доступны [валидационные кривые](pix2pix/README.md).",
    ]
    for lab, sections in TABLES.items():
        (path,) = (ROOT / "colab").glob(f"NN_lab{lab}*.ipynb")
        cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
        for index, title in sections:
            cell = cells[index]
            lines.extend(
                ["", f"## {title}", "", f"[ЛР{lab}, ячейка {index}](../colab/{path.name})", ""]
            )
            if cell["cell_type"] == "markdown":
                rows = [s for s in "".join(cell["source"]).splitlines() if s.startswith("|")]
                if len(rows) < 3:
                    raise ValueError(f"{title} — таблица не найдена")
                for row in rows:
                    if row.startswith("| Сид "):
                        lines.append("")
                    lines.append(row)
            else:
                table = "".join(
                    "".join(out["text"]) for out in cell["outputs"] if out.get("name") == "stdout"
                ).strip()
                if not table:
                    raise ValueError(f"{title} — нет вывода")
                lines.extend(["```text", table, "```"])
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    (ROOT / "results" / "colab.md").write_text(render(), encoding="utf-8")
