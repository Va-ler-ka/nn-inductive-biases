"""E3.4. Проверка маскирования и короткий замер обучения BiLSTM на CPU."""

import copy
from statistics import median
from time import perf_counter

import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from nnlab.core.results import REPO_ROOT
from nnlab.data.reuters import reuters
from nnlab.models.text import TextLSTM


@torch.no_grad()
def padding_check(model, examples):
    model.eval()
    padded = pad_sequence(examples, batch_first=True)
    reference = torch.cat([model(x[None]) for x in examples])
    packed = model(padded)
    torch.testing.assert_close(packed, reference, rtol=1e-4, atol=1e-6)
    control = copy.deepcopy(model)
    control.use_packing = False
    return (
        (packed - reference).abs().max().item(),
        (control(padded) - reference).abs().max().item(),
    )


def batches(examples, size, sorted_by_length):
    order = list(range(len(examples)))
    if sorted_by_length:
        order.sort(key=lambda i: len(examples[i][0]))
    longest = max(len(x) for x, _ in examples)
    for start in range(0, len(order), size):
        items = [examples[i] for i in order[start : start + size]]
        x, y = zip(*items)
        padded = pad_sequence(x, batch_first=True)
        if not sorted_by_length:
            padded = F.pad(padded, (0, longest - padded.shape[1]))
        yield padded, torch.tensor(y)


def measure(base, examples, size, sort):
    model = copy.deepcopy(base).train()
    opt = torch.optim.Adam(model.parameters(), lr=0.001)
    total = 0
    start = perf_counter()
    for x, y in batches(examples, size, sort):
        opt.zero_grad(set_to_none=True)
        F.cross_entropy(model(x), y).backward()
        opt.step()
        total += x.numel()
    return total, perf_counter() - start


def main():
    torch.set_num_threads(2)
    torch.manual_seed(0)
    train = reuters("tokens").train
    examples = [train[i] for i in torch.randperm(len(train))[:128].tolist()]
    base = TextLSTM(emb_dropout=0.1, dropout=0.1)
    packed, raw = padding_check(base, [x for x, _ in examples[:8]])
    lines = [
        "# E3.4 · Длины текстов Reuters",
        "",
        "Максимальное отклонение логитов BiLSTM от обработки восьми текстов по одному "
        f"составило {packed:.3g} с упаковкой и {raw:.4f} без неё. "
        "Сравниваем в режиме оценки с отключённым dropout.",
        "",
        "Время одного прохода обучения по 128 фиксированным примерам train, CPU, "
        "два потока, медиана трёх повторов после прогрева. Обе схемы используют упаковку. "
        "Глобальное дополнение берёт максимум по этим 128 текстам. Общее число позиций "
        "включает нули. Замер не оценивает сходимость или время полной эпохи.",
        "",
        "| Размер пакета | Схема | Позиций | Секунды |",
        "|---:|---|---:|---:|",
    ]
    measure(base, examples[:8], 8, True)
    for size in (32, 64):
        for sort in (False, True):
            runs = [measure(base, examples, size, sort) for _ in range(3)]
            label = "Сортировка и локальное дополнение" if sort else "Глобальное дополнение"
            lines.append(f"| {size} | {label} | {runs[0][0]} | {median(t for _,t in runs):.3f} |")
    path = REPO_ROOT / "results/reuters_batches.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
