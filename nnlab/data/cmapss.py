"""Окна FD001 из ЛР3. Все признаки нормируются по обучающим двигателям."""

from pathlib import Path

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset

from ..core.registry import DataBundle, register_dataset


class Windows(Dataset):
    def __init__(self, series, stride, seed, padding, last_rul=None, context=150):
        self.series = series
        self.padding = padding
        self.windows = []
        rng = np.random.default_rng(seed)
        for unit, x in series.items():
            n = len(x)
            if last_rul is not None:
                self.windows.append((unit, max(0, n - context), n, float(last_rul[unit - 1])))
            else:
                for end in range(50, n + 1, stride):
                    length = int(rng.integers(50, min(150, end) + 1))
                    self.windows.append((unit, end - min(length, context), end, n - end))

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, index):
        unit, start, end, target = self.windows[index]
        return self.series[unit][start:end], min(target, 150)

    def batch_sampler(self, size, generator, shuffle):
        if self.padding == "bucket":
            return LengthBatches(self, size, generator, shuffle)
        return None

    def collate(self, items):
        xs, ys = zip(*items)
        lengths = torch.tensor([len(x) for x in xs])
        inputs = pad_sequence(xs, batch_first=True)
        if self.padding == "global":
            inputs = torch.nn.functional.pad(inputs, (0, 0, 0, 150 - inputs.shape[1]))
        return (inputs, lengths), torch.tensor(ys, dtype=torch.float32)


class LengthBatches:
    """Соседние длины в одном пакете, порядок пакетов меняется каждую эпоху."""

    def __init__(self, dataset, size, generator, shuffle):
        order = sorted(
            range(len(dataset)), key=lambda i: dataset.windows[i][2] - dataset.windows[i][1]
        )
        self.groups = [order[i : i + size] for i in range(0, len(order), size)]
        self.generator = generator
        self.shuffle = shuffle

    def __len__(self):
        return len(self.groups)

    def __iter__(self):
        if self.shuffle:
            for i in torch.randperm(len(self), generator=self.generator):
                yield self.groups[i]
        else:
            yield from self.groups


def normalized_series(rows, units, keep, mean, std):
    series = {}
    for unit in sorted(units):
        data = rows[rows[:, 0] == unit]
        if not np.array_equal(data[:, 1], np.arange(1, len(data) + 1)):
            raise ValueError("Нарушена последовательность тактов")
        series[int(unit)] = torch.tensor((data[:, 2:][:, keep] - mean) / std, dtype=torch.float32)
    return series


@register_dataset("fd001")
def fd001(root="data/CMAPSS", split_seed=0, padding="batch", context=150):
    if context not in (50, 150):
        raise ValueError("Ожидается контекст 50 или 150")
    if padding not in ("batch", "global", "bucket"):
        raise ValueError(padding)
    root = Path(root)
    train, test, answers = [np.loadtxt(root / f"{s}_FD001.txt") for s in ("train", "test", "RUL")]
    if train.shape != (20631, 26) or test.shape != (13096, 26) or answers.shape != (100,):
        raise ValueError("Ожидаются исходные файлы FD001")
    ids = np.arange(1, 101)
    if not all(np.array_equal(np.unique(x[:, 0]), ids) for x in (train, test)):
        raise ValueError("Неверные ID двигателей")
    order = np.random.default_rng(split_seed).permutation(ids)
    fit = train[np.isin(train[:, 0], order[20:]), 2:]
    keep = np.ptp(fit, axis=0) > 0
    mean = fit[:, keep].mean(0)
    std = fit[:, keep].std(0, ddof=1)

    def series(rows, units):
        return normalized_series(rows, units, keep, mean, std)

    return DataBundle(
        train=Windows(series(train, order[20:]), 2, split_seed, padding, context=context),
        val=Windows(series(train, order[:20]), 1, split_seed + 1, padding, context=context),
        test=Windows(series(test, ids), 1, split_seed, padding, answers, context=context),
        meta={"in_features": int(keep.sum()), "mean": mean, "std": std},
    )
