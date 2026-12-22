"""Pet-37. Идентификаторы и разбиение общие для всех архитектур."""

from pathlib import Path
from functools import lru_cache

import numpy as np
from torch.utils.data import Dataset
from torchvision import transforms as T
from torchvision.datasets import OxfordIIITPet

from ..core.registry import DataBundle, register_dataset


def split_indices(labels, split_seed=0, val_fraction=0.2):
    if not 0 < val_fraction < 1:
        raise ValueError("val_fraction должна лежать между 0 и 1")
    rng = np.random.default_rng(split_seed)
    labels = np.asarray(labels)
    train, val = [], []
    for label in np.unique(labels):
        indices = rng.permutation(np.flatnonzero(labels == label))
        n = round(len(indices) * val_fraction)
        if not 0 < n < len(indices):
            raise ValueError("Недостаточно примеров класса")
        val.extend(indices[:n])
        train.extend(indices[n:])
    return sorted(train), sorted(val)


@lru_cache(maxsize=4000)
def _resized(path, size):
    from PIL import Image

    with Image.open(path) as image:
        return image.convert("RGB").resize((size, size), Image.Resampling.BILINEAR)


class PetSubset(Dataset):
    def __init__(self, base, indices, size, augment):
        self.base = base
        self.indices = indices
        self.ids = [base._images[i].stem for i in indices]
        self.size = size
        ops = []
        if augment:
            ops += [
                T.RandomHorizontalFlip(),
                T.RandomRotation(10),
                T.RandomCrop(size, padding=8, padding_mode="reflect"),
            ]
        self.transform = T.Compose(
            ops + [T.ToTensor(), T.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))]
        )

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        i = self.indices[idx]
        image = _resized(self.base._images[i], self.size)
        return self.transform(image), self.base._labels[i]


@register_dataset("pet37")
def pets(root="data", download=False, size=160, augment=True, split_seed=0, val_fraction=0.2):
    base = OxfordIIITPet(Path(root), split="trainval", download=download)
    test = OxfordIIITPet(Path(root), split="test")
    if len(base.classes) != 37 or base.classes != test.classes:
        raise ValueError("Ожидается единая разметка Pet-37")
    train, val = split_indices(base._labels, split_seed, val_fraction)
    return DataBundle(
        train=PetSubset(base, train, size, augment),
        val=PetSubset(base, val, size, False),
        test=PetSubset(test, range(len(test)), size, False),
        meta={
            "in_features": 3 * size**2,
            "out_features": 37,
            "train_eval": PetSubset(base, train, size, False),
            "classes": base.classes,
        },
    )
