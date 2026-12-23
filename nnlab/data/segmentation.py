"""ЛР4. Парные преобразования снимков и целочисленных масок."""

from functools import lru_cache
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import tv_tensors
from torchvision.datasets import OxfordIIITPet
from torchvision.transforms import functional as TF, InterpolationMode, v2

from ..core.registry import DataBundle, register_dataset
from .pets import split_indices

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


def resize_pair(image, mask, size):
    x = TF.resize(TF.pil_to_tensor(image.convert("RGB")), [size, size], antialias=True)
    y = TF.resize(TF.pil_to_tensor(mask), [size, size], InterpolationMode.NEAREST)[0]
    return x, y


@lru_cache(maxsize=4000)
def pet_pair(image, mask):
    with Image.open(image) as x, Image.open(mask) as y:
        img, labels = resize_pair(x, y, 128)
    if labels.min() < 1 or labels.max() > 3:
        raise ValueError(f"Недопустимый тримап {mask}")
    return img, labels - 1


class Segmentation(Dataset):
    def __init__(self, pairs, indices, fire=False, augment=False):
        self.pairs = pairs
        self.indices = indices
        self.fire = fire
        ops = []
        if fire:
            ops.append(
                v2.RandomResizedCrop(128, scale=(0.5, 1.0), ratio=(0.8, 1.25), antialias=True)
                if augment
                else v2.Resize((128, 128), antialias=True)
            )
        if augment:
            ops.append(v2.RandomHorizontalFlip())
            if fire:
                ops.append(v2.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.15))
        self.transform = v2.Compose(
            ops + [v2.ToDtype(torch.float32, scale=True), v2.Normalize(MEAN, STD)]
        )

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        pair = self.pairs[self.indices[index]]
        x, y = pair if self.fire else pet_pair(*pair)
        x, y = self.transform(tv_tensors.Image(x), tv_tensors.Mask(y))
        return x.as_subclass(torch.Tensor), y.as_subclass(torch.Tensor).long()


def bundle(trainval, test, train_ids, val_ids, test_ids, fire):
    return DataBundle(
        train=Segmentation(trainval, train_ids, fire, True),
        val=Segmentation(trainval, val_ids, fire),
        test=Segmentation(test, test_ids, fire),
        meta={
            "train_eval": Segmentation(trainval, train_ids, fire),
            "out_features": 2 if fire else 3,
        },
    )


@register_dataset("pet_masks")
def pet_masks(root="data", download=False, split_seed=0):
    base = OxfordIIITPet(root, split="trainval", target_types="segmentation", download=download)
    test = OxfordIIITPet(root, split="test", target_types="segmentation")
    tr, va = split_indices(base._labels, split_seed)
    return bundle(
        list(zip(base._images, base._segs)),
        list(zip(test._images, test._segs)),
        tr,
        va,
        range(len(test)),
        False,
    )


@lru_cache(maxsize=1)
def fire_pairs(path):
    pairs = []
    with ZipFile(path) as z:
        names = sorted(
            n for n in z.namelist() if n.startswith("fire_seg/masks/") and n.endswith(".png")
        )
        for name in names:
            image = f"fire_seg/images/{Path(name).stem}.jpg"
            with Image.open(BytesIO(z.read(image))) as x, Image.open(BytesIO(z.read(name))) as y:
                img, mask = resize_pair(x, y, 160)
            if not set(mask.unique().tolist()) <= {0, 1, 255}:
                raise ValueError(f"Недопустимая маска {name}")
            pairs.append((img, mask))
    if not pairs:
        raise ValueError("Нет пар fire_seg/images и fire_seg/masks")
    return pairs


@register_dataset("fire_masks")
def fire_masks(path="data/fire_seg.zip", split_seed=0):
    pairs = fire_pairs(path)
    positive = np.array([bool((mask == 1).any()) for _, mask in pairs])
    rng = np.random.default_rng(split_seed)
    parts = [[], [], []]
    for group in (np.flatnonzero(positive), np.flatnonzero(~positive)):
        ids = rng.permutation(group)
        tr, va = round(len(ids) * 0.7), round(len(ids) * 0.15)
        for part, idx in zip(parts, np.split(ids, [tr, tr + va])):
            part.extend(idx.tolist())
    return bundle(pairs, pairs, *map(sorted, parts), fire=True)
