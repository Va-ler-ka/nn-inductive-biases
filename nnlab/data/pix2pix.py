"""Пары маска → фото ЛР5. Все разбиения используют один декодер данных."""

import tarfile
from pathlib import Path

from PIL import Image
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import Dataset, Subset
from torchvision.datasets import OxfordIIITPet
from torchvision.transforms.functional import pil_to_tensor

from ..core.registry import register_dataset, DataBundle
from .segmentation import resize_pair
from .pets import split_indices


def facades(path, split="test"):
    n = {"train": 400, "val": 100, "test": 106}[split]
    pairs = {}
    with tarfile.open(path, "r:gz") as archive:
        for item in archive:
            if (
                not item.isfile()
                or not item.name.startswith(f"facades/{split}/")
                or not item.name.endswith(".jpg")
            ):
                continue
            idx = int(Path(item.name).stem)
            if idx in pairs or item.size > 10000000:
                raise ValueError(item.name)
            with archive.extractfile(item) as f, Image.open(f) as im:
                if im.size != (512, 256):
                    raise ValueError(item.name)
                left, right = pil_to_tensor(im.convert("RGB")).chunk(2, -1)
                pairs[idx] = (right, left)
    if sorted(pairs) != list(range(1, n + 1)):
        raise ValueError(f"Нужны все {n} пар facades {split}")
    return [pairs[i] for i in sorted(pairs)]


class Pets(Dataset):
    def __init__(self, root, split="test"):
        self.cache = {} if split == "trainval" else None
        self.base = OxfordIIITPet(root, split=split, target_types="segmentation")
        if split == "test" and len(self.base) != 3669:
            raise ValueError("Нужен официальный test Pet")

    def __getitem__(self, i):
        if self.cache is not None and i in self.cache:
            image, mask = self.cache[i]
        else:
            image, mask = resize_pair(*self.base[i], 256)
            if self.cache is not None:
                self.cache[i] = (image, mask)
        x = torch.nn.functional.one_hot(mask.long() - 1, 3).permute(2, 0, 1).byte() * 255
        return x, image

    def __len__(self):
        return len(self.base)


@register_dataset("paired_images")
def paired_images(source, root="data"):
    if source == "facades":
        path = Path(root) / "facades.tar.gz"
        return DataBundle(facades(path, "train"), facades(path, "val"))
    if source != "pets":
        raise ValueError(source)
    base = Pets(root, "trainval")
    train, val = split_indices(base.base._labels)
    sub = np.sort(np.random.default_rng(0).choice(val, 200, replace=False)).tolist()
    return DataBundle(Subset(base, train), Subset(base, sub))


def train_pair(dataset, step, seed):
    """Номер шага с нуля задаёт позицию, кроп и отражение независимо от возобновления."""

    def rng(key, index):
        value = int(np.random.SeedSequence([seed, key, index]).generate_state(1)[0])
        return torch.Generator().manual_seed(value)

    epoch, pos = divmod(step, len(dataset))
    index = int(torch.randperm(len(dataset), generator=rng(0, epoch))[pos])
    x, y = dataset[index]
    g = rng(1, step)
    x = F.interpolate(x[None].float(), size=286, mode="nearest")
    y = F.interpolate(
        y[None].float(), size=286, mode="bilinear", align_corners=False, antialias=True
    )
    top, left = torch.randint(31, (2,), generator=g).tolist()
    flip = torch.rand(1, generator=g).item() > 0.5

    def crop(t):
        t = t[:, :, top : top + 256, left : left + 256] / 127.5 - 1
        return t.flip(-1) if flip else t

    return crop(x), crop(y)
