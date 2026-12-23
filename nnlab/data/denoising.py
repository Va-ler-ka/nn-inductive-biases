"""Парные изображения ЛР2. Фиксированный шум для сравнения глубины."""

import torch
from torch.utils.data import Dataset, TensorDataset
from torchvision.datasets import MNIST, OxfordIIITPet
from torchvision.transforms import functional as TF

from .pets import _resized, split_indices

from ..core.registry import DataBundle, register_dataset


@register_dataset("mnist_noise")
def mnist_noise(root="data", download=False, noise_seed=0):
    generator = torch.Generator().manual_seed(noise_seed)

    def pairs(train):
        raw = MNIST(root, train=train, download=download).data
        clean = raw.unsqueeze(1).float().div_(255)
        noisy = torch.normal(0.5, 0.5, size=clean.shape, generator=generator)
        noisy.add_(clean).clamp_(0, 1)
        return TensorDataset(noisy, clean)

    return DataBundle(train=pairs(True), test=pairs(False), meta={"image_size": 28})


class PetNoise(Dataset):
    """Фиксированная реализация шума на изображение для парного сравнения."""

    def __init__(self, base, indices, noise_seed, sigma):
        self.base, self.indices = base, indices
        self.noise_seed, self.sigma = noise_seed, sigma

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        i = int(self.indices[index])
        clean = TF.to_tensor(_resized(self.base._images[i], 128).convert("L"))
        generator = torch.Generator().manual_seed(self.noise_seed + i)
        noisy = (clean + self.sigma * torch.randn(clean.shape, generator=generator)).clamp(0, 1)
        x = TF.normalize(noisy.repeat(3, 1, 1), [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        return x, clean


@register_dataset("pet_noise")
def pet_noise(root="data", download=False, split_seed=0, noise_seed=0, sigma=0.25):
    base = OxfordIIITPet(root, split="trainval", download=download)
    tr, va = split_indices(base._labels, split_seed)
    return DataBundle(
        train=PetNoise(base, tr, noise_seed, sigma),
        val=PetNoise(base, va, noise_seed, sigma),
        meta={"out_features": 1},
    )
