"""Парные изображения ЛР2. Фиксированный шум для сравнения глубины."""

import torch
from torch.utils.data import TensorDataset
from torchvision.datasets import MNIST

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
