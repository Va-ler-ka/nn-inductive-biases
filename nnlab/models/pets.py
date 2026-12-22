"""Классификаторы Pet-37. Выход перед последним Linear служит эмбеддингом."""

from torch import nn
from torchvision.models import mobilenet_v2, MobileNet_V2_Weights

from ..core.registry import register_model


@register_model("pet_cnn")
def cnn(*, data_meta):
    layers = []
    channels = 3
    for width in (32, 64, 128, 256):
        for stride in (2, 1):
            layers.extend(
                [
                    nn.Conv2d(channels, width, 3, stride, 1, bias=False),
                    nn.BatchNorm2d(width),
                    nn.ReLU(),
                ]
            )
            channels = width
    return nn.Sequential(
        *layers,
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Linear(channels, data_meta["out_features"]),
    )


class PetMobile(nn.Module):
    def __init__(self, classes, pretrained):
        super().__init__()
        weights = MobileNet_V2_Weights.IMAGENET1K_V1 if pretrained else None
        self.features = mobilenet_v2(weights=weights).features
        self.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(1280, classes))
        self.unfreeze(len(self.features))

    def unfreeze(self, first):
        if not 0 <= first <= len(self.features):
            raise ValueError("Нет такого блока MobileNetV2")
        self.first = first
        for i, block in enumerate(self.features):
            block.requires_grad_(i >= first)

    def train(self, mode=True):
        super().train(mode)
        for i, block in enumerate(self.features):
            if i < self.first:
                block.eval()
        return self

    def forward(self, x):
        return self.head(self.features(x).mean((2, 3)))


@register_model("pet_mobile")
def mobile(*, data_meta, pretrained=True):
    return PetMobile(data_meta["out_features"], pretrained)
