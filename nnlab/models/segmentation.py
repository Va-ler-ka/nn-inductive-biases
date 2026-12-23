"""ЛР4 · NN_lab4_last.ipynb. Модели для автономного запуска."""

import torch
from torch import nn
from torchvision.models import mobilenet_v2, MobileNet_V2_Weights
from torchvision.models.feature_extraction import create_feature_extractor

from ..core.registry import register_model

NUM_CLASSES, IMG_SIZE = 3, 128

# Слои MobileNetV2 для сквозных соединений: имена Keras -> узлы torchvision.
# В Keras блоки нумеруются с нуля начиная со второго (block_0 - это первый
# InvertedResidual), а в torchvision features[0] - входная свёртка. Поэтому
# block_k в Keras - это features[k + 1]. Внутри блока conv[0] - расширяющая
# свёртка с BN и ReLU6 (expand_relu), conv[2] - проецирующая свёртка до BN (project)
SKIP_NODES = {
    "features.2.conv.0": "block_1_expand_relu",  # 64x64
    "features.4.conv.0": "block_3_expand_relu",  # 32x32
    "features.7.conv.0": "block_6_expand_relu",  # 16x16
    "features.14.conv.0": "block_13_expand_relu",  # 8x8
    "features.17.conv.2": "block_16_project",  # 4x4
}
N_ENC_BLOCKS = 18  # features[0..17] - всё, что нужно энкодеру; features[18] не используется


# Убеждаемся, что такие узлы в графе действительно есть
def upsample(in_channels, filters, size=3, apply_dropout=False, dropout=0.5):
    # Порт upsample() из методички. Conv2DTranspose(strides=2, padding='same')
    # в PyTorch задаётся явно: padding и output_padding подобраны так, чтобы
    # размер ровно удваивался, (H - 1) * 2 - 2p + k + op = 2H
    padding = (size - 1) // 2
    output_padding = 2 + 2 * padding - size
    conv = nn.ConvTranspose2d(
        in_channels,
        filters,
        size,
        stride=2,
        padding=padding,
        output_padding=output_padding,
        bias=False,
    )
    nn.init.normal_(conv.weight, 0.0, 0.02)  # random_normal_initializer(0., 0.02)
    layers = [conv, nn.BatchNorm2d(filters)]
    if apply_dropout:
        layers.append(nn.Dropout(dropout))
    layers.append(nn.ReLU(inplace=True))
    return nn.Sequential(*layers)


class UNet(nn.Module):
    # U-Net методички с двумя переключателями:
    #   skips          - есть ли сквозные соединения (False - обычный энкодер-декодер,
    #                    нужен для абляции: всё остальное в сети совпадает);
    #   dropout_blocks - в скольких первых блоках декодера стоит dropout (З1.1).
    #                    Как в pix2pix, откуда взят upsample(): в ближних к горлу блоках
    def __init__(
        self,
        num_classes=NUM_CLASSES,
        skips=True,
        dropout_blocks=0,
        dropout=0.5,
        decoder_filters=(512, 256, 128, 64),
        pretrained=True,
        img_size=IMG_SIZE,
        reconstruct=False,
    ):
        super().__init__()
        weights = MobileNet_V2_Weights.IMAGENET1K_V1 if pretrained else None
        self.encoder = create_feature_extractor(
            mobilenet_v2(weights=weights), return_nodes=SKIP_NODES
        )
        self.first = 0
        self.reconstruct = reconstruct
        self.skips = skips

        # число каналов на выходах энкодера узнаём пробным прогоном,
        # а не переписываем руками из таблицы (в Keras это видно в summary)
        self.encoder.eval()
        with torch.no_grad():
            feats = self.encoder(torch.zeros(1, 3, img_size, img_size))
        self.skip_shapes = {k: tuple(v.shape[1:]) for k, v in feats.items()}
        channels = [shape[0] for shape in self.skip_shapes.values()]

        ups, in_ch = [], channels[-1]
        for i, (filters, skip_ch) in enumerate(zip(decoder_filters, reversed(channels[:-1]))):
            ups.append(
                upsample(in_ch, filters, 3, apply_dropout=i < dropout_blocks, dropout=dropout)
            )
            in_ch = filters + skip_ch if skips else filters  # конкатенация добавляет каналы скипа
        self.ups = nn.ModuleList(ups)
        # последний слой: 64x64 -> 128x128, на выходе логиты классов
        self.last = nn.ConvTranspose2d(in_ch, num_classes, 3, stride=2, padding=1, output_padding=1)

    def forward(self, x):
        feats = list(self.encoder(x).values())
        x = feats[-1]
        for up, skip in zip(self.ups, reversed(feats[:-1])):
            x = up(x)
            if self.skips:
                x = torch.cat([x, skip], dim=1)
        logits = self.last(x)
        return logits.sigmoid() if self.reconstruct else logits

    def unfreeze(self, first):
        if not 0 <= first <= N_ENC_BLOCKS:
            raise ValueError(first)
        self.first = first
        for name, param in self.encoder.named_parameters():
            param.requires_grad_(int(name.split(".")[1]) >= first)

    def train(self, mode=True):
        super().train(mode)
        for name, module in self.encoder.named_modules():
            if isinstance(module, nn.BatchNorm2d) and int(name.split(".")[1]) < self.first:
                module.eval()
        return self

    def optimizer_groups(self, encoder_lr):
        return [
            {"params": self.encoder.parameters(), "lr": encoder_lr, "encoder": True},
            {"params": [*self.ups.parameters(), *self.last.parameters()]},
        ]


def load_lab4(path):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    model = UNet(num_classes=payload["num_classes"], pretrained=False, **payload["model_kw"])
    model.load_state_dict(payload["state_dict"])
    return model


@register_model("unet")
def build_unet(*, data_meta, frozen_until=18, pet_weights=None, **kwargs):
    if pet_weights:
        if data_meta["out_features"] != 2 or kwargs:
            raise ValueError("Для переноса Pet → огонь архитектура задаётся весами ЛР4")
        model = load_lab4(pet_weights)
        if model.last.out_channels != 3:
            raise ValueError("Нужны веса трёхклассовой модели Pet")
        model.last = nn.ConvTranspose2d(
            model.last.in_channels, 2, 3, stride=2, padding=1, output_padding=1
        )
    else:
        model = UNet(num_classes=data_meta["out_features"], **kwargs)
    model.unfreeze(frozen_until)
    return model
