"""ЛР2 · NN_lab2_last.ipynb. Модели для автономного запуска."""

from torch import nn
from ..core.registry import register_model
import numpy as np


class ConvAutoencoder(nn.Module):
    # layer_filters задаёт и глубину, и ширину: [32, 64] - модель из методички,
    # [32, 64, 128] - альтернативная модель с тремя свёртками (пункт 3 задания)
    def __init__(self, layer_filters, latent_dim=16, image_size=28, kernel_size=3):
        super().__init__()

        # считаем пространственные размеры заранее: они понадобятся декодеру,
        # чтобы точно вернуться к 28x28 (в Keras это K.int_shape(x))
        sizes = [image_size]
        for _ in layer_filters:
            sizes.append((sizes[-1] + 2 * 1 - kernel_size) // 2 + 1)

        encoder_layers = []
        in_ch = 1
        for f in layer_filters:
            encoder_layers += [
                nn.Conv2d(in_ch, f, kernel_size, stride=2, padding=1),
                nn.ReLU(inplace=True),
            ]
            in_ch = f
        self.shape_before_flatten = (layer_filters[-1], sizes[-1], sizes[-1])
        flat_dim = int(np.prod(self.shape_before_flatten))
        encoder_layers += [nn.Flatten(), nn.Linear(flat_dim, latent_dim)]
        self.encoder = nn.Sequential(*encoder_layers)

        decoder_layers = [
            nn.Linear(latent_dim, flat_dim),
            nn.Unflatten(1, self.shape_before_flatten),
        ]
        # разворачиваем в обратном порядке; output_padding подбирается под
        # нужный размер выхода, иначе 7 -> 4 -> 7 не сойдётся обратно
        in_ch = layer_filters[-1]
        for i in range(len(layer_filters) - 1, -1, -1):
            out_ch = layer_filters[i]
            src, dst = sizes[i + 1], sizes[i]
            output_padding = dst - ((src - 1) * 2 - 2 * 1 + kernel_size)
            decoder_layers += [
                nn.ConvTranspose2d(
                    in_ch, out_ch, kernel_size, stride=2, padding=1, output_padding=output_padding
                ),
                nn.ReLU(inplace=True),
            ]
            in_ch = out_ch
        decoder_layers += [
            nn.ConvTranspose2d(in_ch, 1, kernel_size, padding=1),
            nn.Sigmoid(),  # яркость пикселя лежит в [0, 1]
        ]
        self.decoder = nn.Sequential(*decoder_layers)

    def forward(self, x):
        return self.decoder(self.encoder(x))


@register_model("autoencoder")
def build_autoencoder(*, data_meta, layer_filters, latent_dim=16):
    return ConvAutoencoder(layer_filters, latent_dim, image_size=data_meta["image_size"])
