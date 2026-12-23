"""ЛР5 · NN_lab5.ipynb. Модели для автономного запуска."""

import torch
from torch import nn

from ..core.registry import register_model


LEAKY_SLOPE = 0.2  # как в статье. LeakyReLU() в Keras по умолчанию даёт 0.3, в PyTorch - 0.01,
# поэтому задаём явно
NORM_EPS = 1e-3  # epsilon BatchNormalization в Keras по умолчанию


def norm_layer(channels):
    # BatchNormalization методички всегда вызывается с training=True (при генерации тоже)
    # и при батче 1 нормирует каждую картинку по её собственным H x W. Это и есть instance
    # norm с обучаемыми масштабом и сдвигом. InstanceNorm2d(affine=True) делает при батче 1
    # ровно то же, но не зависит от размера батча: на валидации батчем 16 каждая картинка
    # нормируется сама по себе, как при обучении. BatchNorm2d взял бы статистику по всем 16
    return nn.InstanceNorm2d(channels, affine=True, eps=NORM_EPS)


def init_conv(conv):
    nn.init.normal_(conv.weight, 0.0, 0.02)  # random_normal_initializer(0., 0.02)
    if conv.bias is not None:
        nn.init.zeros_(conv.bias)  # в Keras смещения стартуют с нуля
    return conv


def downsample(in_channels, filters, size, apply_batchnorm=True):
    # Порт downsample(). Keras выводит число входных каналов сам, здесь оно задаётся явно.
    # Conv2D(strides=2, padding='same') при k=4 и чётном входе - это ровно padding=1
    assert size == 4, "padding подобран под ядро 4, как в pix2pix"
    layers = [init_conv(nn.Conv2d(in_channels, filters, size, stride=2, padding=1, bias=False))]
    if apply_batchnorm:
        layers.append(norm_layer(filters))
    layers.append(nn.LeakyReLU(LEAKY_SLOPE))
    return nn.Sequential(*layers)


def upsample(in_channels, filters, size, apply_dropout=False):
    # Порт upsample(). Conv2DTranspose(strides=2, padding='same') при k=4:
    # (H - 1) * 2 - 2 * 1 + 4 = 2H, то есть padding=1 ровно удваивает размер
    assert size == 4
    layers = [
        init_conv(nn.ConvTranspose2d(in_channels, filters, size, stride=2, padding=1, bias=False)),
        norm_layer(filters),
    ]
    if apply_dropout:
        layers.append(nn.Dropout(0.5))
    layers.append(nn.ReLU(inplace=True))
    return nn.Sequential(*layers)


OUTPUT_CHANNELS = 3


class Generator(nn.Module):
    # Генератор методички: down_stack, up_stack, сквозные соединения конкатенацией.
    # Одно отличие, и оно намеренное. Восьмой downsample даёт карту 1x1, и в методичке после
    # него стоит BatchNormalization. При батче 1 и training=True среднее по 1x1 равно самому
    # значению, x - mean = 0, и выход горла - константа beta: глубже 2x2 сеть о картинке
    # ничего не знает, всё держится на сквозных соединениях. PyTorch такую нормировку
    # вообще не выполнит (ошибка "Expected more than 1 spatial element"). В эталонной
    # реализации авторов у самого внутреннего блока нормировки нет - так и делаем
    def __init__(self, in_channels=3, out_channels=OUTPUT_CHANNELS):
        super().__init__()
        down_spec = [
            (64, False),  # (batch_size, 64, 128, 128)
            (128, True),  # (batch_size, 128, 64, 64)
            (256, True),  # (batch_size, 256, 32, 32)
            (512, True),  # (batch_size, 512, 16, 16)
            (512, True),  # (batch_size, 512, 8, 8)
            (512, True),  # (batch_size, 512, 4, 4)
            (512, True),  # (batch_size, 512, 2, 2)
            (512, False),
        ]  # (batch_size, 512, 1, 1) - горло, без нормировки (см. выше)
        up_spec = [
            (512, True),  # (batch_size, 1024, 2, 2) - после конкатенации со скипом
            (512, True),  # (batch_size, 1024, 4, 4)
            (512, True),  # (batch_size, 1024, 8, 8)
            (512, False),  # (batch_size, 1024, 16, 16)
            (256, False),  # (batch_size, 512, 32, 32)
            (128, False),  # (batch_size, 256, 64, 64)
            (64, False),
        ]  # (batch_size, 128, 128, 128)
        downs, ch = [], in_channels
        for filters, norm in down_spec:
            downs.append(downsample(ch, filters, 4, apply_batchnorm=norm))
            ch = filters
        skip_channels = [f for f, _ in down_spec][:-1][::-1]
        ups = []
        for (filters, drop), skip_ch in zip(up_spec, skip_channels):
            ups.append(upsample(ch, filters, 4, apply_dropout=drop))
            ch = filters + skip_ch  # конкатенация добавляет каналы скипа
        self.down_stack = nn.ModuleList(downs)
        self.up_stack = nn.ModuleList(ups)
        self.last = init_conv(nn.ConvTranspose2d(ch, out_channels, 4, stride=2, padding=1))

    def forward(self, x):
        skips = []
        for down in self.down_stack:
            x = down(x)
            skips.append(x)
        for up, skip in zip(self.up_stack, reversed(skips[:-1])):
            x = up(x)
            x = torch.cat([x, skip], dim=1)
        return torch.tanh(self.last(x))  # activation='tanh'


class Discriminator(nn.Module):
    # PatchGAN методички: на вход - пара (разметка, фото), на выходе карта 30x30 логитов.
    # Каждый логит видит участок входа 70x70 и отвечает "настоящий ли этот участок"
    def __init__(self, in_channels=3, target_channels=3):
        super().__init__()
        self.down1 = downsample(in_channels + target_channels, 64, 4, False)  # (bs, 64, 128, 128)
        self.down2 = downsample(64, 128, 4)  # (bs, 128, 64, 64)
        self.down3 = downsample(128, 256, 4)  # (bs, 256, 32, 32)
        self.zero_pad1 = nn.ZeroPad2d(1)  # (bs, 256, 34, 34)
        self.conv = init_conv(nn.Conv2d(256, 512, 4, stride=1, bias=False))  # (bs, 512, 31, 31)
        self.batchnorm1 = norm_layer(512)
        self.leaky_relu = nn.LeakyReLU(LEAKY_SLOPE)
        self.zero_pad2 = nn.ZeroPad2d(1)  # (bs, 512, 33, 33)
        self.last = init_conv(nn.Conv2d(512, 1, 4, stride=1))  # (bs, 1, 30, 30)

    def forward(self, inp, tar):
        x = torch.cat([inp, tar], dim=1)  # concatenate([inp, tar])
        x = self.down3(self.down2(self.down1(x)))
        x = self.leaky_relu(self.batchnorm1(self.conv(self.zero_pad1(x))))
        return self.last(self.zero_pad2(x))


LAMBDA = 100  # выбрано в pix2pix
loss_object = nn.BCEWithLogitsLoss()  # BinaryCrossentropy(from_logits=True)
# Порядок аргументов в PyTorch обратный: loss(предсказание, цель), в Keras - loss(цель, предсказание)


def generator_loss(disc_generated_output, gen_output, target):
    gan_loss = loss_object(disc_generated_output, torch.ones_like(disc_generated_output))
    l1_loss = (target - gen_output).abs().mean()  # mean absolute error
    total_gen_loss = gan_loss + LAMBDA * l1_loss
    return total_gen_loss, gan_loss, l1_loss


def discriminator_loss(disc_real_output, disc_generated_output):
    real_loss = loss_object(disc_real_output, torch.ones_like(disc_real_output))
    generated_loss = loss_object(disc_generated_output, torch.zeros_like(disc_generated_output))
    # В статье эта сумма делится на 2, чтобы D учился медленнее G. Здесь - как в методичке, см. З1.4
    return real_loss + generated_loss


def make_optimizers(generator, discriminator):
    # Adam(2e-4, beta_1=0.5); beta_2 = 0.999 - как по умолчанию в Keras
    return (
        torch.optim.Adam(generator.parameters(), lr=2e-4, betas=(0.5, 0.999)),
        torch.optim.Adam(discriminator.parameters(), lr=2e-4, betas=(0.5, 0.999)),
    )


@register_model("pix2pix")
def build_pix2pix(*, data_meta):
    return nn.ModuleDict({"G": Generator(), "D": Discriminator()})
