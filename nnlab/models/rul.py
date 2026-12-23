"""Прогноз ресурса в тактах. Внутренний масштаб сети — 150 тактов."""

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence

from ..core.registry import register_model


class WindowMLP(nn.Module):
    # Полносвязный baseline. Последние 50 тактов окна разворачиваются в один вектор
    # 50 x 17 = 850 чисел. Порядок тактов сеть видит только как номер входа: общих
    # весов во времени нет, и что "такт 49 после такта 48", ей приходится учить заново
    # для каждой пары входов. 50 - минимальная длина окна при обучении: длиннее брать
    # нельзя, MLP нужен вход фиксированного размера. Это и есть цена отсутствия
    # рекуррентности: LSTM видит всё окно до 150 тактов, MLP - только последние 50
    def __init__(self, n_features, window=50, hidden=(128, 64), dropout=0.2):
        super().__init__()
        layers, d = [], n_features * window
        for h in hidden:
            layers += [nn.Linear(d, h), nn.ReLU(), nn.Dropout(dropout)]
            d = h
        layers.append(nn.Linear(d, 1))
        self.net = nn.Sequential(*layers)
        self.window = window

    def forward(self, x, lengths):
        # индексы последних window НАСТОЯЩИХ тактов каждого окна (нули дополнения
        # в конце не берём). Тестовые записи короче 50 тактов дополняются слева
        # повтором первого такта: clamp(min=0) повторяет индекс 0
        idx = (
            lengths.to(x.device).unsqueeze(1)
            - self.window
            + torch.arange(self.window, device=x.device)
        )
        idx = idx.clamp(min=0).unsqueeze(-1).expand(-1, -1, x.shape[2])
        last = torch.gather(x, 1, idx)
        return 150 * self.net(last.flatten(1)).squeeze(1)


def packed_apply(fn, packed):
    # Применяет fn к упакованной последовательности. В packed.data лежат только
    # настоящие такты всех окон батча, без нулей дополнения. Поэтому dropout и
    # BatchNorm, применённые к packed.data, автоматически работают "с маской":
    # статистики BatchNorm считаются только по реальным данным
    return packed._replace(data=fn(packed.data))


class RULLSTM(nn.Module):
    # Порт модели методички: Masking -> LSTM(128, return_sequences) -> LSTM(64) -> Dense(1)
    #   dropout_in  - dropout=0.2 первого слоя Keras: dropout на входе LSTM;
    #   dropout_mid - dropout=0.5 второго слоя: dropout на его входе, то есть между слоями.
    #   recurrent_dropout у nn.LSTM нет (как и в задании 1).
    #   batch_norm  - п. 2.11: BatchNorm между слоями LSTM, по упакованным данным.
    #   use_packing=False - контрольный вариант "без маски" для п. 2.10
    def __init__(
        self,
        n_features,
        hidden=128,
        dropout_in=0.2,
        dropout_mid=0.5,
        batch_norm=False,
        use_packing=True,
    ):
        super().__init__()
        self.drop_in = nn.Dropout(dropout_in)
        self.lstm1 = nn.LSTM(n_features, hidden, batch_first=True)
        self.norm = nn.BatchNorm1d(hidden) if batch_norm else nn.Identity()
        self.drop_mid = nn.Dropout(dropout_mid)
        self.lstm2 = nn.LSTM(hidden, hidden // 2, batch_first=True)  # numHiddenUnits/2
        self.head = nn.Linear(hidden // 2, 1)
        self.use_packing = use_packing

    def forward(self, x, lengths):
        x = self.drop_in(x)
        if self.use_packing:
            x = pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
            out, _ = self.lstm1(x)
            out = packed_apply(lambda d: self.drop_mid(self.norm(d)), out)
        else:
            out, _ = self.lstm1(x)
            # без упаковки BatchNorm видит и нули дополнения - это часть "цены" отсутствия маски
            out = self.drop_mid(self.norm(out.transpose(1, 2)).transpose(1, 2))
        # h_n второго слоя - состояние после последнего НАСТОЯЩЕГО такта
        # (return_sequences=False в Keras)
        _, (h_n, _) = self.lstm2(out)
        return 150 * self.head(h_n[-1]).squeeze(1)


@register_model("window_mlp")
def mlp(*, data_meta, **kwargs):
    return WindowMLP(data_meta["in_features"], **kwargs)


@register_model("rul_lstm")
def lstm(*, data_meta, **kwargs):
    return RULLSTM(data_meta["in_features"], **kwargs)
