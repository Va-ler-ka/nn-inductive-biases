"""ЛР3 · NN_lab3_last.ipynb. Модели для автономного запуска."""

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence

from torch.nn import functional as F
from ..core.registry import register_model

NUM_WORDS, NUM_CLASSES, PAD, UNK = 10000, 5, 0, 1


class TextLSTM(nn.Module):
    # Embedding -> двунаправленный LSTM -> Linear, как model2 в методичке.
    #
    # Маскирование. В Keras это Embedding(mask_zero=True). В PyTorch маски нет,
    # честный аналог - упаковка (pack_padded_sequence): LSTM получает настоящие
    # длины и физически не делает шагов по нулям. Для BiLSTM это критично:
    # без упаковки обратный проход начинал бы чтение с хвоста из нулей.
    # use_packing=False оставлен намеренно - как контрольный вариант "без маски".
    #
    # Dropout. У nn.LSTM нет recurrent_dropout (в Keras он к тому же выключает
    # быстрое cuDNN-ядро). Аналог dropout=0.1 из методички - dropout на входе
    # LSTM, то есть на эмбеддингах; второй dropout - перед выходным слоем.
    # word_dropout - замена случайных слов на <unk> во время обучения
    # (регуляризация, специфичная для текста; используется в п. 1.5)
    def __init__(
        self,
        vocab_size=NUM_WORDS,
        num_classes=NUM_CLASSES,
        emb_dim=40,
        hidden=45,
        emb_dropout=0.0,
        dropout=0.0,
        word_dropout=0.0,
        use_packing=True,
    ):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=PAD)
        self.emb_dropout = nn.Dropout(emb_dropout)
        self.lstm = nn.LSTM(emb_dim, hidden, batch_first=True, bidirectional=True)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(2 * hidden, num_classes)
        self.word_dropout = word_dropout
        self.use_packing = use_packing

    def forward(self, tokens, lengths=None):
        if lengths is None:
            lengths = (tokens != PAD).sum(dim=1)
        if self.training and self.word_dropout > 0:
            drop = (torch.rand(tokens.shape, device=tokens.device) < self.word_dropout) & (
                tokens != PAD
            )
            tokens = tokens.masked_fill(drop, UNK)
        x = self.emb_dropout(self.embedding(tokens))
        if self.use_packing:
            # длины обязаны лежать на CPU; enforce_sorted=False - батч не обязан
            # быть отсортирован, PyTorch переставит и вернёт порядок сам
            x = pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, (h_n, _) = self.lstm(x)
        # h_n[0] - состояние прямого прохода после последнего НАСТОЯЩЕГО слова,
        # h_n[1] - обратного после первого; вместе это return_sequences=False в Keras
        h = torch.cat([h_n[0], h_n[1]], dim=1)
        return self.head(self.dropout(h))


class BagOfWordsMLP(nn.Module):
    def __init__(self, num_words=NUM_WORDS, num_classes=NUM_CLASSES, hidden=256, dropout=0.5):
        super().__init__()
        self.fc1 = nn.Linear(num_words, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.out = nn.Linear(hidden, num_classes)
        self.dropout = nn.Dropout(dropout)
        # инициализация как у Dense в Keras (glorot_uniform, нулевые смещения):
        # при сильном L1 стартовая величина весов заметно влияет на итог
        for layer in (self.fc1, self.fc2, self.out):
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, x):
        x = self.dropout(F.relu(self.fc1(x)))
        x = self.dropout(F.relu(self.fc2(x)))
        return self.out(x)  # логиты: softmax внутри cross_entropy

    def penalty(self):
        return self.l1 * (self.fc1.weight.abs().sum() + self.fc2.weight.abs().sum())


@register_model("bow")
def build_bow(*, data_meta, l1=0.0):
    if data_meta["encoding"] != "bow":
        raise ValueError("MLP требует multi-hot")
    model = BagOfWordsMLP(data_meta["in_features"], data_meta["out_features"])
    model.l1 = l1
    return model


@register_model("bilstm")
def build_lstm(*, data_meta, **kwargs):
    if data_meta["encoding"] != "tokens":
        raise ValueError("BiLSTM требует последовательности токенов")
    return TextLSTM(data_meta["in_features"], data_meta["out_features"], **kwargs)
