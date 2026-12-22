"""ЛР3 · NN_lab3_last.ipynb. Модели для автономного запуска."""

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence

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

    def forward(self, tokens, lengths):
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
