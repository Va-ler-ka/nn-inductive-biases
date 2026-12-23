"""Reuters-21578 из reuters.zip (NLTK), разбиение ModApte и словарь ЛР3."""

import html
import re
from collections import Counter
from zipfile import ZipFile

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset

from ..core.registry import DataBundle, register_dataset
from .pets import split_indices

TOKEN = re.compile(r"[a-z]+(?:'[a-z]+)?|\d+(?:[.,]\d+)*")


def tokenize(text):
    words = TOKEN.findall(html.unescape(text).lower())
    return ["<num>" if w[0].isdigit() else w for w in words]


class News(Dataset):
    def __init__(self, examples, encoding, vocab_size):
        self.examples = examples
        self.encoding = encoding
        self.size = vocab_size

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, index):
        tokens, label = self.examples[index]
        if self.encoding == "bow":
            x = torch.zeros(self.size)
            x[tokens] = 1
            return x, label
        return tokens, label

    def collate(self, batch):
        x, y = zip(*batch)
        features = torch.stack(x) if self.encoding == "bow" else pad_sequence(x, batch_first=True)
        return features, torch.tensor(y, dtype=torch.long)


@register_dataset("reuters")
def reuters(encoding, vocab_size=10000, split_seed=0, path="data/reuters.zip"):
    if encoding not in ("bow", "tokens") or vocab_size < 3:
        raise ValueError("Проверьте кодирование и размер словаря")
    with ZipFile(path) as z:
        rows = [line.split() for line in z.read("reuters/cats.txt").decode().splitlines()]
        single = {row[0]: row[1] for row in rows if len(set(row[1:])) == 1}
        train = sorted(f for f in single if f.startswith("training/"))
        topics = [t for t, _ in Counter(single[f] for f in train).most_common(5)]
        files = [f for f in train if single[f] in topics]
        test = sorted(f for f in single if f.startswith("test/") and single[f] in topics)
        labels = np.array([topics.index(single[f]) for f in files])
        tr, va = split_indices(labels, split_seed)
        tokens = {f: tokenize(z.read("reuters/" + f).decode("latin1")) for f in files + test}
    counts = Counter(w for i in tr for w in tokens[files[i]])
    vocab = {w: i for i, (w, _) in enumerate(counts.most_common(vocab_size - 2), start=2)}

    def encode(ids):
        examples = [
            (torch.tensor([vocab.get(w, 1) for w in tokens[f]] or [1]), topics.index(single[f]))
            for f in ids
        ]
        return News(examples, encoding, vocab_size)

    return DataBundle(
        train=encode(files[i] for i in tr),
        val=encode(files[i] for i in va),
        test=encode(test),
        meta={
            "topics": topics,
            "in_features": vocab_size,
            "out_features": len(topics),
            "encoding": encoding,
        },
    )
