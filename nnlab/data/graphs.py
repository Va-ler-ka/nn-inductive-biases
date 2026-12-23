"""E5.5–6. Трансдуктивное разбиение, без test и без меток в рёбрах."""

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import TensorDataset

from ..core.registry import DataBundle, register_dataset
from .synthetic import lab1_plane


def pet_vectors(path, encoder):
    with np.load(path, allow_pickle=False) as d:
        if str(d["run_id"]) != encoder or len(d["classes"]) != 37:
            raise ValueError("Неверный источник E2.6")
        features, labels, ids = [], [], []
        for part, n in (("train", 2944), ("val", 736)):
            x, y = d[part + "_features"], d[part + "_labels"]
            names = d[part + "_ids"]
            if x.shape != (n, 1280) or not np.isfinite(x).all() or names.shape != (n,):
                raise ValueError("Ошибка размера или содержимого эмбеддингов")
            if y.shape != (n,) or not np.array_equal(np.unique(y), np.arange(37)):
                raise ValueError("Ошибка меток Pet-37")
            features.append(torch.from_numpy(x).float())
            labels.append(torch.from_numpy(y).long())
            ids.extend(names.tolist())
        if len(set(ids)) != len(ids):
            raise ValueError("Повторные идентификаторы изображений")
    return F.normalize(torch.cat(features)), labels[0], labels[1]


def neighbors(x, k, cosine):
    if not 0 < k < len(x):
        raise ValueError("k должно быть от 1 до N−1")
    score = x @ x.T if cosine else -torch.cdist(x, x)
    score.fill_diagonal_(-torch.inf)
    return score.topk(k, dim=1).indices


def labeled_indices(y, fraction, seed):
    if not 0 < fraction <= 1:
        raise ValueError("Доля разметки вне (0, 1]")
    rng = np.random.default_rng(seed)
    selected = []
    for label in np.unique(y):
        group = rng.permutation(np.flatnonzero(y == label))
        selected.extend(group[: max(1, round(len(group) * fraction))])
    return torch.tensor(sorted(selected), dtype=torch.long)


@register_dataset("knn_nodes")
def nodes(source, fraction, k, mask_seed, encoder=None, path="data/pet37.npz"):
    if source == "pets":
        x, train_y, val_y = pet_vectors(path, encoder)
    elif source == "plane":
        plane = lab1_plane(n_points=1000)
        train_x, train_y = plane.train.tensors
        val_x, val_y = plane.val.tensors
        x = torch.cat([train_x, val_x]) / 10
    else:
        raise ValueError(source)
    chosen = labeled_indices(train_y.numpy(), fraction, mask_seed)
    return DataBundle(
        train=TensorDataset(chosen, train_y[chosen]),
        val=TensorDataset(torch.arange(len(train_y), len(x)), val_y),
        meta={
            "x": x,
            "neighbors": neighbors(x, k, source == "pets"),
            "out_features": len(train_y.unique()),
        },
    )
