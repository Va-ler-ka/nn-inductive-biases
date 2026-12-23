"""ЛР6. Стратифицированное разбиение Planetoid Cora, фиксированное для всех сидов."""

import hashlib
import json

import numpy as np
import torch
from torch.utils.data import TensorDataset
from ..core.registry import register_dataset, DataBundle


def digest(parts):
    return hashlib.sha256(
        json.dumps(parts, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()[:16]


def cora_split(y, seed=0):
    rng = np.random.default_rng(seed)
    parts = {k: [] for k in ["train", "val", "test"]}
    for cls in np.unique(y):
        ids = np.flatnonzero(y == cls)
        rng.shuffle(ids)
        pool, test = np.split(ids, [len(ids) // 2])
        nv = max(1, round(0.15 * len(pool)))
        parts["val"].extend(pool[:nv])
        parts["train"].extend(pool[nv:])
        parts["test"].extend(test)
    return {k: torch.tensor(sorted(v), dtype=torch.long) for k, v in parts.items()}


@register_dataset("cora")
def cora(root="data/cora"):
    from torch_geometric.datasets import Planetoid

    data = Planetoid(root, "Cora")[0]
    parts = cora_split(data.y.numpy())
    sig = digest({k: v.tolist() for k, v in parts.items()})
    if (
        sig != "713f4dafaf7be776"
        or data.x.shape != (2708, 1433)
        or data.edge_index.shape != (2, 10556)
    ):
        raise ValueError("Разбиение или граф Cora не совпадает с ЛР6")
    datasets = {k: TensorDataset(v, data.y[v]) for k, v in parts.items()}
    return DataBundle(
        **datasets,
        meta=dict(x=data.x, edges=data.edge_index, out_features=7, audit={"split_hash": sig}),
    )


@register_dataset("bbbp")
def molecules(**kwargs):
    from .molecules import bbbp

    return bbbp(**kwargs)
