"""Одна графовая свёртка и линейная голова. MLP использует единичную матрицу."""

import torch
from torch import nn
from ..core.registry import register_model


class NodeClassifier(nn.Module):
    def __init__(self, x, neighbors, classes, width, graph):
        super().__init__()
        # A и X фиксированы. Вычисляем AX один раз до обучаемого слоя AXW.
        if graph:
            mean = torch.zeros_like(x)
            for column in neighbors.T:
                mean.add_(x[column])
            x = 0.5 * (x + mean / neighbors.shape[1])
        self.register_buffer("inputs", x, persistent=False)
        self.head = nn.Sequential(
            nn.Linear(x.shape[1], width), nn.ReLU(), nn.Linear(width, classes)
        )

    def forward(self, ids):
        return self.head(self.inputs[ids])


@register_model("node_classifier")
def classifier(*, data_meta, width, graph):
    return NodeClassifier(
        data_meta["x"], data_meta["neighbors"], data_meta["out_features"], width, graph
    )
