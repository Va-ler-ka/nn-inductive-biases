"""ЛР6. MPNN и трансформер для классификации графов."""

import math
import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.utils import to_dense_batch
from .graph import init_linear, aggregate


class EdgeNetwork(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
        self.edge = nn.Linear(7, dim * dim)
        self.apply(init_linear)

    def forward(self, h, edge_index, edge_attr):
        receiver, neighbor = edge_index
        matrix = self.edge(edge_attr).reshape(-1, self.dim, self.dim)
        messages = torch.bmm(matrix, h[neighbor].unsqueeze(-1)).squeeze(-1)
        return aggregate(messages, receiver, len(h), "sum")


class MessagePassing(nn.Module):
    def __init__(self, dim=29, steps=4, dropout=0.0):
        super().__init__()
        assert dim >= 29
        self.dim, self.steps, self.dropout = dim, steps, dropout
        self.message = EdgeNetwork(dim)
        self.update = nn.GRUCell(dim, dim)

    def forward(self, x, edges, edge_attr):
        h = F.pad(x, (0, self.dim - x.shape[-1]))
        for _ in range(self.steps):
            h = self.update(self.message(h, edges, edge_attr), h)
            h = F.dropout(h, self.dropout, self.training)
        return h


class KerasStyleMHA(nn.Module):
    def __init__(self, dim, heads=8, dropout=0.0):
        super().__init__()
        self.dim, self.heads = dim, heads
        self.dropout = dropout
        self.q = nn.Linear(dim, heads * dim)
        self.k = nn.Linear(dim, heads * dim)
        self.v = nn.Linear(dim, heads * dim)
        self.out = nn.Linear(heads * dim, dim)
        self.apply(init_linear)

    def forward(self, x, mask):
        b, n, d = x.shape
        q, k, v = [
            layer(x).reshape(b, n, self.heads, d).transpose(1, 2)
            for layer in (self.q, self.k, self.v)
        ]
        scores = (q @ k.transpose(-1, -2)) / math.sqrt(d)
        scores = scores.masked_fill(~mask[:, None, None, :], -torch.inf)
        weights = F.dropout(torch.softmax(scores, dim=-1), self.dropout, self.training)
        return self.out((weights @ v).transpose(1, 2).reshape(b, n, self.heads * d))


class TransformerReadout(nn.Module):
    def __init__(self, dim=29, heads=8, dense=128, dropout=0.0, pooling="unmasked"):
        super().__init__()
        self.pooling = pooling
        self.dropout = dropout
        self.attention = KerasStyleMHA(dim, heads, dropout)
        self.ffn = nn.Sequential(nn.Linear(dim, dense), nn.ReLU(), nn.Linear(dense, dim))
        self.ffn.apply(init_linear)
        self.norm1 = nn.LayerNorm(dim, eps=1e-3)
        self.norm2 = nn.LayerNorm(dim, eps=1e-3)

    def forward(self, h, batch):
        x, mask = to_dense_batch(h, batch)
        h = self.norm1(x + F.dropout(self.attention(x, mask), self.dropout, self.training))
        h = self.norm2(h + F.dropout(self.ffn(h), self.dropout, self.training))
        if self.pooling == "unmasked":
            return h.mean(1)
        if self.pooling == "masked":
            return (h * mask[:, :, None]).sum(1) / mask.sum(1, keepdim=True).clamp_min(1)
        raise ValueError(self.pooling)


class MPNN(nn.Module):
    def __init__(
        self,
        dim=29,
        steps=4,
        heads=8,
        dense=128,
        dropout=0.0,
        message_dropout=0.0,
        pooling="unmasked",
    ):
        super().__init__()
        self.message = MessagePassing(dim, steps, message_dropout)
        self.readout = TransformerReadout(dim, heads, dense, dropout, pooling)
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(dim, dense),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(dense, 1),
        )
        self.head.apply(init_linear)

    def forward(self, batch):
        h = self.message(batch.x, batch.edge_index, batch.edge_attr)
        return self.head(self.readout(h, batch.batch)).squeeze(-1)
