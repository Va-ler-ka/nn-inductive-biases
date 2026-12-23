"""ЛР6 · NN_lab6_last.ipynb. Модели для автономного запуска."""

import torch
from ..core.registry import register_model
from torch import nn
from torch.nn import functional as F


def init_linear(m):
    if isinstance(m, nn.Linear):
        nn.init.xavier_uniform_(m.weight)
        if m.bias is not None:
            nn.init.zeros_(m.bias)


def create_ffn(in_dim, width, dropout):
    layers = []
    for out_dim in (width, width):
        layers.extend(
            [
                nn.BatchNorm1d(in_dim, eps=1e-3, momentum=0.01),
                nn.Dropout(dropout),
                nn.Linear(in_dim, out_dim),
                nn.GELU(),
            ]
        )
        in_dim = out_dim
    m = nn.Sequential(*layers)
    m.apply(init_linear)
    return m


def aggregate(messages, receiver, n, kind):
    if kind in ("sum", "mean"):
        out = messages.new_zeros(n, messages.shape[-1]).index_add(0, receiver, messages)
        if kind == "mean":
            out = out / torch.bincount(receiver, minlength=n).clamp_min(1).to(out.dtype)[:, None]
        return out
    if kind == "max":
        out = messages.new_full((n, messages.shape[-1]), -torch.inf)
        out = out.scatter_reduce(
            0, receiver[:, None].expand_as(messages), messages, reduce="amax", include_self=True
        )
        return torch.where(torch.isfinite(out), out, torch.zeros_like(out))
    raise ValueError(kind)


class PairGRU(nn.Module):
    def __init__(self, width, dropout):
        super().__init__()
        self.cells = nn.ModuleList([nn.GRUCell(width, width) for _ in range(2)])
        self.dropout = dropout

    def forward(self, x):
        # x: [N, 2, width]. Каждый рекуррентный слой возвращает всю последовательность.
        for cell in self.cells:
            h = x.new_zeros(x.shape[0], x.shape[-1])
            outputs = []
            im = F.dropout(torch.ones_like(h), self.dropout, self.training)
            hm = F.dropout(torch.ones_like(h), self.dropout, self.training)
            for t in range(x.shape[1]):
                # Dropout меняет рекуррентную проекцию, но не прямой перенос h через update gate.
                ir, iz, inn = F.linear(x[:, t] * im, cell.weight_ih, cell.bias_ih).chunk(3, dim=-1)
                hr, hz, hn = F.linear(h * hm, cell.weight_hh, cell.bias_hh).chunk(3, dim=-1)
                r = torch.sigmoid(ir + hr)
                z = torch.sigmoid(iz + hz)
                candidate = torch.tanh(inn + r * hn)
                h = (1 - z) * candidate + z * h
                outputs.append(h)
            x = torch.stack(outputs, dim=1)
        return x[:, -1]


class GraphConvLayer(nn.Module):
    def __init__(self, width, dropout=0.2, aggregation="sum", combination="concat", normalize=True):
        super().__init__()
        self.aggregation = aggregation
        self.combination = combination
        self.normalize = normalize
        self.prepare = create_ffn(width, width, dropout)
        self.update = (
            PairGRU(width, dropout)
            if combination == "gru"
            else create_ffn(width * (2 if combination == "concat" else 1), width, dropout)
        )

    def forward(self, x, edges, weights):
        receiver, neighbor = edges
        # Как в методичке: prepare видит представления соседей по рёбрам, включая повторения.
        msg = self.prepare(x[neighbor]) * weights[:, None]
        a = aggregate(msg, receiver, len(x), self.aggregation)
        if self.combination == "concat":
            h = torch.cat([x, a], dim=-1)
        elif self.combination == "add":
            h = x + a
        elif self.combination == "gru":
            h = torch.stack([x, a], dim=1)
        else:
            raise ValueError(self.combination)
        h = self.update(h)
        return F.normalize(h, p=2, dim=-1) if self.normalize else h


class CoraMLP(nn.Module):
    def __init__(self, x, num_classes, width=32, dropout=0.5):
        super().__init__()
        self.register_buffer("x", x, persistent=False)
        self.first = create_ffn(x.shape[1], width, dropout)
        self.blocks = nn.ModuleList([create_ffn(width, width, dropout) for _ in range(4)])
        self.out = nn.Linear(width, num_classes)
        self.out.apply(init_linear)

    def forward(self, ids):
        h = self.first(self.x[ids])
        for block in self.blocks:
            h = h + block(h)
        return self.out(h)


class GNNNodeClassifier(nn.Module):
    def __init__(
        self,
        x,
        edges,
        num_classes,
        width=32,
        dropout=0.2,
        aggregation="sum",
        combination="concat",
        depth=2,
        normalize=True,
        edge_norm="global",
    ):
        super().__init__()
        self.register_buffer("x", x, persistent=False)
        self.register_buffer("edges", edges, persistent=False)
        w = x.new_ones(edges.shape[1])
        if edge_norm == "global":
            w = w / max(1, len(w))
        elif edge_norm == "degree":
            w = w / torch.bincount(edges[0], minlength=len(x)).clamp_min(1)[edges[0]]
        elif edge_norm != "none":
            raise ValueError(edge_norm)
        self.register_buffer("weights", w, persistent=False)
        self.pre = create_ffn(x.shape[1], width, dropout)
        self.convs = nn.ModuleList(
            [
                GraphConvLayer(width, dropout, aggregation, combination, normalize)
                for _ in range(depth)
            ]
        )
        self.post = create_ffn(width, width, dropout)
        self.out = nn.Linear(width, num_classes)
        self.out.apply(init_linear)

    def embeddings(self):
        h = self.pre(self.x)
        for conv in self.convs:
            h = h + conv(h, self.edges, self.weights)
        return h

    def forward(self, ids):
        # Все вершины участвуют в вычислении представлений, метки — только у обучающего батча.
        h = self.post(self.embeddings())
        return self.out(h[ids])


@register_model("cora_mlp")
def cora_mlp(*, data_meta, **kwargs):
    return CoraMLP(data_meta["x"], data_meta["out_features"], **kwargs)


@register_model("cora_gnn")
def cora_gnn(*, data_meta, **kwargs):
    return GNNNodeClassifier(
        data_meta["x"], data_meta["edges"], data_meta["out_features"], **kwargs
    )


@register_model("mpnn")
def mpnn(*, data_meta, **kwargs):
    from .molecules import MPNN

    return MPNN(**kwargs)
