"""Потоковые метрики ЛР4. Логиты предыдущих батчей не хранятся."""

import torch
from torch import nn
from torch.nn import functional as F


class SegLoss(nn.Module):
    def __init__(self, dice=False):
        super().__init__()
        self.dice = dice

    def forward(self, logits, y):
        valid = y != 255
        loss = F.cross_entropy(
            logits, y, ignore_index=255, reduction="sum"
        ) / valid.sum().clamp_min(1)
        if self.dice:
            p = logits.float().softmax(1)[:, 1] * valid
            t = (y == 1).float()
            loss = loss + 1 - (2 * (p * t).sum() + 1) / (p.sum() + t.sum() + 1)
        return loss


def boundary_band(y, width=2):
    # Максимум и минимум в окрестности различаются. Пропуски исключены.
    valid = y != 255
    hi = torch.where(valid, y, -1).float()
    lo = torch.where(valid, y, 255).float()

    def maximum(x):
        return F.max_pool2d(x.unsqueeze(1), 2 * width + 1, 1, width).squeeze(1)

    return valid & (maximum(hi) > -maximum(-lo))


def update(matrices, logits, y, regions):
    n = logits.shape[1]
    if matrices is None:
        matrices = torch.zeros((3 if regions else 1, n, n), dtype=torch.long, device=y.device)
    pred = logits.detach().argmax(1)
    valid = y != 255
    code = (n * y + pred).masked_fill(~valid, n * n)

    def counts(indices):
        return torch.bincount(indices.flatten(), minlength=n * n + 1)[: n * n].reshape(n, n)

    cm = counts(code)
    matrices[0] += cm
    if regions:
        band = counts(code.masked_fill(~boundary_band(y), n * n))
        matrices[1] += band
        matrices[2] += cm - band
    return matrices


def scores(matrices):
    out = {}
    for prefix, cm in zip(("", "boundary_", "inner_"), matrices.double()):
        tp = cm.diag()
        total = cm.sum(0) + cm.sum(1)
        union = total - tp
        if not cm.sum():
            continue
        iou = tp / union.clamp_min(1)
        out[prefix + "miou"] = iou[union > 0].mean().item()
        if not prefix:
            out["accuracy"] = (tp.sum() / cm.sum()).item()
            for i in range(len(cm)):
                out[f"iou_c{i}"] = iou[i].item()
                out[f"dice_c{i}"] = (2 * tp[i] / total[i].clamp_min(1)).item()
    if not out:
        raise ValueError("Нет размеченных пикселей")
    return out
