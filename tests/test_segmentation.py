import pytest
import torch

from nnlab.core.segmentation import SegLoss, boundary_band, update, scores
from nnlab.core.config import run_id
from nnlab.models.segmentation import build_unet
from scripts.segmentation_series import plan
from scripts.fd001_results import ROOT, records, render


def test_published_fd001():
    groups, env = records()
    assert sum(map(len, groups.values())) == 30
    assert render(groups, env) == (ROOT / "README.md").read_text(encoding="utf8")


def test_segmentation_plan():
    tasks = list(plan(True))
    assert len({run_id(c) for c in tasks}) == len(tasks) == 24
    assert len(list(plan(True, False))) == 18
    assert all(not c["evaluate_test"] for c in tasks)


def test_mask_scores():
    y = torch.tensor([[[0, 0, 1, 255]], [[1, 1, 1, 1]]])
    pred = torch.tensor([[[0, 1, 1, 0]], [[1, 1, 1, 1]]])
    logits = torch.nn.functional.one_hot(pred, 2).movedim(-1, 1).float()
    full = update(None, logits, y, True)
    part = update(None, logits[:1], y[:1], True)
    assert torch.equal(full, update(part, logits[1:], y[1:], True))
    assert torch.equal(full[0], full[1] + full[2])
    assert scores(full)["iou_c1"] == pytest.approx(5 / 6)
    assert scores(full)["inner_miou"] == 1
    assert not boundary_band(torch.tensor([[[1, 255, 1]]])).any()


@pytest.mark.parametrize("dice", [False, True])
def test_ignore_label(dice):
    x = torch.randn(1, 2, 1, 3, requires_grad=True)
    y = torch.tensor([[[0, 1, 255]]])
    loss = SegLoss(dice)
    assert torch.allclose(loss(x, y), loss(x[:, :, :, :2], y[:, :, :2]))
    loss(x, y).backward()
    assert not x.grad[:, :, :, 2].any()
    assert loss(x, torch.full_like(y, 255)).item() == 0


def test_unfreeze():
    model = build_unet(data_meta={"out_features": 3}, pretrained=False)
    bn = next(m for m in model.encoder.modules() if isinstance(m, torch.nn.BatchNorm2d))
    model.train()
    assert not bn.training and not any(p.requires_grad for p in model.encoder.parameters())
    opt = torch.optim.Adam(model.optimizer_groups(1e-4), lr=1e-3)
    model.unfreeze(0)
    model.train()
    assert bn.training and all(p.requires_grad for p in model.encoder.parameters())
    assert [g["lr"] for g in opt.param_groups] == [1e-4, 1e-3]
    assert sum(len(g["params"]) for g in opt.param_groups) == len(list(model.parameters()))
