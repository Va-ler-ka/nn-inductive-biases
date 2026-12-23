import json
from pathlib import Path

import pytest
import torch
from torch import nn

from nnlab.core import results
from nnlab.core.config import load_config
from nnlab.core.device import precision_policy
from nnlab.core.registry import DataBundle
from nnlab.core.seeding import seed_everything
from nnlab.data.pix2pix import train_pair
from nnlab.train import callbacks
from nnlab.train import pix2pix
from scripts.pix2pix_test import paired
from scripts.segmentation_results import read_series, render


def test_reports():
    assert render(True, *read_series(True)) == Path(
        "results/colab_segmentation/README.md"
    ).read_text(encoding="utf8")
    r = json.loads(Path("results/pix2pix/facades_test.json").read_text())
    assert r["steps"] == [18000, 30000] and r["n"] == 106
    for key, summary in r["metrics"].items():
        a, b = [row[key] for row in r["per_image"]]
        assert len(a) == len(b) == 106
        assert paired(a, b) == summary
    with pytest.raises(ValueError):
        paired([1], [1, 2])


def test_pair_replay():
    x = torch.randint(256, (3, 256, 256), dtype=torch.uint8)
    pairs = [(x, x.flip(-1)), (x, x)]
    a = train_pair(pairs, 5, 0)
    train_pair(pairs, 12, 0)
    b = train_pair(pairs, 5, 0)
    assert all(t.shape == (1, 3, 256, 256) and torch.equal(t, u) for t, u in zip(a, b))


class TinyD(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(6, 1, 1)

    def forward(self, x, y):
        return self.conv(torch.cat((x, y), 1))


def test_two_optimizer_resume(monkeypatch, tmp_path):
    cfg = load_config("E4.11")
    cfg["train"].update(steps=4, validate_every=2, checkpoint_every=2, log_every=1)
    cfg["device"] = "cpu"
    x = torch.randint(256, (3, 8, 8), dtype=torch.uint8)
    bundle = DataBundle([(x, x)], [(x, x)])

    def batch(data, step, seed):
        return [t[None].float() / 127.5 - 1 for t in data[0]]

    monkeypatch.setattr(pix2pix, "train_pair", batch)
    monkeypatch.setattr(results, "RUNS_DIR", tmp_path / "runs")

    def fit(folder):
        monkeypatch.setattr(callbacks, "CKPT_DIR", tmp_path / folder)
        seed_everything(0)
        models = nn.ModuleDict(
            {"G": nn.Sequential(nn.Conv2d(3, 3, 1), nn.Dropout(), nn.Tanh()), "D": TinyD()}
        )
        result = pix2pix.run_steps(
            cfg, bundle, models, precision_policy(torch.device("cpu")), False
        )
        return result, models.state_dict()

    expected, weights = fit("straight")
    save = callbacks.Checkpointer.save

    def interrupt(self, **kwargs):
        save(self, **kwargs)
        raise InterruptedError

    with monkeypatch.context() as patch:
        patch.setattr(callbacks.Checkpointer, "save", interrupt)
        with pytest.raises(InterruptedError):
            fit("split")
    actual, resumed = fit("split")
    assert actual["train"]["resumed_from_step"] == 2
    assert actual["history"] == expected["history"]
    assert all(torch.equal(value, resumed[key]) for key, value in weights.items())


def test_reject_swapped_checkpoint(tmp_path, monkeypatch):
    from scripts import pix2pix_test

    path = tmp_path / "G_030000.pt"
    path.write_bytes(b"facades")
    known = pix2pix_test.verify_snapshot(path, "another")
    monkeypatch.setattr(pix2pix_test, "SNAPSHOTS", {"facades-30000": known})
    with pytest.raises(ValueError):
        pix2pix_test.verify_snapshot(path, "pets-30000")


def test_denoising_schedule():
    from nnlab.core.config import run_id
    from scripts.denoising_series import plan

    tasks = list(plan(True))
    assert len({run_id(c) for c in tasks}) == 12
    assert {c["model"]["skips"] for c in tasks[6:]} == {False, True}
    assert all(c["data"] == tasks[6]["data"] for c in tasks[6:])


def test_denoise_pair(tmp_path):
    import numpy as np
    from PIL import Image
    from types import SimpleNamespace
    from nnlab.data.denoising import PetNoise

    path = tmp_path / "image.png"
    Image.new("RGB", (150, 120), (127, 127, 127)).save(path)
    pairs = PetNoise(SimpleNamespace(_images=[path]), [np.int64(0)], 0, 0.25)
    x, y = pairs[0]
    assert x.shape == (3, 128, 128) and y.shape == (1, 128, 128)
    assert torch.equal(x, pairs[0][0])
    assert not torch.equal(x, PetNoise(pairs.base, [0], 1, 0.25)[0][0])


def test_streamed_rmse():
    from nnlab.train.engine import _run_epoch

    x = torch.tensor([0.1, 0.7, 0.9]).reshape(3, 1, 1, 1)
    y = torch.zeros_like(x)
    loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(x, y), batch_size=2)
    mse, metrics, _ = _run_epoch(
        nn.Identity(), loader, nn.MSELoss(), None, precision_policy(torch.device("cpu")), None
    )
    assert mse == pytest.approx(x.square().mean().item())
    assert metrics["rmse"] == pytest.approx(mse**0.5)


def test_fire_series():
    groups, env = read_series(False)
    assert render(False, groups, env) == Path("results/fire_cpu/README.md").read_text(
        encoding="utf8"
    )
    demo = json.loads(Path("results/fire_cpu/external.json").read_text(encoding="utf8"))
    assert demo["annotation"]["pairs"] == 150
    assert {(row["id"], row["seed"]) for row in demo["runs"]} == {
        (key, r["seed"]) for key, g in groups.items() for r in g
    }
    for row in demo["runs"]:
        assert set(row["fraction"]) == {"Пожар", "Лес", "Закат"}
        assert all(0 <= v <= 1 for v in row["fraction"].values())
