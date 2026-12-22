"""Проверки на CPU без загрузки данных, весов или запуска ячеек Colab."""

import json
from pathlib import Path

import pytest
import torch

from nnlab.core import results
from nnlab.core.config import load_config
from nnlab.models.autoencoder import ConvAutoencoder
from nnlab.models.graph import GNNNodeClassifier, aggregate
from nnlab.models.pix2pix import Generator, Discriminator, generator_loss, discriminator_loss
from nnlab.models.segmentation import UNet
from nnlab.models.text import TextLSTM
from nnlab.train.engine import run_experiment


@pytest.fixture(scope="module", autouse=True)
def cpu():
    threads = torch.get_num_threads()
    torch.set_num_threads(min(4, threads))
    yield
    torch.set_num_threads(threads)


@pytest.mark.parametrize("number", range(1, 7))
def test_notebook(number):
    root = Path(__file__).resolve().parents[1]
    (path,) = (root / "colab").glob(f"NN_lab{number}*.ipynb")
    notebook = json.loads(path.read_text(encoding="utf8"))
    cells = [c for c in notebook["cells"] if c["cell_type"] == "code"]
    assert cells and notebook["nbformat"] == 4
    for cell in cells:
        assert not any(out["output_type"] == "error" for out in cell["outputs"])


@pytest.mark.parametrize("exp", ["E1.1", "E1.2", "E1.3", "E1.4"])
def test_lab1(exp, tmp_path, monkeypatch):
    monkeypatch.setattr(results, "SMOKE_DIR", tmp_path)
    cfg = load_config(exp, ["smoke=true", "device=cpu"])
    record = run_experiment(cfg)
    assert record["history"]["x"] == [1, 2]
    assert record["metrics"]["train_loss"] >= 0
    assert len(list(tmp_path.glob("*.json"))) == 1


@pytest.mark.parametrize("filters", [[32, 64], [32, 64, 128]])
def test_lab2(filters):
    x = torch.rand(2, 1, 28, 28)
    model = ConvAutoencoder(filters)
    y = model(x)
    assert y.shape == x.shape
    (x - y).square().mean().backward()
    assert all(p.grad is not None for p in model.parameters())


def test_lab3_padding():
    model = TextLSTM().eval()
    tokens = torch.tensor([[2, 3, 0], [4, 5, 6]])
    lengths = torch.tensor([2, 3])
    padded = torch.nn.functional.pad(tokens, (0, 7))
    torch.testing.assert_close(model(tokens, lengths), model(padded, lengths))


@pytest.mark.parametrize("skips", [True, False])
@torch.no_grad()
def test_lab4(skips):
    model = UNet(skips=skips, pretrained=False).eval()
    assert model(torch.rand(1, 3, 128, 128)).shape == (1, 3, 128, 128)


@torch.no_grad()
def test_lab5():
    x = torch.rand(1, 3, 256, 256) * 2 - 1
    target = torch.rand_like(x) * 2 - 1
    generated = Generator().eval()(x)
    assert generated.shape == target.shape
    disc = Discriminator().eval()
    fake = disc(x, generated)
    assert fake.shape == (1, 1, 30, 30)
    total, gan, l1 = generator_loss(fake, generated, target)
    torch.testing.assert_close(total, gan + 100 * l1)
    assert torch.isfinite(discriminator_loss(disc(x, target), fake))


def test_lab6():
    edges = torch.tensor([[0, 0, 1], [1, 2, 0]])
    features = torch.tensor([[1.0], [2.0], [4.0]])
    out = aggregate(features[edges[1]], edges[0], 3, "mean")
    torch.testing.assert_close(out, torch.tensor([[3.0], [1.0], [0.0]]))
    model = GNNNodeClassifier(features, edges, 2, aggregation="mean", edge_norm="none")
    logits = model(torch.arange(3))
    assert logits.shape == (3, 2)
    logits.sum().backward()
    assert torch.isfinite(model.out.weight.grad).all()


@pytest.mark.parametrize("exp", ["E4.1", "E4.2"])
def test_mnist_run(exp, tmp_path, monkeypatch):
    from nnlab.data import denoising
    from types import SimpleNamespace

    def fake_mnist(root, train, download):
        assert not download
        return SimpleNamespace(data=torch.zeros(8 if train else 4, 28, 28, dtype=torch.uint8))

    monkeypatch.setattr(denoising, "MNIST", fake_mnist)
    monkeypatch.setattr(results, "SMOKE_DIR", tmp_path)
    record = run_experiment(load_config(exp, ["smoke=true", "device=cpu"]))
    assert 0 <= record["metrics"]["test_rmse"] <= 1


def test_published_tables():
    from scripts.notebook_tables import ROOT, render

    assert render() == (ROOT / "results/colab.md").read_text(encoding="utf8")
    for exp in ("E1.1", "E1.2", "E1.3", "E1.4"):
        seeds = {run["seed"] for run in results.load_all() if run["exp_id"] == exp}
        assert {0, 1, 2} <= seeds


def test_repeat_preserves_first_run(tmp_path, monkeypatch):
    monkeypatch.setattr(results, "RUNS_DIR", tmp_path)
    first = results.RunRecord("E", "model", 0, "abcd", metrics={"loss": 1})
    original = results.save(first, "run")
    first.metrics["loss"] = 2
    repeat = results.save(first, "run")
    assert original != repeat
    assert json.loads(repeat.read_text())["metrics"]["loss"] == 2
    assert [r["metrics"]["loss"] for r in results.load_all()] == [1]
