import numpy as np
import pytest
import torch

from nnlab.core.config import config_hash, load_config
from nnlab.core.registry import build_model, count_params, DataBundle
from nnlab.data.pets import split_indices
from nnlab.models.pets import PetMobile
from scripts import pet_results as pets
from scripts.pix2pix_summary import ROOT, render


def test_stratified():
    labels = np.repeat(np.arange(37), 10)
    train, val = split_indices(labels)
    assert (train, val) == split_indices(labels)
    assert set(train).isdisjoint(val)
    assert sorted(train + val) == list(range(len(labels)))
    assert np.all(np.bincount(labels[val]) == 2)


def test_budget():
    meta = dict(in_features=3 * 160**2, out_features=37)
    a, b = [
        count_params(build_model(load_config(exp), meta))["params_trainable"]
        for exp in ("E2.1", "E2.2")
    ]
    assert abs(a / b - 1) <= 0.2


def test_frozen_batchnorm():
    model = PetMobile(37, False)
    model.train()
    assert model.head.training
    assert not any(m.training for m in model.features)
    model.unfreeze(14)
    model.train()
    assert not model.features[13].training and model.features[14].training
    assert all(p.requires_grad for p in model.features[14].parameters())
    assert not any(p.requires_grad for p in model.features[13].parameters())


def test_compare():
    rows = [
        {
            "exp_id": exp,
            "seed": seed,
            "config_hash": config_hash(load_config(exp)),
            "metrics": {"val_accuracy": i / 10, "test_accuracy": 1 - i / 10},
            "train": {"wall_time_s": 1},
            "model": {"params_trainable": 1},
            "env": {"device_name": "T4", "precision": "fp16"},
        }
        for i, exp in enumerate(pets.EXPS)
        for seed in range(3)
    ]
    report, chosen = pets.compare(rows)
    assert chosen["exp_id"] == "E2.4" and chosen["seed"] == 0
    with pytest.raises(ValueError):
        pets.compare(rows[:-1])
    rows[0]["env"]["precision"] = "fp32"
    with pytest.raises(ValueError):
        pets.compare(rows)


def test_export(tmp_path, monkeypatch):
    cfg = load_config("E2.1")
    ds = torch.utils.data.TensorDataset(torch.rand(5, 3, 4, 4), torch.arange(5))
    ds.ids = [f"im{i}" for i in range(5)]
    meta = dict(in_features=48, out_features=37, classes=["a"], train_eval=ds)
    model = build_model(cfg, meta)
    monkeypatch.setattr(pets, "CKPT_DIR", tmp_path)
    monkeypatch.setattr(pets, "build_dataset", lambda _: DataBundle(ds, val=ds, meta=meta))
    root = tmp_path / pets.run_id(cfg)
    root.mkdir()
    torch.save(model.state_dict(), root / "best.pt")
    output = tmp_path / "vectors.npz"
    pets.export({"config": cfg, "train": {"weights": "best.pt"}}, output, "cpu")
    with np.load(output) as data:
        assert data["train_features"].shape == (5, 16)
        assert data["val_ids"].tolist() == ds.ids
        logits = model[-1](torch.from_numpy(data["val_features"]))
        torch.testing.assert_close(logits, model(ds.tensors[0]))


def test_pix2pix():
    assert render() == (ROOT / "README.md").read_text(encoding="utf8")


def test_resume_preserves_best_and_order(tmp_path, monkeypatch):
    from nnlab.core import results
    from nnlab.train import callbacks
    from nnlab.train.engine import run_experiment

    monkeypatch.setattr(results, "RUNS_DIR", tmp_path / "runs")
    monkeypatch.setattr(callbacks, "CKPT_DIR", tmp_path / "checkpoints")
    cfg = load_config(
        "E1.3", ["train.epochs=4", "train.batch_size=128", "train.checkpoint_every=2", "device=cpu"]
    )
    cfg["train"]["early_stopping"] = {"patience": 5}
    reference = run_experiment(cfg)
    original = callbacks.Checkpointer.save

    def interrupt(self, **kwargs):
        original(self, **kwargs)
        raise InterruptedError

    with monkeypatch.context() as local:
        local.setattr(callbacks.Checkpointer, "save", interrupt)
        with pytest.raises(InterruptedError):
            run_experiment(cfg)
    resumed = run_experiment(cfg)
    assert resumed["train"]["resumed_from_step"] == 2
    assert resumed["train"]["best_epoch"] == reference["train"]["best_epoch"]
    assert resumed["history"] == reference["history"]
    assert resumed["metrics"] == reference["metrics"]
