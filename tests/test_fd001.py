import json

import numpy as np
import pytest
import torch

from nnlab.core.config import run_id
from nnlab.data.cmapss import Windows, LengthBatches, normalized_series
from nnlab.models.rul import RULLSTM, WindowMLP
from scripts.fd001_series import plan
from scripts import reuters_results


def test_reuters_import():
    root = reuters_results.DIRECTORY
    assert reuters_results.render() == (root / "README.md").read_text(encoding="utf8")
    name, cfg, _ = next(reuters_results.expected())
    record = json.loads((root / name).read_text(encoding="utf8"))
    record["metrics"]["val_macro_f1"] = 0
    with pytest.raises(ValueError):
        reuters_results.validate(record, cfg)


def test_plan():
    tasks = list(plan(True))
    assert len({run_id(c) for _, c in tasks}) == len(tasks) == 30
    assert all(not c["evaluate_test"] for _, c in tasks)


def test_context_preserves_end_and_target():
    series = {1: torch.arange(220).reshape(-1, 1)}
    short = Windows(series, 2, 0, "batch", context=50)
    long = Windows(series, 2, 0, "batch")
    assert short[0][1] == 150
    assert short[-1][1] == 0
    for (a, y), (b, z) in zip(short, long):
        assert y == z
        torch.testing.assert_close(a, b[-50:])
    generator = torch.Generator().manual_seed(7)
    indices = [i for batch in LengthBatches(long, 8, generator, True) for i in batch]
    assert sorted(indices) == list(range(len(long)))


def test_test_windows_and_padding():
    series = {1: torch.randn(31, 2), 2: torch.randn(170, 2)}
    data = Windows(series, 1, 1, "global", [17, 31])
    (x, lengths), y = data.collate([data[0], data[1]])
    assert lengths.tolist() == [31, 150] and y.tolist() == [17, 31]
    assert x.shape == (2, 150, 2)
    for model in [WindowMLP(2), RULLSTM(2, hidden=8, batch_norm=True)]:
        model.eval()
        with torch.no_grad():
            pred = model(x, lengths)
            separate = model(x[:1, :31], lengths[:1])
            torch.testing.assert_close(pred[:1], separate, atol=1e-5, rtol=1e-5)


def test_train_statistics():
    rows = np.array([[1, 1, 0.0, 1.0], [1, 2, 0.0, 3.0], [2, 1, 0.0, 100.0]])
    features = normalized_series(
        rows, [2], np.array([False, True]), np.array([2.0]), np.array([1.0])
    )
    assert features[2].item() == 98.0
