import json
from zipfile import ZipFile

import numpy as np
import pytest
import torch

from nnlab.core.metrics import macro_f1
from nnlab.core.results import REPO_ROOT, load_all
from nnlab.data.graphs import labeled_indices, neighbors
from nnlab.data.reuters import reuters, tokenize
from nnlab.models.nodes import NodeClassifier
from nnlab.models.text import TextLSTM
from scripts.graph_series import TASKS, render, summarize
from scripts.pet_results import compare, test_table as render_test
from scripts.reuters_batches import batches, padding_check


def test_reuters_split_and_unknown(tmp_path):
    path = tmp_path / "reuters.zip"
    lines = []
    with ZipFile(path, "w") as z:
        for i in range(50):
            z.writestr(f"reuters/training/{i}", "train 12")
            lines.append(f"training/{i} c{i%5}")
        z.writestr("reuters/test/1", "unseen")
        lines.extend(["test/1 c1 c1", "test/2 c2 c3"])
        z.writestr("reuters/cats.txt", "\n".join(lines))
    data = reuters("tokens", path=path)
    assert data.sizes() == {"n_train": 40, "n_val": 10, "n_test": 1}
    assert data.test[0][0].tolist() == [1]
    assert tokenize("&lt;Oil 1,000.5") == ["oil", "<num>"]
    assert reuters("bow", path=path).test[0][0][1] == 1


def test_packing_and_batches():
    torch.manual_seed(0)
    examples = [(torch.arange(1, i + 1), i) for i in (3, 1, 2, 4)]
    packed, raw = padding_check(TextLSTM(), [x for x, _ in examples])
    assert packed < 1e-5 and raw > 1e-5
    for sort in (False, True):
        for x, y in batches(examples, 2, sort):
            assert torch.equal((x != 0).sum(1), y)


def test_macro_f1():
    logits = np.array([[0, 1], [0, 1], [1, 0]])
    assert macro_f1(logits, np.array([1, 0, 0])) == pytest.approx(2 / 3)


def test_nested_masks_and_neighbors():
    y = np.repeat(np.arange(3), 100)
    small = labeled_indices(y, 0.05, 1)
    assert set(small.tolist()) <= set(labeled_indices(y, 0.25, 1).tolist())
    assert np.bincount(y[small]).tolist() == [5, 5, 5]
    x = torch.tensor([[0.0], [1.0], [3.0]])
    edges = neighbors(x, 1, False)
    assert edges.flatten().tolist() == [1, 0, 1]
    with pytest.raises(ValueError):
        neighbors(x, 3, False)
    graph = NodeClassifier(x, edges, 3, 8, True)
    baseline = NodeClassifier(x, edges, 3, 8, False)
    torch.testing.assert_close(graph.inputs, torch.tensor([[0.5], [0.5], [2.0]]))
    torch.testing.assert_close(baseline.inputs, x)


def test_published_results():
    runs = load_all()
    directory = REPO_ROOT / "results"
    before, chosen = compare(runs)
    report = json.loads((directory / "pet_test.json").read_text())
    assert len(report["correct"]) == 12
    assert before + render_test(report, chosen) == (directory / "pets.md").read_text(
        encoding="utf8"
    )
    assert render({t: summarize(runs, t) for t in TASKS}) == (directory / "graphs.md").read_text(
        encoding="utf8"
    )
