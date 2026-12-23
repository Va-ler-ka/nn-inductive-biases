import json
from pathlib import Path
import numpy as np
import pytest
import torch

from nnlab.core.config import run_id
from nnlab.data.citation import cora_split
from nnlab.train.engine import WeightedBCE
from scripts.graph_lab import plan
from scripts.lab6_results import ROOT, render
from scripts import m4_results


def test_archived_reports():
    data = json.loads((ROOT / "archive.json").read_text(encoding="utf8"))
    assert len(data["runs"]) == 58
    assert sum("test_acc" in r["metrics"] for r in data["runs"]) == 15
    assert render(data) == (ROOT / "README.md").read_text(encoding="utf8")
    rows, device = m4_results.read()
    assert len(rows) == 12
    assert m4_results.render(rows, device) == (m4_results.ROOT / "README.md").read_text(
        encoding="utf8"
    )
    m4_results.check_pet(json.loads(m4_results.PET.read_text(encoding="utf8")))


def test_graph_plan():
    tasks = [cfg for source in ["cora", "bbbp"] for _, cfg in plan(source)]
    assert len({run_id(c) for c in tasks}) == 21
    assert not any(c["evaluate_test"] or c["amp"] for c in tasks)
    assert sum(c["data"].get("exclude_overlap", False) for c in tasks) == 3


def test_cora_partition():
    labels = np.repeat(np.arange(7), 40)
    parts = cora_split(labels)
    assert sorted(torch.cat(list(parts.values())).tolist()) == list(range(len(labels)))
    for k, n in [("train", 17), ("val", 3), ("test", 20)]:
        assert np.all(np.bincount(labels[parts[k].numpy()]) == n)
        assert torch.equal(parts[k], cora_split(labels)[k])


def test_class_weight():
    y = torch.tensor([0.0, 1.0, 1.0])
    assert WeightedBCE()(torch.zeros(3), y).item() == pytest.approx(np.log(2))


def test_masked_batch():
    pytest.importorskip("torch_geometric")
    pytest.importorskip("rdkit")
    from nnlab.data.molecules import graph_from_molecule, molecule_from_smiles, Molecules
    from nnlab.models.molecules import MPNN
    from torch_geometric.data import Batch

    gs = [graph_from_molecule(molecule_from_smiles(s)[0], i) for i, s in enumerate(["CC", "CCO"])]
    batch, y = Molecules.collate(gs)
    assert y.tolist() == [0.0, 1.0]
    assert torch.equal(batch.batch[batch.edge_index[0]], batch.batch[batch.edge_index[1]])
    m = MPNN(pooling="masked").eval()
    with torch.no_grad():
        assert torch.allclose(m(batch)[:1], m(Batch.from_data_list(gs[:1])), atol=1e-5)


def test_overlap_control():
    if not Path("data/BBBP.csv").exists():
        pytest.skip("Нет локального BBBP")
    pytest.importorskip("torch_geometric")
    pytest.importorskip("rdkit")
    from nnlab.data.molecules import bbbp

    original = bbbp()
    adjusted = bbbp(exclude_overlap=True)
    assert (len(original.train), len(adjusted.train)) == (1640, 1617)
    assert original.val == adjusted.val and original.test == adjusted.test
    assert adjusted.meta["audit"]["split_hash"] == "137c15c4aca2ca44"
    assert original.meta["audit"]["overlap_val"] == 19
    assert original.meta["audit"]["overlap_test"] == 2


def test_cora_report():
    from scripts.lab6_results import local

    assert local() == Path("results/cora_cpu/README.md").read_text(encoding="utf8")
