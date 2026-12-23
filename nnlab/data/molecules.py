"""Кодирование BBBP из ЛР6, 29 признаков атома и 7 признаков ребра."""

import csv
from collections import defaultdict
from functools import lru_cache
import hashlib
from pathlib import Path
import numpy as np
import torch
from torch_geometric.data import Data, Batch
from rdkit import Chem
from .citation import digest
from ..core.registry import DataBundle


class Featurizer:
    def __init__(self, sets):
        self.mapping = {}
        self.dim = 0
        for k, values in sets.items():
            values = sorted(values)
            self.mapping[k] = {v: self.dim + i for i, v in enumerate(values)}
            self.dim += len(values)

    def encode(self, obj):
        out = np.zeros(self.dim, np.float32)
        for k, m in self.mapping.items():
            v = getattr(self, k)(obj)
            if v in m:
                out[m[v]] = 1
        return out


class AtomFeaturizer(Featurizer):
    def __init__(self):
        super().__init__(
            dict(
                symbol={"B", "Br", "C", "Ca", "Cl", "F", "H", "I", "N", "Na", "O", "P", "S"},
                n_valence=set(range(7)),
                n_hydrogens=set(range(5)),
                hybridization={"s", "sp", "sp2", "sp3"},
            )
        )

    def symbol(self, a):
        return a.GetSymbol()

    def n_valence(self, a):
        return a.GetTotalValence()

    def n_hydrogens(self, a):
        return a.GetTotalNumHs()

    def hybridization(self, a):
        return a.GetHybridization().name.lower()


class BondFeaturizer(Featurizer):
    def __init__(self):
        super().__init__(
            dict(bond_type={"single", "double", "triple", "aromatic"}, conjugated={True, False})
        )
        self.dim += 1

    def encode(self, b):
        if b is not None:
            return super().encode(b)
        out = np.zeros(self.dim, np.float32)
        out[-1] = 1
        return out

    def bond_type(self, b):
        return b.GetBondType().name.lower()

    def conjugated(self, b):
        return b.GetIsConjugated()


ATOM, BOND = AtomFeaturizer(), BondFeaturizer()
assert (ATOM.dim, BOND.dim) == (29, 7)


def molecule_from_smiles(smiles):
    mol = Chem.MolFromSmiles(str(smiles), sanitize=False)
    if mol is None or mol.GetNumAtoms() == 0:
        raise ValueError("SMILES не разобран или молекула пуста")
    flag = Chem.SanitizeMol(mol, catchErrors=True)
    partial = flag != Chem.SanitizeFlags.SANITIZE_NONE
    if partial:
        Chem.SanitizeMol(mol, sanitizeOps=Chem.SanitizeFlags.SANITIZE_ALL ^ flag)
    Chem.AssignStereochemistry(mol, cleanIt=True, force=True)
    return mol, partial


def graph_from_molecule(mol, label=0, row_id=-1):
    atoms = np.stack([ATOM.encode(a) for a in mol.GetAtoms()])
    pairs = []
    bonds = []
    for a in mol.GetAtoms():
        i = a.GetIdx()
        pairs.append([i, i])
        bonds.append(BOND.encode(None))
        for neighbor in a.GetNeighbors():
            j = neighbor.GetIdx()
            pairs.append([i, j])
            bonds.append(BOND.encode(mol.GetBondBetweenAtoms(i, j)))
    assert len(pairs) == 2 * mol.GetNumBonds() + mol.GetNumAtoms()
    return Data(
        x=torch.from_numpy(atoms),
        edge_index=torch.tensor(pairs, dtype=torch.long).T.contiguous(),
        edge_attr=torch.from_numpy(np.stack(bonds)),
        y=torch.tensor([float(label)]),
        row_id=torch.tensor([row_id]),
    )


class Molecules(list):
    @staticmethod
    def collate(examples):
        batch = Batch.from_data_list(examples)
        return batch, batch.y.reshape(-1)


@lru_cache(maxsize=1)
def parse(path, checksum):
    parts = defaultdict(list)
    partial_count = 0
    with open(path, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    perm = np.random.RandomState(42).permutation(len(rows))
    indices = np.split(perm, [int(0.8 * len(rows)), int(0.99 * len(rows))])
    for split, ids in zip(("train", "val", "test"), indices):
        for i in ids.tolist():
            row = rows[i]
            mol, partial = molecule_from_smiles(row["smiles"])
            partial_count += int(partial)
            graph = graph_from_molecule(mol, int(row["p_np"]), i)
            parts[split].append((Chem.MolToSmiles(mol), graph))
    return parts, partial_count


SHA = "d07a38487aeac5cee5508413e468043ef3097451d2a112701c2d60be9ec6b662"


def bbbp(path="data/BBBP.csv", exclude_overlap=False):
    path = Path(path).resolve()
    checksum = hashlib.sha256(path.read_bytes()).hexdigest()
    if checksum != SHA:
        raise ValueError("Нужен BBBP.csv исходной версии ЛР6")
    parts, partial = parse(path, checksum)
    seen = {k: {s for s, g in v} for k, v in parts.items()}
    held = seen["val"] | seen["test"]
    if seen["val"] & seen["test"]:
        raise ValueError("Пересечение val и test")
    data = {
        k: Molecules(g for s, g in v if not (exclude_overlap and k == "train" and s in held))
        for k, v in parts.items()
    }
    sig = digest({k: [int(g.row_id.item()) for g in v] for k, v in data.items()})
    if not exclude_overlap and sig != "05ca1223332bf345":
        raise ValueError("Разбиение BBBP отличается от ЛР6")
    audit = dict(
        split_hash=sig,
        partial_sanitization=partial,
        removed=len(parts["train"]) - len(data["train"]),
        overlap_val=len(seen["train"] & seen["val"]) if not exclude_overlap else 0,
        overlap_test=len(seen["train"] & seen["test"]) if not exclude_overlap else 0,
    )
    return DataBundle(**data, meta={"audit": audit})
