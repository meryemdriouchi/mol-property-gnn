"""SMILES -> molecular graph featurization (RDKit + PyTorch Geometric).

Atoms become nodes with one-hot categorical features; bonds become directed
edges (each bond stored in both directions) with one-hot bond features.

Everything here is deterministic: the same SMILES always gives the same
graph, and heavy molecules are cached on disk so experiments restart fast.
"""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import Mol
from torch_geometric.data import Data

# RDKit logs a warning for every molecule it fails to parse; we count and
# report those ourselves, so silence the per-molecule noise.
RDLogger.DisableLog("rdApp.*")

# ---------------------------------------------------------------------------
# Categorical feature sets. Unknown values fall into the last "misc"/"other"
# slot so the one-hot encoding never fails on unusual chemistry.
# ---------------------------------------------------------------------------
ATOM_FEATURE_SETS: dict[str, list[Any]] = {
    "atomic_num": ["B", "C", "N", "O", "F", "Si", "P", "S", "Cl", "Br", "I", "other"],
    "degree": list(range(0, 11)) + ["misc"],  # total degree incl. implicit Hs
    "formal_charge": [-2, -1, 0, 1, 2, "misc"],
    "num_H": list(range(0, 9)) + ["misc"],  # implicit + explicit Hs
    "hybridization": ["SP", "SP2", "SP3", "SP3D", "SP3D2", "misc"],
    "is_aromatic": [False, True],
    "is_in_ring": [False, True],
}
BOND_FEATURE_SETS: dict[str, list[Any]] = {
    "bond_type": ["SINGLE", "DOUBLE", "TRIPLE", "AROMATIC", "misc"],
    "is_conjugated": [False, True],
    "is_in_ring": [False, True],
}

ATOM_FEATURE_DIMS: list[int] = [len(v) for v in ATOM_FEATURE_SETS.values()]
BOND_FEATURE_DIMS: list[int] = [len(v) for v in BOND_FEATURE_SETS.values()]
ATOM_DIM: int = sum(ATOM_FEATURE_DIMS)   # total node feature size
BOND_DIM: int = sum(BOND_FEATURE_DIMS)   # total edge feature size
# Number of classes for the pretraining task (predict masked atomic number).
NUM_ATOMIC_CLASSES: int = len(ATOM_FEATURE_SETS["atomic_num"])


def one_hot(value: Any, allowable: Sequence[Any]) -> list[int]:
    """Return a one-hot list for ``value`` within ``allowable``.

    Falls back to the last entry ("misc"/"other") when the value is missing.
    """
    vec = [0] * len(allowable)
    try:
        idx = allowable.index(value)
    except ValueError:
        idx = len(allowable) - 1
    vec[idx] = 1
    return vec


def atom_to_feature_vector(atom: Chem.Atom) -> list[int]:
    """One-hot features for one atom: element, degree, charge, H count,
    hybridization, aromaticity, ring membership (concatenated)."""
    feats = one_hot(atom.GetSymbol(), ATOM_FEATURE_SETS["atomic_num"])
    feats += one_hot(atom.GetTotalDegree(), ATOM_FEATURE_SETS["degree"])
    feats += one_hot(atom.GetFormalCharge(), ATOM_FEATURE_SETS["formal_charge"])
    feats += one_hot(atom.GetTotalNumHs(), ATOM_FEATURE_SETS["num_H"])
    feats += one_hot(str(atom.GetHybridization()), ATOM_FEATURE_SETS["hybridization"])
    feats += one_hot(atom.GetIsAromatic(), ATOM_FEATURE_SETS["is_aromatic"])
    feats += one_hot(atom.IsInRing(), ATOM_FEATURE_SETS["is_in_ring"])
    return feats


def bond_to_feature_vector(bond: Chem.Bond) -> list[int]:
    """One-hot features for one bond: type, conjugation, ring membership."""
    feats = one_hot(str(bond.GetBondType()), BOND_FEATURE_SETS["bond_type"])
    feats += one_hot(bond.GetIsConjugated(), BOND_FEATURE_SETS["is_conjugated"])
    feats += one_hot(bond.IsInRing(), BOND_FEATURE_SETS["is_in_ring"])
    return feats


def smiles_to_mol(smiles: str) -> Mol | None:
    """Parse a SMILES string into an RDKit molecule, or return None if invalid."""
    if not isinstance(smiles, str) or not smiles.strip():
        return None
    mol = Chem.MolFromSmiles(smiles)
    return mol  # MolFromSmiles already sanitizes; None means unparseable


def mol_to_graph(smiles: str, y: float | Sequence[float] | None = None) -> Data | None:
    """Convert a SMILES string into a PyG ``Data`` graph.

    Args:
        smiles: SMILES string.
        y: Optional label (float for single-task, sequence for multi-task).
           NaN is allowed and handled later by the masked loss / metrics.

    Returns:
        ``Data`` with ``x`` [N, ATOM_DIM], ``edge_index`` [2, E], ``edge_attr``
        [E, BOND_DIM] and ``smiles``, or None if parsing failed.
        Molecules without any bond (e.g. "[Na+]") get empty edge tensors.
    """
    mol = smiles_to_mol(smiles)
    if mol is None or mol.GetNumAtoms() == 0:
        return None

    x = torch.tensor([atom_to_feature_vector(a) for a in mol.GetAtoms()], dtype=torch.float)

    edge_index, edge_attr = [], []
    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        f = bond_to_feature_vector(bond)
        edge_index += [[i, j], [j, i]]          # both directions
        edge_attr += [f, f]
    if edge_index:
        ei = torch.tensor(edge_index, dtype=torch.long).t().contiguous()
        ea = torch.tensor(edge_attr, dtype=torch.float)
    else:  # single-atom molecule or no bonds
        ei = torch.zeros((2, 0), dtype=torch.long)
        ea = torch.zeros((0, BOND_DIM), dtype=torch.float)

    if y is None:
        y_tensor = torch.zeros((1,), dtype=torch.float)
    elif np.isscalar(y):
        y_tensor = torch.tensor([y], dtype=torch.float)
    else:
        y_tensor = torch.tensor(list(y), dtype=torch.float)

    return Data(x=x, edge_index=ei, edge_attr=ea, y=y_tensor, smiles=smiles)


def clean_dataframe(
    df: pd.DataFrame,
    smiles_col: str,
    label_cols: Sequence[str],
    logger=None,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Drop invalid SMILES, canonicalize and deduplicate BEFORE any splitting.

    Deduplicating before the split is essential: the same molecule appearing
    in train and test would leak test information into training.

    Returns:
        Cleaned dataframe (canonical ``smiles_col``, rows reset) and a stats
        dict with how many rows were dropped at each step.
    """
    n0 = len(df)
    df = df[[smiles_col, *label_cols]].copy()

    valid = df[smiles_col].map(lambda s: smiles_to_mol(s) is not None)
    n_invalid = int((~valid).sum())
    df = df[valid]

    df[smiles_col] = df[smiles_col].map(
        lambda s: Chem.MolToSmiles(smiles_to_mol(s), isomericSmiles=True)
    )
    df = df.drop_duplicates(subset=smiles_col, keep="first")
    n_dupes = n0 - n_invalid - len(df)
    df = df.reset_index(drop=True)

    stats = {"n_start": n0, "n_invalid": n_invalid, "n_duplicates": n_dupes, "n_final": len(df)}
    if logger:
        logger.info(
            "Cleaned data: %d rows -> %d (dropped %d invalid, %d duplicates)",
            n0, len(df), n_invalid, n_dupes,
        )
    return df, stats


def featurize_with_cache(
    smiles_list: Sequence[str],
    cache_path: str | Path | None = None,
) -> dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Featurize many SMILES into graph parts, caching to disk.

    The cache stores the raw tensors (x, edge_index, edge_attr) keyed by
    canonical SMILES, so labels are never baked in and can change freely.

    Returns:
        Dict ``{canonical_smiles: (x, edge_index, edge_attr)}``.
    """
    cache_path = Path(cache_path) if cache_path else None
    cache: dict[str, tuple] = {}
    if cache_path and cache_path.exists():
        with open(cache_path, "rb") as fh:
            cache = pickle.load(fh)

    todo = [s for s in smiles_list if s not in cache]
    for s in todo:
        g = mol_to_graph(s)
        if g is not None:
            cache[s] = (g.x, g.edge_index, g.edge_attr)
    if cache_path and todo:
        ensure = cache_path.parent
        ensure.mkdir(parents=True, exist_ok=True)
        with open(cache_path, "wb") as fh:
            pickle.dump(cache, fh)
    return cache


def attach_labels(
    cache: dict[str, tuple], df: pd.DataFrame, smiles_col: str, label_cols: Sequence[str]
) -> list[Data]:
    """Build the final list of PyG ``Data`` objects from cached graph parts and
    a cleaned dataframe (row order preserved; labels attached as ``y``)."""
    graphs: list[Data] = []
    labels = df[list(label_cols)].astype(float).to_numpy()
    for smi, y in zip(df[smiles_col], labels):
        x, ei, ea = cache[smi]
        data = Data(x=x.clone(), edge_index=ei.clone(), edge_attr=ea.clone())
        data.y = torch.tensor(y, dtype=torch.float)
        data.smiles = smi
        graphs.append(data)
    return graphs
