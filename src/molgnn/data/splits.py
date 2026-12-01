"""Train/validation/test splits for molecular data.

The primary split is the Bemis-Murcko scaffold split: whole scaffold families
stay in exactly one split, so the model is evaluated on genuinely novel
chemistry rather than on near-duplicates of its training molecules.
"""

from __future__ import annotations

import random
from typing import Sequence

import numpy as np

from .featurize import smiles_to_mol


def murcko_scaffold(smiles: str) -> str:
    """Bemis-Murcko scaffold SMILES of a molecule ("" for acyclic molecules)."""
    from rdkit.Chem.Scaffolds import MurckoScaffold

    mol = smiles_to_mol(smiles)
    if mol is None:
        return ""
    return MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)


def scaffold_split_idx(
    smiles: Sequence[str],
    train_frac: float = 0.8,
    val_frac: float = 0.1,
    seed: int | None = None,
    randomized: bool = False,
) -> dict[str, np.ndarray]:
    """Assign whole scaffold groups to train/val/test.

    Scaffolds are processed largest-first (deterministic order). With
    ``randomized=True`` the scaffold order is shuffled with ``seed`` instead,
    which lets you measure split-to-split variance.

    Returns:
        Dict with ``train``/``val``/``test`` numpy index arrays. Every molecule
        (and therefore every scaffold) appears in exactly one split.
    """
    scaffolds = [murcko_scaffold(s) for s in smiles]
    groups: dict[str, list[int]] = {}
    for i, scaf in enumerate(scaffolds):
        groups.setdefault(scaf, []).append(i)

    order = sorted(groups.items(), key=lambda kv: (-len(kv[1]), kv[0]))
    if randomized:
        rng = random.Random(seed)
        order = list(order)
        rng.shuffle(order)

    n = len(smiles)
    n_train, n_val = int(train_frac * n), int(val_frac * n)
    train, val, test = [], [], []
    for _, idxs in order:
        # Each scaffold group lands WHOLE in one split: this is the property
        # the leakage tests check. Because groups are indivisible, the actual
        # fractions can drift slightly from the targets (standard behaviour
        # for scaffold splits, same as the OGB implementation).
        if len(train) + len(idxs) <= n_train:
            train += idxs
        elif len(val) + len(idxs) <= n_val:
            val += idxs
        else:
            test += idxs

    return {
        "train": np.array(sorted(train), dtype=int),
        "val": np.array(sorted(val), dtype=int),
        "test": np.array(sorted(test), dtype=int),
    }


def random_split_idx(
    n: int,
    train_frac: float = 0.8,
    val_frac: float = 0.1,
    seed: int = 0,
) -> dict[str, np.ndarray]:
    """Plain random split (seeded). Used to show how much easier random splits
    are - expect inflated scores compared to the scaffold split."""
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    n_train, n_val = int(train_frac * n), int(val_frac * n)
    return {
        "train": np.sort(perm[:n_train]),
        "val": np.sort(perm[n_train:n_train + n_val]),
        "test": np.sort(perm[n_train + n_val:]),
    }


def subsample_idx(idx: np.ndarray, frac: float, seed: int) -> np.ndarray:
    """Randomly keep ``frac`` of the given indices (seeded), for low-data runs."""
    if frac >= 1.0:
        return idx.copy()
    rng = np.random.default_rng(seed)
    keep = rng.choice(len(idx), size=max(1, int(frac * len(idx))), replace=False)
    return np.sort(idx[keep])
