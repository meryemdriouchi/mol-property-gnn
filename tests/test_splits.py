"""Split tests: no molecule and no scaffold may appear in two splits."""

import numpy as np

from molgnn.data.splits import (
    murcko_scaffold,
    random_split_idx,
    scaffold_split_idx,
    subsample_idx,
)

# 20 molecules; several share the benzene scaffold (must stay together) and
# several are acyclic (empty scaffold, also one group).
MOLECULES = [
    "c1ccccc1", "Cc1ccccc1", "O=C(O)c1ccccc1C(=O)O", "Oc1ccccc1",
    "COc1ccccc1", "Nc1ccccc1", "CC(=O)Nc1ccccc1", "Clc1ccccc1",
    "Brc1ccccc1", "O=Cc1ccccc1",
    "CCO", "CC(C)=O", "CCN", "O=C(N)C",  # acyclic -> scaffold ""
    "C1CCCCC1", "CC1CCCCC1", "C1CCNCC1",
    "c1ccncc1", "c1ccoc1", "c1ccsc1",
]


def _check_disjoint_and_complete(splits, n):
    all_idx = np.concatenate([splits[k] for k in ("train", "val", "test")])
    assert len(all_idx) == n
    assert len(set(all_idx.tolist())) == n  # no index in two splits
    assert set(all_idx.tolist()) == set(range(n))  # nobody dropped


def test_no_index_overlap():
    splits = scaffold_split_idx(MOLECULES, seed=0)
    _check_disjoint_and_complete(splits, len(MOLECULES))


def test_scaffolds_do_not_cross_splits():
    splits = scaffold_split_idx(MOLECULES, seed=0)
    scaffold_sets = {
        name: {murcko_scaffold(MOLECULES[i]) for i in idx}
        for name, idx in splits.items()
    }
    assert scaffold_sets["train"].isdisjoint(scaffold_sets["val"])
    assert scaffold_sets["train"].isdisjoint(scaffold_sets["test"])
    assert scaffold_sets["val"].isdisjoint(scaffold_sets["test"])


def test_shared_scaffold_stays_together():
    """Benzene-scaffold molecules must all land in the same split."""
    splits = scaffold_split_idx(MOLECULES, seed=0)
    benzene_like = [i for i, s in enumerate(MOLECULES) if murcko_scaffold(s) == "c1ccccc1"]
    assert len(benzene_like) > 1
    where = {name for name, idx in splits.items() if set(benzene_like) & set(idx.tolist())}
    assert len(where) == 1


def test_scaffold_split_is_deterministic():
    a = scaffold_split_idx(MOLECULES, seed=0)
    b = scaffold_split_idx(MOLECULES, seed=0)
    for k in ("train", "val", "test"):
        assert np.array_equal(a[k], b[k])


def test_randomized_scaffold_split_seeded_and_valid():
    a = scaffold_split_idx(MOLECULES, seed=42, randomized=True)
    b = scaffold_split_idx(MOLECULES, seed=42, randomized=True)
    for k in ("train", "val", "test"):
        assert np.array_equal(a[k], b[k])
    _check_disjoint_and_complete(a, len(MOLECULES))


def test_random_split_disjoint_deterministic():
    a = random_split_idx(len(MOLECULES), seed=0)
    b = random_split_idx(len(MOLECULES), seed=0)
    for k in ("train", "val", "test"):
        assert np.array_equal(a[k], b[k])
    _check_disjoint_and_complete(a, len(MOLECULES))


def test_subsample_idx():
    idx = np.arange(100)
    sub = subsample_idx(idx, 0.25, seed=0)
    assert len(sub) == 25
    assert set(sub.tolist()) <= set(idx.tolist())
    assert np.array_equal(subsample_idx(idx, 1.0, seed=0), idx)
