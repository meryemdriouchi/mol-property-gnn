"""Featurizer tests: atom counts, symmetric edges, bond-free molecules."""

import torch

from molgnn.data.featurize import (
    ATOM_DIM,
    BOND_DIM,
    atom_to_feature_vector,
    mol_to_graph,
    one_hot,
    smiles_to_mol,
)


def test_atom_count_benzene():
    g = mol_to_graph("c1ccccc1")
    assert g is not None
    assert g.x.shape == (6, ATOM_DIM)
    assert g.num_nodes == 6


def test_edges_are_symmetric():
    """Every bond is stored in both directions (i->j and j->i)."""
    g = mol_to_graph("CCO")  # ethanol: 2 bonds -> 4 directed edges
    assert g.edge_index.shape == (2, 4)
    edges = set(map(tuple, g.edge_index.t().tolist()))
    for i, j in edges:
        assert (j, i) in edges
    assert g.edge_attr.shape == (4, BOND_DIM)


def test_single_atom_molecule_no_bonds():
    """[Na+] has one atom and zero bonds: no crash, empty edge tensors."""
    g = mol_to_graph("[Na+]")
    assert g is not None
    assert g.x.shape == (1, ATOM_DIM)
    assert g.edge_index.shape == (2, 0)
    assert g.edge_attr.shape == (0, BOND_DIM)
    assert g.edge_index.dtype == torch.long


def test_water_single_atom():
    g = mol_to_graph("O")
    assert g is not None and g.num_nodes == 1


def test_invalid_smiles_returns_none():
    assert mol_to_graph("not_a_smiles") is None
    assert smiles_to_mol("") is None
    assert smiles_to_mol("C(C(C") is None  # unbalanced ring/parens


def test_one_hot_unknown_value_falls_into_last_slot():
    vec = one_hot("Xx", ["C", "N", "other"])
    assert vec == [0, 0, 1]
    assert sum(one_hot(1, [0, 1, 2])) == 1


def test_atom_features_have_expected_length():
    atom = smiles_to_mol("CCO").GetAtomWithIdx(0)
    assert len(atom_to_feature_vector(atom)) == ATOM_DIM


def test_featurization_is_deterministic():
    g1, g2 = mol_to_graph("c1ccccc1"), mol_to_graph("c1ccccc1")
    assert torch.equal(g1.x, g2.x)
    assert torch.equal(g1.edge_index, g2.edge_index)


def test_same_molecule_different_smiles_same_graph():
    """'OCC' and 'CCO' are the same molecule written differently: same node
    count, same edge count, and the same MULTISET of atom feature rows
    (atom order itself may differ)."""
    g1 = mol_to_graph("OCC")
    g2 = mol_to_graph("CCO")
    assert g1.num_nodes == g2.num_nodes == 3
    assert g1.edge_index.shape == g2.edge_index.shape
    rows1 = sorted(map(tuple, g1.x.tolist()))
    rows2 = sorted(map(tuple, g2.x.tolist()))
    assert rows1 == rows2
