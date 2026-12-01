"""Pretraining tests: masking is correct and the loss decreases."""

from pathlib import Path

import torch

from molgnn.data.featurize import NUM_ATOMIC_CLASSES, mol_to_graph
from molgnn.pretrain import AtomMaskingModel, load_smiles_file, mask_atom_features
from molgnn.utils import REPO_ROOT, set_seed

SAMPLE_FILE = REPO_ROOT / "data" / "sample_smiles.txt"


def test_sample_file_bundled_and_parseable():
    smiles = load_smiles_file(SAMPLE_FILE)
    assert len(smiles) >= 50
    graphs = [mol_to_graph(s) for s in smiles[:12]]  # the first 12 must all be valid
    assert all(g is not None for g in graphs)


def test_masking_masks_at_least_one_and_targets_match():
    set_seed(0)
    g = mol_to_graph("c1ccccc1")
    gen = torch.Generator().manual_seed(0)
    x_masked, idx, targets = mask_atom_features(g.x, 0.15, gen)
    assert len(idx) >= 1
    assert torch.all(x_masked[idx] == 0)  # masked rows zeroed
    expected = g.x[:, :NUM_ATOMIC_CLASSES].argmax(dim=1)[idx]
    assert torch.equal(targets, expected)
    assert targets.max() < NUM_ATOMIC_CLASSES


def test_one_masking_step_runs():
    set_seed(0)
    g = mol_to_graph("c1ccccc1")
    g.batch = torch.zeros(g.num_nodes, dtype=torch.long)
    model = AtomMaskingModel(hidden_dim=32, num_layers=2)
    gen = torch.Generator().manual_seed(0)
    loss, acc = model.masking_loss(g, 0.15, gen)
    assert torch.isfinite(loss)
    assert 0.0 <= acc <= 1.0


def test_loss_decreases_on_sample():
    """A few optimization steps on one masked molecule must reduce the loss."""
    set_seed(0)
    g = mol_to_graph("CN1C=NC2=C1C(=O)N(C(=O)N2C)C")  # caffeine, 14 atoms
    g.batch = torch.zeros(g.num_nodes, dtype=torch.long)
    model = AtomMaskingModel(hidden_dim=32, num_layers=2)
    opt = torch.optim.Adam(model.parameters(), lr=0.05)
    gen = torch.Generator().manual_seed(0)

    losses = []
    for _ in range(80):
        opt.zero_grad()
        loss, _ = model.masking_loss(g, 0.3, gen)  # mask 30% so every step has targets
        loss.backward()
        opt.step()
        losses.append(float(loss.item()))
    assert losses[-1] < losses[0], f"loss did not decrease: {losses[0]:.3f} -> {losses[-1]:.3f}"
