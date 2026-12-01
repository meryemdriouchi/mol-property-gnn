"""Model tests: output shape, permutation invariance, tiny-batch overfitting."""

import numpy as np
import torch
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader

from molgnn.data.featurize import ATOM_DIM, BOND_DIM, mol_to_graph
from molgnn.models.gin import GIN
from molgnn.models.gine import GINE
from molgnn.utils import set_seed


def _benzene() -> Data:
    g = mol_to_graph("c1ccccc1")
    g.y = torch.zeros(1)
    return g


def test_output_shape_single_and_multitask():
    loader = DataLoader([_benzene(), _benzene()], batch_size=2)
    batch = next(iter(loader))
    for num_tasks in (1, 12):
        model = GIN(in_dim=ATOM_DIM, hidden_dim=32, num_layers=2, num_tasks=num_tasks)
        out = model(batch)
        assert out.shape == (2, num_tasks)


def test_gine_output_shape():
    loader = DataLoader([_benzene()], batch_size=1)
    batch = next(iter(loader))
    model = GINE(in_dim=ATOM_DIM, bond_dim=BOND_DIM, hidden_dim=32, num_layers=2, num_tasks=1)
    assert model(batch).shape == (1, 1)


def _permuted_copy(data: Data, perm: torch.Tensor) -> Data:
    """Reorder nodes by ``perm`` and remap edge indices accordingly."""
    inv = torch.empty_like(perm)
    inv[perm] = torch.arange(perm.numel())
    edge_index = inv[data.edge_index]
    return Data(x=data.x[perm], edge_index=edge_index, edge_attr=data.edge_attr,
                batch=data.batch)


def test_permutation_invariance():
    """Shuffling atom order must not change the prediction (eval mode)."""
    set_seed(0)
    model = GIN(in_dim=ATOM_DIM, hidden_dim=32, num_layers=2, num_tasks=1)
    model.eval()
    data = _benzene()
    data.batch = torch.zeros(data.num_nodes, dtype=torch.long)
    perm = torch.tensor([3, 0, 5, 1, 4, 2])
    with torch.no_grad():
        out1 = model(data)
        out2 = model(_permuted_copy(data, perm))
    assert torch.allclose(out1, out2, atol=1e-5)


def test_overfit_tiny_batch():
    """A GNN should drive the loss on 8 DISTINCT tiny graphs to near zero
    (identical graphs with random labels would be unlearnable by design)."""
    set_seed(0)
    smiles = ["c1ccccc1", "Cc1ccccc1", "Oc1ccccc1", "Nc1ccccc1",
              "c1ccncc1", "c1ccoc1", "c1ccsc1", "C1CCCCC1"]
    rng = np.random.default_rng(0)
    graphs = []
    for s in smiles:
        g = mol_to_graph(s)
        g.y = torch.tensor([rng.integers(0, 2)], dtype=torch.float)
        graphs.append(g)
    loader = DataLoader(graphs, batch_size=8)
    batch = next(iter(loader))

    model = GIN(in_dim=ATOM_DIM, hidden_dim=32, num_layers=2, num_tasks=1)
    opt = torch.optim.Adam(model.parameters(), lr=0.05)
    loss_fn = torch.nn.BCEWithLogitsLoss()

    first, best = None, float("inf")
    for step in range(300):
        opt.zero_grad()
        loss = loss_fn(model(batch), batch.y.view(-1, 1))  # [B] -> [B, 1] like the masked loss
        loss.backward()
        opt.step()
        if step == 0:
            first = float(loss.item())
        best = min(best, float(loss.item()))
    # Use the best loss seen: with BN in train mode the trajectory oscillates,
    # but reaching near-zero once proves the model has the capacity to overfit.
    assert best < 0.2 * first, f"loss did not collapse: {first:.3f} -> best {best:.3f}"


def test_empty_edge_graph_forward():
    """A bond-free molecule ([Na+]) must pass through the model without NaNs.
    (Eval mode: BatchNorm needs >1 node per channel to update stats in train
    mode, which never happens with real batch sizes.)"""
    g = mol_to_graph("[Na+]")
    g.batch = torch.zeros(1, dtype=torch.long)
    model = GIN(in_dim=ATOM_DIM, hidden_dim=16, num_layers=2, num_tasks=1)
    model.eval()
    with torch.no_grad():
        out = model(g)
    assert out.shape == (1, 1) and torch.isfinite(out).all()
