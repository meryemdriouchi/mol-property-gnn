"""Lightweight interpretability: which atoms drive the prediction?

Gradient-based attribution: run the model, backpropagate the output
probability (for the class of interest) to the input node features, and take
the norm of the gradient per atom. Integrated gradients (``n_steps > 1``)
averages gradients along a straight path from a zeroed molecule to the real
one, which is a bit more stable.

Scores are normalized to [0, 1] and drawn with RDKit atom highlighting.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from rdkit import Chem
from rdkit.Chem.Draw import rdMolDraw2D
from torch_geometric.data import Data

from .data.featurize import mol_to_graph
from .utils import ensure_dir, get_device


def atom_attribution(
    model: torch.nn.Module,
    data: Data,
    device: torch.device | None = None,
    task_index: int = 0,
    n_steps: int = 0,
) -> np.ndarray:
    """Per-atom importance scores in [0, 1] for one graph.

    Args:
        model: A trained GIN/GINE in eval mode (this function sets eval()).
        data: PyG Data for a single molecule.
        task_index: Which output column to explain (for multi-task models).
        n_steps: 0 or 1 -> plain gradients; >= 2 -> integrated gradients with
            that many interpolation steps from a zeroed input.
    """
    device = device or get_device()
    model.eval()
    model = model.to(device)
    data = data.clone().to(device)

    def _grad_for(x: torch.Tensor) -> torch.Tensor:
        """Gradient of P(active) w.r.t. the input features, shape [N, F]."""
        x = x.detach().clone().requires_grad_(True)
        d = data.clone()
        d.x = x
        logits = model(d)
        prob = torch.sigmoid(logits[0, task_index])  # P(active) for task
        prob.backward()
        return x.grad

    if n_steps and n_steps > 1:
        # Integrated gradients: average gradients along the path 0 -> x,
        # then multiply by the input (Sundararajan et al. 2017).
        baseline = torch.zeros_like(data.x)
        avg_grad = torch.zeros_like(data.x)
        for k in range(1, n_steps + 1):
            avg_grad = avg_grad + _grad_for(baseline + (k / n_steps) * (data.x - baseline))
        avg_grad = avg_grad / n_steps
        scores = ((data.x - baseline) * avg_grad).norm(dim=1).detach().cpu().numpy()
    else:
        scores = _grad_for(data.x).norm(dim=1).detach().cpu().numpy()

    span = scores.max() - scores.min()
    return (scores - scores.min()) / span if span > 0 else np.zeros_like(scores)


def highlight_molecule(smiles: str, scores: np.ndarray, out_path: str | Path,
                       title: str = "") -> Path:
    """Draw the molecule with atoms colored by importance (red = important)."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Cannot parse SMILES: {smiles}")

    # RDKit wants 0-1 rgb per highlighted atom: interpolate white -> red.
    colors = {i: (1.0, 1.0 - float(s), 1.0 - float(s)) for i, s in enumerate(scores)}
    drawer = rdMolDraw2D.MolDraw2DCairo(500, 400)
    drawer.DrawMolecule(mol, legend=title, highlightAtoms=list(range(mol.GetNumAtoms())),
                        highlightAtomColors=colors)
    drawer.FinishDrawing()
    out_path = Path(out_path)
    ensure_dir(out_path.parent)
    with open(out_path, "wb") as fh:
        fh.write(drawer.GetDrawingText())
    return out_path


def explain_smiles(model: torch.nn.Module, smiles: str, out_path: str | Path,
                   task_index: int = 0, n_steps: int = 0, device=None) -> tuple[Path, np.ndarray]:
    """Convenience wrapper: featurize -> attribute -> draw. Returns (path, scores)."""
    data = mol_to_graph(smiles)
    if data is None:
        raise ValueError(f"Cannot parse SMILES: {smiles}")
    scores = atom_attribution(model, data, device=device, task_index=task_index, n_steps=n_steps)
    path = highlight_molecule(smiles, scores, out_path, title=smiles)
    return path, scores
