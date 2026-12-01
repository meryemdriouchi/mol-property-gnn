"""Self-supervised pretraining by atom-attribute masking (Hu et al. 2020).

About 15% of atoms in each molecule get their feature vectors zeroed out, and
the GIN encoder + a linear head must predict their atomic number from the
surrounding context. The encoder weights are then saved and can initialize a
downstream GIN via ``train._apply_pretraining``.

The same code runs on any file of SMILES (one per line, no labels needed);
the repo bundles a small sample file so the pipeline is testable offline.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from torch import nn
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader

from .data.featurize import ATOM_DIM, ATOM_FEATURE_SETS, NUM_ATOMIC_CLASSES, mol_to_graph
from .models.gin import GINEncoder
from .utils import ensure_dir, get_device, save_json, set_seed, setup_logger

# Offset of the atomic-number one-hot block inside the concatenated atom
# feature vector (it is the first block, so index = class index directly).
_ATOMIC_OFFSET = 0


def mask_atom_features(
    x: torch.Tensor, mask_rate: float, generator: torch.Generator
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Mask a fraction of atoms and build the prediction targets.

    Args:
        x: Node feature matrix [N, ATOM_DIM] (one-hot blocks).
        mask_rate: Fraction of nodes to mask.
        generator: Seeded torch generator for reproducibility.

    Returns:
        x_masked: copy of x with masked rows zeroed out.
        masked_idx: indices of masked nodes.
        targets: their true atomic-number class indices (argmax of the first
            feature block), shape [len(masked_idx)].
    """
    n = x.size(0)
    targets = x[:, _ATOMIC_OFFSET:_ATOMIC_OFFSET + NUM_ATOMIC_CLASSES].argmax(dim=1)
    k = max(1, int(mask_rate * n))  # always mask at least one atom
    perm = torch.randperm(n, generator=generator).to(x.device)
    masked_idx = perm[:k]
    x_masked = x.clone()
    x_masked[masked_idx] = 0.0
    return x_masked, masked_idx, targets[masked_idx]


class AtomMaskingModel(nn.Module):
    """GIN encoder + linear head predicting the masked atomic number."""

    def __init__(self, hidden_dim: int = 300, num_layers: int = 5, mlp_layers: int = 2,
                 aggr: str = "add", train_eps: bool = False, dropout: float = 0.5) -> None:
        super().__init__()
        self.encoder = GINEncoder(ATOM_DIM, hidden_dim, num_layers, mlp_layers=mlp_layers,
                                  train_eps=train_eps, aggr=aggr, dropout=dropout)
        self.head = nn.Linear(hidden_dim, NUM_ATOMIC_CLASSES)

    def forward(self, data: Data) -> torch.Tensor:
        """Per-node class logits [N, NUM_ATOMIC_CLASSES]."""
        return self.head(self.encoder.final_node_embedding(data))

    def masking_loss(self, data: Data, mask_rate: float, generator: torch.Generator) -> tuple[torch.Tensor, float]:
        """One masking step: mask atoms, predict, cross-entropy on masked ones.

        Returns (loss, accuracy) where accuracy is over masked atoms only.
        """
        masked = data.clone()
        x_masked, masked_idx, targets = mask_atom_features(data.x, mask_rate, generator)
        masked.x = x_masked
        logits = self.forward(masked)
        loss = nn.functional.cross_entropy(logits[masked_idx], targets)
        acc = float((logits[masked_idx].argmax(dim=1) == targets).float().mean().item())
        return loss, acc


def load_smiles_file(path: str | Path) -> list[str]:
    """Read a plain text file of SMILES (one per line; blank lines skipped)."""
    with open(path, "r", encoding="utf-8") as fh:
        return [line.strip() for line in fh if line.strip()]


def pretrain(cfg: dict[str, Any], logger=None) -> dict[str, Any]:
    """Run the full masking pretraining loop and save the encoder weights.

    Returns a dict with final train/val masked-prediction accuracy and the
    checkpoint path.
    """
    logger = logger or setup_logger("molgnn.pretrain")
    set_seed(int(cfg.get("seed", 0)))
    device = get_device()
    t, m, o = cfg["train"], cfg["model"], cfg["output"]
    mask_rate = float(cfg.get("mask_rate", 0.15))

    smiles = load_smiles_file(cfg["smiles_file"])
    graphs = [g for g in (mol_to_graph(s) for s in smiles) if g is not None]
    logger.info("Pretraining on %d molecules (mask rate %.2f)", len(graphs), mask_rate)

    rng = np.random.default_rng(int(cfg.get("seed", 0)))
    perm = rng.permutation(len(graphs))
    n_val = max(1, int(float(t.get("val_frac", 0.05)) * len(graphs)))
    val_idx, train_idx = perm[:n_val], perm[n_val:]

    def make_loader(idxs, shuffle):
        return DataLoader([graphs[i] for i in idxs], batch_size=int(t.get("batch_size", 256)),
                          shuffle=shuffle)

    train_loader = make_loader(train_idx, shuffle=True)
    val_loader = make_loader(val_idx, shuffle=False)

    model = AtomMaskingModel(hidden_dim=int(m.get("hidden", 300)),
                             num_layers=int(m.get("num_layers", 5)),
                             mlp_layers=int(m.get("mlp_layers", 2)),
                             aggr=m.get("aggr", "add"),
                             train_eps=bool(m.get("train_eps", False)),
                             dropout=float(m.get("dropout", 0.5))).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(t.get("lr", 1e-3)),
                                 weight_decay=float(t.get("weight_decay", 0.0)))
    gen = torch.Generator().manual_seed(int(cfg.get("seed", 0)))

    history = []
    for epoch in range(1, int(t.get("epochs", 10)) + 1):
        model.train()
        losses, accs = [], []
        for batch in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            loss, acc = model.masking_loss(batch, mask_rate, gen)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.item()))
            accs.append(acc)

        model.eval()
        val_accs = []
        with torch.no_grad():
            for batch in val_loader:
                batch = batch.to(device)
                _, acc = model.masking_loss(batch, mask_rate, gen)
                val_accs.append(acc)
        row = {"epoch": epoch, "train_loss": float(np.mean(losses)),
               "train_acc": float(np.mean(accs)),
               "val_acc": float(np.mean(val_accs)) if val_accs else float("nan")}
        history.append(row)
        logger.info("epoch %d | loss %.4f | mask-acc train %.3f val %.3f",
                    epoch, row["train_loss"], row["train_acc"], row["val_acc"])

    ckpt_path = ensure_dir(Path(o["checkpoint"]).parent) / Path(o["checkpoint"]).name
    torch.save({"encoder_state_dict": model.encoder.state_dict(),
                "config": cfg, "history": history}, ckpt_path)
    logger.info("Saved pretrained encoder to %s", ckpt_path)

    summary = {"checkpoint": str(ckpt_path), "final_train_acc": history[-1]["train_acc"],
               "final_val_acc": history[-1]["val_acc"], "history": history}
    save_json(summary, Path(o.get("results_dir", "results")) / "pretrain_summary.json")
    return summary
