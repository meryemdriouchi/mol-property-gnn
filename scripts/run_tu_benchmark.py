#!/usr/bin/env python
"""Sanity benchmark: reproduce the GIN paper's GIN-0 numbers on the TUDataset
benchmarks MUTAG, PTC_MR, NCI1 and PROTEINS (paper: 89.4 / 64.6 / 82.7 / 76.2
test accuracy).

PROTOCOL WARNING (matches the paper, and is why the numbers are optimistic):
10-fold cross-validation where, within each fold, the BEST epoch is selected
by the accuracy on the held-out fold itself. That is test-set selection and
would be invalid for the molecular experiments - here it exists only to check
that this GIN implementation matches the published GIN-0 results. The paper
reference column is printed for comparison; it is not a result of this code.

Usage:
    python scripts/run_tu_benchmark.py --datasets MUTAG PTC_MR NCI1 PROTEINS
    python scripts/run_tu_benchmark.py --datasets MUTAG --epochs 50   # quick check
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import KFold
from torch import nn
from torch_geometric.datasets import TUDataset
from torch_geometric.loader import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from molgnn.models.gin import GIN  # noqa: E402
from molgnn.utils import append_result_row, get_device, setup_logger  # noqa: E402

logger = setup_logger("run_tu_benchmark")

PAPER = {"MUTAG": 89.4, "PTC_MR": 64.6, "NCI1": 82.7, "PROTEINS": 76.2}


def train_fold(model, train_loader, test_loader, epochs, device, lr=0.01):
    """Train one fold; return the best test-fold accuracy over epochs
    (paper's optimistic protocol - see module docstring)."""
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=50, gamma=0.5)
    criterion = nn.CrossEntropyLoss()
    best = 0.0
    for epoch in range(1, epochs + 1):
        model.train()
        for batch in train_loader:
            batch = batch.to(device)
            batch.x = batch.x.float()  # TU datasets store integer atom labels
            optimizer.zero_grad()
            loss = criterion(model(batch), batch.y)
            loss.backward()
            optimizer.step()
        scheduler.step()

        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for batch in test_loader:
                batch = batch.to(device)
                batch.x = batch.x.float()
                pred = model(batch).argmax(dim=1)
                correct += int((pred == batch.y).sum())
                total += batch.y.size(0)
        best = max(best, correct / total)
        if epoch % 50 == 0:
            logger.info("epoch %d | fold best acc %.4f", epoch, best)
    return best


def run_dataset(name, epochs, seed, device):
    dataset = TUDataset(root="data/tu", name=name)
    dataset = dataset.shuffle()
    n = len(dataset)
    kf = KFold(n_splits=10, shuffle=True, random_state=seed)
    num_classes = int(dataset.num_classes)
    in_dim = dataset.num_features

    fold_accs = []
    for fold, (tr, te) in enumerate(kf.split(np.arange(n))):
        model = GIN(in_dim=in_dim, hidden_dim=64, num_layers=5, mlp_layers=2,
                    aggr="add", readout_aggr="add", dropout=0.5,
                    num_tasks=num_classes).to(device)
        train_loader = DataLoader(dataset[tr.tolist()], batch_size=128, shuffle=True)
        test_loader = DataLoader(dataset[te.tolist()], batch_size=128)
        acc = train_fold(model, train_loader, test_loader, epochs, device)
        fold_accs.append(acc)
        logger.info("%s fold %d/10: best acc %.4f", name, fold + 1, acc)

    return float(np.mean(fold_accs)), float(np.std(fold_accs)), n, in_dim


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", default=list(PAPER))
    parser.add_argument("--epochs", type=int, default=350, help="Paper uses 350.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="results/tu_benchmark.csv")
    args = parser.parse_args()

    device = get_device()
    for name in args.datasets:
        mean, std, n, in_dim = run_dataset(name, args.epochs, args.seed, device)
        logger.info("%s: %.1f +/- %.1f (paper reference %.1f, n=%d, in_dim=%d)",
                    name, 100 * mean, 100 * std, PAPER[name], n, in_dim)
        append_result_row(args.out, {
            "dataset": name, "gnn0_test_acc_mean": round(100 * mean, 2),
            "gnn0_test_acc_std": round(100 * std, 2),
            "paper_reference": PAPER[name], "n_molecules": n,
            "protocol": "10-fold CV, best epoch on held-out fold (optimistic, paper protocol)",
        })

    print(f"\nResults appended to {args.out}")


if __name__ == "__main__":
    main()
