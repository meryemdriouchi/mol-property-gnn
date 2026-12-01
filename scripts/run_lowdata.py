#!/usr/bin/env python
"""Low-data experiment: train on 10/25/50/100% of the training labels and
compare scratch GNN vs pretrained GNN vs the best fingerprint baseline.

The TEST set always stays the same; only the training subset shrinks.
Results feed the low-data curve figure produced by make_report.py.

Usage:
    python scripts/run_lowdata.py --dataset bbbp
    python scripts/run_lowdata.py --dataset bbbp --fractions 0.1 0.25 --seeds 0 1
    python scripts/run_lowdata.py --dataset bbbp --methods gnn gnn_pretrained ecfp_xgb \
        --pretrain_ckpt checkpoints/pretrain_encoder.pt
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from molgnn.data.datasets import get_dataset, load_clean_dataset  # noqa: E402
from molgnn.metrics import classification_metrics, regression_metrics  # noqa: E402
from molgnn.data.splits import subsample_idx  # noqa: E402
from molgnn.models.baselines import featurize_smiles_list, get_baseline_model  # noqa: E402
from molgnn.train import run_experiment  # noqa: E402
from molgnn.utils import append_result_row, load_config, setup_logger  # noqa: E402

logger = setup_logger("run_lowdata")


def run_baseline_lowdata(dataset, cfg, method, fractions, seeds, out):
    """Fingerprint baseline with the same splits and training subsets."""
    df = load_clean_dataset(dataset, cfg.get("data_dir", "data"))
    task_type = "regression" if dataset == "esol" else "classification"
    task_cols = [c for c in df.columns if c != "smiles"]
    X = featurize_smiles_list(df["smiles"].tolist(), method.split("_")[0])
    y = df[task_cols].astype(float).to_numpy()
    data = get_dataset(dataset, cfg, seed=0)  # deterministic scaffold split
    test_idx = data["splits"]["test"]

    for seed in seeds:
        for frac in fractions:
            train_idx = subsample_idx(data["splits"]["train"], frac, seed=seed)
            per_task = []
            for t in range(y.shape[1]):
                ytr = y[train_idx, t]
                m = ~np.isnan(ytr)
                if m.sum() == 0:
                    continue
                model = get_baseline_model(method, task_type, seed=seed)
                model.fit(X[train_idx][m], ytr[m])
                yte, Xte = y[test_idx, t], X[test_idx]
                te = ~np.isnan(yte)
                if task_type == "classification":
                    per_task.append(classification_metrics(yte[te], model.predict_proba(Xte[te])[:, 1]))
                else:
                    per_task.append(regression_metrics(yte[te], model.predict(Xte[te])))
            keys = ["rmse", "mae"] if task_type == "regression" else ["roc_auc", "pr_auc"]
            row = {"dataset": dataset, "method": method, "seed": seed, "fraction": frac,
                   "n_train": int(len(train_idx))}
            for k in keys:
                vals = [t[k] for t in per_task if not np.isnan(t[k])]
                row[f"test_{k}"] = float(np.mean(vals)) if vals else float("nan")
            append_result_row(out, row)
            logger.info("%s frac=%.2f seed=%d -> %s", method, frac, seed,
                        {k: round(v, 4) for k, v in row.items() if k.startswith("test_")})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="bbbp")
    parser.add_argument("--config", default=None, help="Base config (default: configs/<dataset>_gin.yaml).")
    parser.add_argument("--fractions", nargs="+", type=float, default=[0.1, 0.25, 0.5, 1.0])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--methods", nargs="+", default=["gnn", "gnn_pretrained", "ecfp_xgb"],
                        help="gnn | gnn_pretrained | any baseline model name")
    parser.add_argument("--pretrain_ckpt", default="checkpoints/pretrain_encoder.pt")
    parser.add_argument("--out", default="results/lowdata.csv")
    args = parser.parse_args()

    config_path = args.config or f"configs/{args.dataset}_gin.yaml"
    base = load_config(config_path)

    for method in args.methods:
        if method in ("gnn", "gnn_pretrained"):
            cfg = {**base}
            if method == "gnn_pretrained":
                cfg["pretrain"] = {"enabled": True, "checkpoint": args.pretrain_ckpt}
            for seed in args.seeds:
                for frac in args.fractions:
                    row = run_experiment(cfg, seed=seed, logger=logger,
                                         train_frac_override=frac,
                                         tag=f"lowdata_{method}")
                    append_result_row(args.out, {**row, "method": method, "fraction": frac})
        else:
            run_baseline_lowdata(args.dataset, base, method, args.fractions, args.seeds, args.out)

    df = pd.read_csv(args.out)
    metric_cols = [c for c in df.columns if c.startswith("test_")]
    summary = df.groupby(["method", "fraction"])[metric_cols].agg(["mean", "std"]).round(4)
    print("\nLow-data summary (mean +/- std):\n", summary)


if __name__ == "__main__":
    main()
