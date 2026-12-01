#!/usr/bin/env python
"""Run the classical baselines on one dataset and split.

Baselines: ECFP (Morgan radius 2, 2048 bits) + RandomForest / XGBoost / MLP,
and RDKit descriptors + XGBoost. They use the SAME cleaned molecules and the
SAME splits as the GNN runs, so the comparison answers "do GNNs beat
fingerprints?" fairly.

Usage:
    python scripts/run_baselines.py --dataset bbbp
    python scripts/run_baselines.py --dataset tox21 --split random --seeds 0 1
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from molgnn.data.datasets import load_clean_dataset  # noqa: E402
from molgnn.data.splits import random_split_idx, scaffold_split_idx  # noqa: E402
from molgnn.metrics import classification_metrics, regression_metrics  # noqa: E402
from molgnn.models.baselines import featurize_smiles_list, get_baseline_model  # noqa: E402
from molgnn.utils import append_result_row, setup_logger  # noqa: E402

logger = setup_logger("run_baselines")


def fit_eval_task(model_name, task_type, X, y, splits, seed):
    """Train one baseline per task column; return metric dicts per task."""
    results = []
    for t in range(y.shape[1]):
        ytr, yte = y[splits["train"], t], y[splits["test"], t]
        tr_mask, te_mask = ~np.isnan(ytr), ~np.isnan(yte)
        if tr_mask.sum() == 0 or te_mask.sum() == 0:
            results.append({})  # no labels for this task in this split
            continue
        model = get_baseline_model(model_name, task_type, seed=seed)
        model.fit(X[splits["train"]][tr_mask], ytr[tr_mask])
        yte, Xte = yte[te_mask], X[splits["test"]][te_mask]
        if task_type == "classification":
            results.append(classification_metrics(yte, model.predict_proba(Xte)[:, 1]))
        else:
            results.append(regression_metrics(yte, model.predict(Xte)))
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="bbbp", choices=["bbbp", "tox21", "esol"])
    parser.add_argument("--split", default="scaffold",
                        choices=["scaffold", "random", "randomized_scaffold"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--models", nargs="+",
                        default=["ecfp_rf", "ecfp_xgb", "ecfp_mlp", "desc_xgb"])
    parser.add_argument("--data_dir", default="data")
    parser.add_argument("--out", default="results/baselines.csv")
    args = parser.parse_args()

    df = load_clean_dataset(args.dataset, args.data_dir)
    smiles = df["smiles"].tolist()
    task_cols = [c for c in df.columns if c != "smiles"]
    task_type = "regression" if args.dataset == "esol" else "classification"
    y = df[task_cols].astype(float).to_numpy()

    features = {m: featurize_smiles_list(smiles, m.split("_")[0]) for m in set(args.models)}

    for seed in args.seeds:
        if args.split == "random":
            splits = random_split_idx(len(df), seed=seed)
        else:
            splits = scaffold_split_idx(smiles, seed=seed,
                                        randomized=(args.split == "randomized_scaffold"))
        for model_name in args.models:
            per_task = fit_eval_task(model_name, task_type, features[model_name],
                                     y, splits, seed)
            keys = ["rmse", "mae"] if task_type == "regression" else ["roc_auc", "pr_auc"]
            row = {"dataset": args.dataset, "model": model_name, "seed": seed,
                   "split": args.split, "n_test": int(len(splits["test"]))}
            for k in keys:
                vals = [t[k] for t in per_task if k in t and not np.isnan(t[k])]
                row[f"test_{k}"] = float(np.mean(vals)) if vals else float("nan")
            append_result_row(args.out, row)
            logger.info("%s seed %d %s: %s", model_name, seed, args.split,
                        {k: round(v, 4) for k, v in row.items() if k.startswith("test_")})

    # Print a mean +/- std summary over seeds (only metrics present in the CSV).
    res = pd.read_csv(args.out)
    metric_cols = [c for c in ("test_roc_auc", "test_pr_auc", "test_rmse", "test_mae")
                   if c in res.columns]
    summary = (res.groupby(["dataset", "model", "split"])[metric_cols]
               .agg(["mean", "std"]).round(4))
    print("\nSummary (mean +/- std across seeds):\n", summary)


if __name__ == "__main__":
    main()
