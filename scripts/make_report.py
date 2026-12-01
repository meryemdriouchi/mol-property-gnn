#!/usr/bin/env python
"""Aggregate all experiment CSVs in results/ into one report.

Produces:
  - results/report.md          (markdown tables, mean +/- std across seeds)
  - results/report.csv         (the same tables, machine-readable)
  - results/figures/lowdata_curve.png
  - results/figures/ablations.png

Any table cell for which no results exist is written as "TBD" - the script
never invents numbers.

Usage:
    python scripts/make_report.py
    python scripts/make_report.py --results_dir results
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # headless rendering
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

METRICS = ["test_roc_auc", "test_pr_auc", "test_rmse", "test_mae"]
METRIC_NAMES = {"test_roc_auc": "ROC-AUC", "test_pr_auc": "PR-AUC",
                "test_rmse": "RMSE", "test_mae": "MAE"}


def mean_std_table(df: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
    """Pivot a results CSV into a mean +/- std table; missing -> 'TBD'."""
    if df.empty:
        return pd.DataFrame()
    metrics = [m for m in METRICS if m in df.columns]
    agg = df.groupby(group_cols)[metrics].agg(["mean", "std"])
    out = {}
    for key in agg.index:
        parts = key if isinstance(key, tuple) else (key,)
        label = " / ".join(str(p) for p in parts)
        cells = {}
        for m in metrics:
            mean, std = agg.loc[key, (m, "mean")], agg.loc[key, (m, "std")]
            cells[METRIC_NAMES[m]] = ("TBD" if pd.isna(mean)
                                      else f"{mean:.3f} ± {std:.3f}" if not pd.isna(std)
                                      else f"{mean:.3f}")
        out[label] = cells
    return pd.DataFrame(out).T


def write_table(md_lines: list[str], title: str, table: pd.DataFrame, notes: str = "") -> None:
    md_lines.append(f"\n### {title}\n")
    if notes:
        md_lines.append(notes + "\n")
    if table.empty:
        md_lines.append("_No results yet - TBD._\n")
        return
    md_lines.append(table.to_markdown())


def make_lowdata_figure(df: pd.DataFrame, out_path: Path, metric: str = "test_roc_auc") -> None:
    if df.empty or metric not in df.columns:
        return
    plt.figure(figsize=(6, 4))
    for method, sub in df.groupby("method"):
        g = sub.groupby("fraction")[metric].agg(["mean", "std"]).reset_index()
        plt.errorbar(g["fraction"] * 100, g["mean"], yerr=g["std"],
                     marker="o", capsize=3, label=method)
    plt.xlabel("% of training labels")
    plt.ylabel(METRIC_NAMES.get(metric, metric))
    plt.title("Low-data performance (mean ± std)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def make_ablation_figure(df: pd.DataFrame, out_path: Path, metric: str = "test_roc_auc") -> None:
    if df.empty or metric not in df.columns:
        return
    g = df.groupby(["ablation", "value"])[metric].agg(["mean", "std"]).reset_index()
    labels = [f"{a}\n={v}" for a, v in zip(g["ablation"], g["value"])]
    x = np.arange(len(g))
    plt.figure(figsize=(8, 4))
    plt.bar(x, g["mean"], yerr=g["std"], capsize=3)
    plt.xticks(x, labels, fontsize=8)
    plt.ylabel(METRIC_NAMES.get(metric, metric))
    plt.title("Paper-style ablations (mean ± std)")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results_dir", default="results")
    args = parser.parse_args()
    rdir = Path(args.results_dir)
    fig_dir = rdir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    def load(name: str) -> pd.DataFrame:
        path = rdir / name
        return pd.read_csv(path) if path.exists() else pd.DataFrame()

    md = ["# mol-property-gnn - results report",
          "",
          "All numbers are mean ± std over seeds on the held-out TEST split",
          "(model selection used validation only). 'TBD' = not run yet.",
          "Protocol: scaffold split unless stated otherwise."]

    gnn = load("gnn_bbbp.csv")
    for ds in ("tox21", "esol"):
        gnn = pd.concat([gnn, load(f"gnn_{ds}.csv")], ignore_index=True)
    gnn = pd.concat([gnn, load("gnn_bbbp_pretrained.csv")], ignore_index=True)
    baselines = load("baselines.csv")
    ablations = load("ablations.csv")
    lowdata = load("lowdata.csv")
    tu = load("tu_benchmark.csv")

    combined = pd.concat([gnn, baselines], ignore_index=True)
    combined = combined.rename(columns={"model": "method"}) if "model" in combined.columns else combined
    if not combined.empty and "method" not in combined.columns:
        combined["method"] = combined.get("tag", "gnn")

    # Dataset x model table
    if not combined.empty:
        combined["method"] = combined["method"].fillna(combined.get("tag", "gnn"))
        table = mean_std_table(combined.dropna(subset=["method"]), ["dataset", "method"])
    else:
        table = pd.DataFrame()
    write_table(md, "Main results: dataset x model (test, mean ± std)", table)

    # Split comparison
    if not gnn.empty and "split" in gnn.columns and gnn["split"].nunique() > 1:
        write_table(md, "Scaffold vs random split", mean_std_table(gnn, ["dataset", "split"]))

    # Ablations
    write_table(md, "Ablations", mean_std_table(ablations, ["ablation", "value"]))

    # Low data
    write_table(md, "Low-data curve", mean_std_table(lowdata, ["method", "fraction"]))

    # TU sanity benchmark
    if not tu.empty:
        md.append("\n### TU sanity benchmark (optimistic protocol - validation only)\n")
        md.append(tu.to_markdown(index=False))
        md.append("\nNote: 'paper_reference' is from Xu et al. 2019 and is NOT produced by this code.\n")

    md.append("\n## Figures\n")
    md.append("- `figures/lowdata_curve.png` - metric vs % of training labels, with error bars.")
    md.append("- `figures/ablations.png` - ablation bar chart with error bars.")

    make_lowdata_figure(lowdata, fig_dir / "lowdata_curve.png")
    make_ablation_figure(ablations, fig_dir / "ablations.png")

    (rdir / "report.md").write_text("\n".join(md), encoding="utf-8")
    if not table.empty:
        table.to_csv(rdir / "report.csv")
    print(f"Wrote {rdir / 'report.md'}")


if __name__ == "__main__":
    main()
