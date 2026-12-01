#!/usr/bin/env python
"""Train and evaluate the GNN for one config, across several seeds.

Usage:
    python scripts/run_gnn.py --config configs/bbbp_gin.yaml
    python scripts/run_gnn.py --config configs/tox21_gin.yaml --seeds 0 1
    python scripts/run_gnn.py --config configs/bbbp_gin.yaml -o train.epochs=50
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from molgnn.train import run_experiment  # noqa: E402
from molgnn.utils import append_result_row, load_config, setup_logger, with_overrides  # noqa: E402

logger = setup_logger("run_gnn")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="Path to a YAML config.")
    parser.add_argument("--seeds", nargs="+", type=int, default=None,
                        help="Seeds to run (default: seeds list from the config).")
    parser.add_argument("--tag", default="gnn", help="Run tag (used in result rows).")
    parser.add_argument("--out", default=None, help="Results CSV (default: results/gnn_<dataset>.csv).")
    parser.add_argument("-o", "--override", action="append", default=[],
                        help="Config override as dotted.key=value (repeatable), e.g. -o train.epochs=50")
    args = parser.parse_args()

    cfg = with_overrides(load_config(args.config), args.override)
    seeds = args.seeds if args.seeds is not None else cfg.get("seeds", [cfg.get("seed", 0)])
    out = args.out or f"results/gnn_{cfg['dataset']}.csv"

    rows = []
    for seed in seeds:
        row = run_experiment(cfg, seed=seed, logger=logger, tag=args.tag)
        append_result_row(out, row)
        rows.append(row)
        logger.info("seed %d done: %s", seed,
                    {k: round(v, 4) for k, v in row.items() if k.startswith("test_")})

    df = pd.DataFrame(rows)
    metric_cols = [c for c in df.columns if c.startswith("test_")]
    summary = df[metric_cols].agg(["mean", "std"]).round(4)
    print(f"\n{cfg['dataset']} / {args.tag} summary over {len(seeds)} seeds:\n{summary}")
    print(f"Per-run results appended to {out}")


if __name__ == "__main__":
    main()
