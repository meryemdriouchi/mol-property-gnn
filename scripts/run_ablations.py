#!/usr/bin/env python
"""Paper-style ablations on BBBP (or any dataset): aggregator, MLP depth,
epsilon training, readout, and number of layers - one knob at a time.

Usage:
    python scripts/run_ablations.py --dataset bbbp --ablation aggr
    python scripts/run_ablations.py --dataset bbbp --ablation all --seeds 0 1 2
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from molgnn.train import run_experiment  # noqa: E402
from molgnn.utils import append_result_row, load_config, setup_logger  # noqa: E402

logger = setup_logger("run_ablations")

# Each ablation: name -> (dotted override prefix, list of values).
ABLATIONS = {
    "aggr": ("model.aggr", ["add", "mean", "max"]),
    "mlp_layers": ("model.mlp_layers", [1, 2]),
    "eps": ("model.train_eps", [False, True]),
    "readout": ("model.readout_aggr", ["add", "mean", "max"]),
    "num_layers": ("model.num_layers", [3, 4, 5]),
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="bbbp")
    parser.add_argument("--ablation", default="all",
                        choices=[*ABLATIONS, "all"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--config", default=None, help="Base config (default: configs/<dataset>_gin.yaml).")
    parser.add_argument("--out", default="results/ablations.csv")
    args = parser.parse_args()

    config_path = args.config or f"configs/{args.dataset}_gin.yaml"
    base = load_config(config_path)
    names = list(ABLATIONS) if args.ablation == "all" else [args.ablation]

    for name in names:
        key, values = ABLATIONS[name]
        section, field = key.split(".")
        for value in values:
            cfg = {**base, section: {**base[section], field: value}}
            tag = f"ablate_{name}_{value}"
            for seed in args.seeds:
                row = run_experiment(cfg, seed=seed, logger=logger, tag=tag)
                append_result_row(args.out, {**row, "ablation": name, "value": str(value)})
            logger.info("ablation %s=%s done", name, value)

    df = pd.read_csv(args.out)
    metric_cols = [c for c in df.columns if c.startswith("test_")]
    summary = df.groupby(["ablation", "value"])[metric_cols].agg(["mean", "std"]).round(4)
    print("\nAblation summary (mean +/- std):\n", summary)


if __name__ == "__main__":
    main()
