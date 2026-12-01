#!/usr/bin/env python
"""Pretrain the GIN encoder by atom-attribute masking.

Input is any text file with one SMILES per line and no labels (for a real
run: a 100k-250k molecule ZINC/ChEMBL subset). The bundled sample file lets
you test the pipeline without downloads.

Usage:
    python scripts/run_pretrain.py --config configs/pretrain.yaml
    python scripts/run_pretrain.py --config configs/pretrain.yaml \
        -o smiles_file=data/raw/zinc_100k.txt -o train.epochs=50
Then fine-tune with e.g.:
    python scripts/run_gnn.py --config configs/bbbp_gin.yaml \
        -o pretrain.enabled=true -o pretrain.checkpoint=checkpoints/pretrain_encoder.pt
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from molgnn.pretrain import pretrain  # noqa: E402
from molgnn.utils import load_config, setup_logger, with_overrides  # noqa: E402

logger = setup_logger("run_pretrain")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/pretrain.yaml")
    parser.add_argument("-o", "--override", action="append", default=[],
                        help="Config override as dotted.key=value (repeatable)")
    args = parser.parse_args()

    cfg = with_overrides(load_config(args.config), args.override)
    summary = pretrain(cfg, logger=logger)
    print(f"Pretraining done. Final masked-atom accuracy: "
          f"train {summary['final_train_acc']:.3f}, val {summary['final_val_acc']:.3f}")
    print(f"Encoder saved to {summary['checkpoint']}")


if __name__ == "__main__":
    main()
