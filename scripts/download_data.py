#!/usr/bin/env python
"""Download the MoleculeNet datasets (BBBP, Tox21, ESOL) into data/raw/.

Data files are NOT committed to git (see .gitignore). Run this once before
any experiment script.

Usage:
    python scripts/download_data.py                 # all three datasets
    python scripts/download_data.py --datasets bbbp esol
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from molgnn.data.datasets import DATASETS, load_clean_dataset  # noqa: E402
from molgnn.utils import setup_logger  # noqa: E402

logger = setup_logger("download_data")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", default=list(DATASETS),
                        choices=list(DATASETS), help="Datasets to download.")
    parser.add_argument("--data_dir", default="data", help="Data directory (default: data).")
    args = parser.parse_args()

    for name in args.datasets:
        # load_clean_dataset downloads, parses, canonicalizes and deduplicates.
        df = load_clean_dataset(name, args.data_dir)
        logger.info("%s ready: %d molecules after cleaning (stats: %s)",
                    name, len(df), dict(df.attrs))


if __name__ == "__main__":
    main()
