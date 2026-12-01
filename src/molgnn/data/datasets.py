"""Dataset registry and loaders for BBBP, Tox21 and ESOL (MoleculeNet).

Data files are downloaded on demand into ``data_dir/raw`` (never committed
to git). Each loader returns a cleaned dataframe (invalid SMILES dropped,
canonicalized, deduplicated BEFORE splitting), a parallel list of PyG
``Data`` graphs and split indices.
"""

from __future__ import annotations

import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader

from ..utils import ensure_dir, setup_logger
from .featurize import attach_labels, clean_dataframe, featurize_with_cache
from .splits import random_split_idx, scaffold_split_idx, subsample_idx

logger = setup_logger(__name__)

# MoleculeNet CSV sources (Wu et al. 2018).
DATASETS: dict[str, dict[str, Any]] = {
    "bbbp": {
        "url": "https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/BBBP.csv",
        "filename": "BBBP.csv",
        "smiles_col": "smiles",
        "label_cols": ["p_np"],
        "task_type": "classification",
        "source": "MoleculeNet / Martins et al. 2012",
    },
    "tox21": {
        # Note: the plain tox21.csv was removed from the MoleculeNet bucket;
        # the gzipped version (also used by PyG's MoleculeNet loader) remains.
        "url": "https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/tox21.csv.gz",
        "filename": "tox21.csv",
        "smiles_col": "smiles",
        "label_cols": [
            "NR-AR", "NR-AR-LBD", "NR-AhR", "NR-Aromatase", "NR-ER", "NR-ER-LBD",
            "NR-PPAR-gamma", "SR-ARE", "SR-ATAD5", "SR-HSE", "SR-MMP", "SR-p53",
        ],
        "task_type": "classification",
        "source": "MoleculeNet / Tox21 challenge",
    },
    "esol": {
        "url": "https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/delaney-processed.csv",
        "filename": "delaney-processed.csv",
        "smiles_col": "smiles",
        "label_cols": ["measured log solubility in mols per litre"],
        "task_type": "regression",
        "source": "MoleculeNet / Delaney 2004",
    },
}


def download_dataset(name: str, data_dir: str | Path) -> Path:
    """Download a dataset CSV if it is not already on disk; return its path."""
    info = DATASETS[name]
    raw_dir = ensure_dir(Path(data_dir) / "raw")
    path = raw_dir / info["filename"]
    if path.exists():
        logger.info("%s already downloaded: %s", name, path)
        return path
    logger.info("Downloading %s from %s", name, info["url"])
    # S3 rejects the default "Python-urllib" user agent with a 403.
    req = urllib.request.Request(info["url"], headers={"User-Agent": "molgnn/0.1 (research)"})
    with urllib.request.urlopen(req) as resp:
        payload = resp.read()
    if info["url"].endswith(".gz"):  # some MoleculeNet files ship gzipped
        import gzip

        payload = gzip.decompress(payload)
    with open(path, "wb") as fh:
        fh.write(payload)
    return path


def load_clean_dataset(name: str, data_dir: str | Path) -> pd.DataFrame:
    """Download (if needed), parse, canonicalize and deduplicate a dataset.

    Returns the cleaned dataframe with the canonical SMILES column named
    exactly ``"smiles"`` plus one column per task.
    """
    if name not in DATASETS:
        raise KeyError(f"Unknown dataset '{name}'. Available: {sorted(DATASETS)}")
    info = DATASETS[name]
    path = download_dataset(name, data_dir)
    df = pd.read_csv(path)
    df = df.rename(columns={info["smiles_col"]: "smiles"})
    df, stats = clean_dataframe(df, "smiles", info["label_cols"], logger=logger)
    df.attrs.update(stats)
    return df


def get_dataset(
    name: str,
    cfg: dict[str, Any],
    seed: int = 0,
) -> dict[str, Any]:
    """Full data pipeline for one dataset and one seed.

    Steps: load/clean -> deterministic featurization (cached) -> split
    (scaffold / randomized scaffold / random) -> attach labels.

    Returns:
        Dict with ``graphs`` (list[Data] in cleaned-df row order), ``df``,
        ``splits`` (train/val/test index arrays), ``task_type``, ``num_tasks``,
        ``task_names`` and ``dataset`` name.
    """
    data_dir = cfg.get("data_dir", "data")
    df = load_clean_dataset(name, data_dir)

    cache_path = Path(data_dir) / "cache" / f"{name}_graphs.pkl"
    cache = featurize_with_cache(df["smiles"].tolist(), cache_path)
    # Safety net: if a molecule somehow failed featurization, drop those rows.
    df = df[df["smiles"].isin(cache.keys())].reset_index(drop=True)
    graphs = attach_labels(cache, df, "smiles", DATASETS[name]["label_cols"])

    split_cfg = cfg.get("split", {})
    split_type = split_cfg.get("type", "scaffold")
    train_frac = float(split_cfg.get("train_frac", 0.8))
    val_frac = float(split_cfg.get("val_frac", 0.1))
    if split_type == "random":
        splits = random_split_idx(len(df), train_frac, val_frac, seed=seed)
    elif split_type in ("scaffold", "randomized_scaffold"):
        splits = scaffold_split_idx(
            df["smiles"].tolist(), train_frac, val_frac,
            seed=seed, randomized=(split_type == "randomized_scaffold"),
        )
    else:
        raise ValueError(f"Unknown split type '{split_type}'")

    return {
        "graphs": graphs,
        "df": df,
        "splits": splits,
        "task_type": DATASETS[name]["task_type"],
        "num_tasks": len(DATASETS[name]["label_cols"]),
        "task_names": list(DATASETS[name]["label_cols"]),
        "dataset": name,
    }


def get_loaders(
    data: dict[str, Any],
    cfg: dict[str, Any],
    seed: int = 0,
    train_frac_override: float | None = None,
) -> dict[str, DataLoader]:
    """Build PyG DataLoaders for each split from a ``get_dataset`` result.

    Args:
        data: Output of ``get_dataset``.
        cfg: Config dict (``train`` section provides batch size / workers).
        seed: Shuffle seed for the training loader.
        train_frac_override: If set (e.g. 0.1 for low-data runs), subsample
            the training indices to this fraction (fresh seed per call).
    """
    train_cfg = cfg.get("train", {})
    batch_size = int(train_cfg.get("batch_size", 128))
    num_workers = int(train_cfg.get("num_workers", 0))

    splits = {k: v.copy() for k, v in data["splits"].items()}
    if train_frac_override is not None:
        splits["train"] = subsample_idx(splits["train"], train_frac_override, seed=seed)

    graphs = data["graphs"]
    return {
        "train": DataLoader(
            [graphs[i] for i in splits["train"]],
            batch_size=batch_size, shuffle=True, num_workers=num_workers,
            generator=torch.Generator().manual_seed(seed),
        ),
        "val": DataLoader(
            [graphs[i] for i in splits["val"]],
            batch_size=batch_size, shuffle=False, num_workers=num_workers,
        ),
        "test": DataLoader(
            [graphs[i] for i in splits["test"]],
            batch_size=batch_size, shuffle=False, num_workers=num_workers,
        ),
        "splits": splits,
    }

