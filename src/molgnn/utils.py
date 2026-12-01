"""Shared utilities: seeding, device selection, config loading, result logging.

Every script in this project builds on these helpers so that runs are
reproducible and results are logged in a uniform way.
"""

from __future__ import annotations

import json
import logging
import random
import sys
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
import yaml

# Repository root = two levels above this file (src/molgnn/utils.py -> repo root).
REPO_ROOT = Path(__file__).resolve().parents[2]


def set_seed(seed: int, deterministic: bool = False) -> None:
    """Seed python, numpy and torch for reproducibility.

    Args:
        seed: Integer seed.
        deterministic: If True, also ask CUDA/cuDNN for deterministic behaviour.
            This can slow training down and is off by default; even with the
            same seed, tiny numerical differences between runs are normal on
            GPU, which is why reported numbers average over several seeds.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def get_device() -> torch.device:
    """Return the best available device: CUDA, then Apple MPS, then CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available() and torch.backends.mps.is_built():
        return torch.device("mps")
    return torch.device("cpu")


def ensure_dir(path: str | Path) -> Path:
    """Create a directory (and parents) if it does not exist; return it as a Path."""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def load_config(path: str | Path) -> dict[str, Any]:
    """Load a YAML config file into a nested dict."""
    with open(path, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    if not isinstance(cfg, dict):
        raise ValueError(f"Config file {path} did not contain a YAML mapping.")
    return cfg


def _deep_update(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge ``override`` into ``base`` (returns a new dict)."""
    out = dict(base)
    for key, val in override.items():
        if isinstance(val, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_update(out[key], val)
        else:
            out[key] = val
    return out


def parse_overrides(pairs: Iterable[str]) -> dict[str, Any]:
    """Turn command-line overrides like ``train.lr 0.0005`` into a nested dict.

    Values are parsed as YAML scalars so ``0.0005`` becomes a float, ``5`` an
    int, ``true`` a bool, and anything else stays a string.
    """
    override: dict[str, Any] = {}
    for pair in pairs:
        if "=" in pair:
            key, _, raw = pair.partition("=")
        else:
            bits = pair.split(None, 1)
            if len(bits) != 2:
                raise ValueError(
                    f"Override '{pair}' is not in 'dotted.key value' or 'dotted.key=value' form."
                )
            key, raw = bits
        value = yaml.safe_load(raw)
        node = override
        parts = key.strip().split(".")
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = value
    return override


def with_overrides(cfg: dict[str, Any], pairs: Iterable[str]) -> dict[str, Any]:
    """Return cfg merged with dotted-key command-line overrides."""
    return _deep_update(cfg, parse_overrides(pairs))


def setup_logger(name: str, log_file: str | Path | None = None) -> logging.Logger:
    """Create a logger that writes INFO-level messages to stdout (and optionally a file)."""
    logger = logging.getLogger(name)
    if logger.handlers:  # avoid duplicate handlers when called twice
        return logger
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s", "%H:%M:%S")
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(sh)
    if log_file is not None:
        ensure_dir(Path(log_file).parent)
        fh = logging.FileHandler(log_file)
        fh.setFormatter(fmt)
        logger.addHandler(fh)
    logger.propagate = False
    return logger


def save_json(obj: Any, path: str | Path) -> None:
    """Save an object as pretty-printed JSON (numpy/torch values converted)."""
    def default(o: Any) -> Any:
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, (np.ndarray,)):
            return o.tolist()
        if isinstance(o, (torch.Tensor,)):
            return o.detach().cpu().tolist()
        if isinstance(o, Path):
            return str(o)
        return str(o)

    ensure_dir(Path(path).parent)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, default=default)


def append_result_row(csv_path: str | Path, row: dict[str, Any]) -> None:
    """Append one result row to a CSV file, creating it with a header if new."""
    import pandas as pd  # local import so utils stays light for tests

    ensure_dir(Path(csv_path).parent)
    df = pd.DataFrame([row])
    header = not Path(csv_path).exists()
    df.to_csv(csv_path, mode="a", header=header, index=False)


def count_parameters(model: torch.nn.Module) -> int:
    """Number of trainable parameters in a torch module."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
