"""molgnn: GIN models and data tools for molecular property prediction."""

import os

# macOS workaround: when torch and xgboost load separate OpenMP runtimes into
# the same process, the first xgboost fit after torch segfaults (SIGSEGV).
# Whichever OpenMP loads FIRST wins, so we import xgboost before any torch
# import can happen (this package init runs before all submodules), and keep
# KMP_DUPLICATE_LIB_OK as a belt-and-braces measure for sklearn's runtime.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
try:  # xgboost is an optional-but-default dependency; skip silently if absent
    import xgboost  # noqa: F401
except ImportError:  # pragma: no cover
    pass

__version__ = "0.1.0"
