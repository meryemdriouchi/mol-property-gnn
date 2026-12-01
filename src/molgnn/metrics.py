"""Evaluation metrics for molecular property prediction.

Classification: ROC-AUC and PR-AUC (average precision). PR-AUC is reported
because BBBP/Tox21 are imbalanced and ROC-AUC alone can look flattering.
Regression: RMSE and MAE. Tox21 multi-task scores are the mean over tasks
that have both classes present in the evaluated split (paper convention).
"""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    mean_absolute_error,
    mean_squared_error,
    roc_auc_score,
)


def roc_auc(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """ROC-AUC; returns NaN when only one class is present (undefined)."""
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(roc_auc_score(y_true, y_prob))


def pr_auc(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """PR-AUC (average precision); NaN when only one class is present."""
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(average_precision_score(y_true, y_prob))


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Root mean squared error."""
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean absolute error."""
    return float(mean_absolute_error(y_true, y_pred))


def classification_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> dict[str, float]:
    """Single-task classification metrics dict."""
    return {"roc_auc": roc_auc(y_true, y_prob), "pr_auc": pr_auc(y_true, y_prob)}


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Single-task regression metrics dict."""
    return {"rmse": rmse(y_true, y_pred), "mae": mae(y_true, y_pred)}


def multitask_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    task_type: str = "classification",
) -> dict[str, Any]:
    """Multi-task metrics (Tox21): mean over tasks with both classes present.

    Rows with NaN labels are ignored per task (masked evaluation). For
    regression each task is summarized with RMSE/MAE over its non-NaN rows.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.asarray(y_prob, dtype=float)
    n_tasks = y_true.shape[1]
    per_task: list[dict[str, float]] = []
    for t in range(n_tasks):
        mask = ~np.isnan(y_true[:, t])
        yt, yp = y_true[mask, t], y_prob[mask, t]
        if yt.size == 0:
            per_task.append({"roc_auc": np.nan, "pr_auc": np.nan})
            continue
        if task_type == "classification":
            per_task.append(classification_metrics(yt, yp))
        else:
            per_task.append(regression_metrics(yt, yp))

    out: dict[str, Any] = {"per_task": per_task}
    keys = ["roc_auc", "pr_auc"] if task_type == "classification" else ["rmse", "mae"]
    for k in keys:
        vals = [t[k] for t in per_task]
        out[f"mean_{k}"] = float(np.nanmean(vals)) if not all(np.isnan(vals)) else float("nan")
    out["n_valid_tasks"] = int(sum(1 for t in per_task if not np.isnan(t[keys[0]])))
    return out
