"""Metric and masked-loss tests."""

import numpy as np
import torch

from molgnn.metrics import (
    classification_metrics,
    mae,
    multitask_metrics,
    rmse,
    roc_auc,
)
from molgnn.train import make_loss_fn


def test_rmse_known_value():
    assert rmse(np.array([0.0, 1.0]), np.array([0.0, 2.0])) == np.sqrt(0.5)
    assert mae(np.array([0.0, 1.0]), np.array([0.0, 2.0])) == 0.5


def test_roc_auc_perfect_and_single_class():
    assert roc_auc(np.array([0, 0, 1, 1]), np.array([0.1, 0.2, 0.8, 0.9])) == 1.0
    assert np.isnan(roc_auc(np.array([1, 1, 1]), np.array([0.1, 0.2, 0.9])))


def test_classification_metrics_keys():
    m = classification_metrics(np.array([0, 1, 0, 1]), np.array([0.1, 0.9, 0.2, 0.8]))
    assert set(m) == {"roc_auc", "pr_auc"}


def test_masked_bce_ignores_nan_labels():
    """A NaN label must contribute exactly nothing to the loss."""
    loss_fn = make_loss_fn("classification")
    logits = torch.tensor([[10.0, -10.0]])
    y = torch.tensor([[1.0, float("nan")]])
    loss = loss_fn(logits, y)
    # Manual reference: BCE on the first element only.
    ref = torch.nn.functional.binary_cross_entropy_with_logits(
        torch.tensor([10.0]), torch.tensor([1.0]))
    assert abs(float(loss) - float(ref)) < 1e-6


def test_masked_bce_all_nan_is_finite():
    loss_fn = make_loss_fn("classification")
    logits = torch.tensor([[1.0, 2.0]])
    y = torch.tensor([[float("nan"), float("nan")]])
    assert torch.isfinite(loss_fn(logits, y))


def test_mse_loss_masked():
    loss_fn = make_loss_fn("regression")
    logits = torch.tensor([[1.0, 100.0]])
    y = torch.tensor([[1.0, float("nan")]])
    assert float(loss_fn(logits, y)) == 0.0


def test_multitask_metrics_skips_single_class_tasks():
    """Tasks with one class in y_true are excluded from the mean."""
    y = np.array([[0, 1], [0, 1], [1, 1], [1, 1]], dtype=float)  # task 0: both classes; task 1: only 1s
    p = np.array([[0.1, 0.5], [0.2, 0.6], [0.8, 0.5], [0.9, 0.6]])
    out = multitask_metrics(y, p, "classification")
    assert out["mean_roc_auc"] == 1.0  # only task 0 counted
    assert out["n_valid_tasks"] == 1


def test_multitask_metrics_ignores_nan_rows():
    y = np.array([[0.0, np.nan], [1.0, 1.0], [0.0, 0.0], [1.0, np.nan]])
    p = np.array([[0.1, 0.5], [0.9, 0.8], [0.2, 0.3], [0.85, 0.4]])
    out = multitask_metrics(y, p, "classification")
    assert out["n_valid_tasks"] == 2
    assert out["mean_roc_auc"] == 1.0
