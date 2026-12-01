"""Training and evaluation loops for GIN/GINE models.

Supports single-task classification (BCE), multi-task classification with a
MASKED BCE (Tox21 labels contain NaN), and regression (MSE). Model selection
uses only the validation split; the test split is evaluated exactly once per
run, with the best-validation checkpoint.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from tqdm import tqdm

from .data.datasets import get_dataset, get_loaders
from .data.featurize import ATOM_DIM, BOND_DIM
from .metrics import classification_metrics, multitask_metrics, regression_metrics
from .models.gin import GIN
from .models.gine import GINE
from .utils import ensure_dir, get_device, save_json, set_seed, setup_logger


def make_loss_fn(task_type: str, class_weight: torch.Tensor | None = None):
    """Loss selector. Multi-task NaN labels are handled by masking in the loss.

    Returns a callable ``loss_fn(logits, y) -> scalar loss``.
    """
    if task_type == "classification":
        bce = nn.BCEWithLogitsLoss(reduction="none", pos_weight=class_weight)

        def masked_bce(logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            if y.dim() == 1 and logits.dim() == 2:
                y = y.unsqueeze(1)  # single-task: [B] -> [B, 1]
            mask = ~torch.isnan(y)
            y_safe = torch.nan_to_num(y, nan=0.0)  # avoid NaN * 0 = NaN
            loss = bce(logits, y_safe) * mask
            return loss.sum() / mask.sum().clamp(min=1)

        return masked_bce

    mse = nn.MSELoss(reduction="none")

    def masked_mse(logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        if y.dim() == 1 and logits.dim() == 2:
            y = y.unsqueeze(1)
        mask = ~torch.isnan(y)
        y_safe = torch.nan_to_num(y, nan=0.0)
        loss = mse(logits, y_safe) * mask
        return loss.sum() / mask.sum().clamp(min=1)

    return masked_mse


def build_model(cfg: dict[str, Any], num_tasks: int) -> torch.nn.Module:
    """Instantiate GIN or GINE from the config's model section."""
    m = cfg["model"]
    common = dict(
        in_dim=ATOM_DIM,
        hidden_dim=int(m.get("hidden", 300)),
        num_layers=int(m.get("num_layers", 5)),
        mlp_layers=int(m.get("mlp_layers", 2)),
        train_eps=bool(m.get("train_eps", False)),
        aggr=m.get("aggr", "add"),
        readout_aggr=m.get("readout_aggr", "add"),
        dropout=float(m.get("dropout", 0.5)),
        num_tasks=num_tasks,
    )
    if m.get("architecture", "gin") == "gine":
        return GINE(bond_dim=BOND_DIM, **common)
    return GIN(**common)


def _apply_pretraining(model: torch.nn.Module, cfg: dict[str, Any], device: torch.device) -> None:
    """Load pretrained encoder weights if the config enables fine-tuning."""
    pre = cfg.get("pretrain", {})
    if not pre.get("enabled") or not pre.get("checkpoint"):
        return
    ckpt = torch.load(pre["checkpoint"], map_location=device)
    state = ckpt.get("encoder_state_dict", ckpt)
    missing, unexpected = model.load_state_dict(state, strict=False)
    print(f"Loaded pretrained encoder from {pre['checkpoint']} "
          f"({len(missing)} head params kept random, {len(unexpected)} unexpected)")


def train_one_epoch(model, loader, optimizer, loss_fn, device) -> float:
    """One pass over the training set; returns mean batch loss."""
    model.train()
    total, n = 0.0, 0
    for batch in loader:
        batch = batch.to(device)
        optimizer.zero_grad()
        logits = model(batch)
        loss = loss_fn(logits, batch.y)
        loss.backward()
        optimizer.step()
        total += float(loss.item())
        n += 1
    return total / max(n, 1)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    """Numerically stable sigmoid (clips extreme logits to avoid overflow)."""
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


@torch.no_grad()
def evaluate(model, loader, device, task_type: str, num_tasks: int) -> dict[str, float]:
    """Loss + task metrics on one loader (no gradient, model in eval mode)."""
    model.eval()
    logits_all, y_all, total, n = [], [], 0.0, 0
    loss_fn = make_loss_fn(task_type)
    for batch in loader:
        batch = batch.to(device)
        logits = model(batch)
        total += float(loss_fn(logits, batch.y).item())
        n += 1
        logits_all.append(logits.cpu().numpy())
        y_all.append(batch.y.cpu().numpy())
    logits_all = np.concatenate(logits_all)
    y_all = np.concatenate(y_all)
    if num_tasks == 1 and y_all.ndim == 1:
        y_all = y_all.reshape(-1, 1)  # single-task batches give y of shape [B]

    out: dict[str, float] = {"loss": total / max(n, 1)}
    if num_tasks == 1:
        y_t = y_all[:, 0]
        if task_type == "classification":
            out.update(classification_metrics(y_t, _sigmoid(logits_all[:, 0])))
        else:
            out.update(regression_metrics(y_t, logits_all[:, 0]))
    else:
        if task_type == "classification":
            mt = multitask_metrics(y_all, _sigmoid(logits_all), "classification")
            out.update({"roc_auc": mt["mean_roc_auc"], "pr_auc": mt["mean_pr_auc"]})
        else:
            mt = multitask_metrics(y_all, logits_all, "regression")
            out.update({"rmse": mt["mean_rmse"], "mae": mt["mean_mae"]})
    return out


def fit(model, train_loader, val_loader, cfg, device, task_type, run_name, logger) -> dict[str, Any]:
    """Train with early stopping on the validation metric; restore best weights.

    The test set is never touched here. Returns history + best validation score.
    """
    t = cfg["train"]
    loss_fn = make_loss_fn(task_type)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(t.get("lr", 1e-3)),
                                 weight_decay=float(t.get("weight_decay", 0.0)))
    metric = t.get("metric", "roc_auc" if task_type == "classification" else "rmse")
    maximize = metric not in ("rmse", "mae", "loss")
    patience = int(t.get("patience", 20))

    best_score = -np.inf if maximize else np.inf
    best_state, best_epoch, bad_epochs = None, 0, 0
    history: list[dict[str, float]] = []
    ckpt_dir = ensure_dir(cfg.get("output", {}).get("checkpoint_dir", "checkpoints"))
    ckpt_path = ckpt_dir / f"{run_name}.pt"

    for epoch in range(1, int(t.get("epochs", 100)) + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, loss_fn, device)
        val = evaluate(model, val_loader, device, task_type, num_tasks=_num_tasks(model))
        history.append({"epoch": epoch, "train_loss": train_loss, **{f"val_{k}": v for k, v in val.items()}})

        score = val[metric]
        improved = (score > best_score) if maximize else (score < best_score)
        if improved:
            best_score, best_epoch, bad_epochs = score, epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            torch.save({"model_state_dict": best_state, "epoch": epoch, "val_metric": metric,
                        "val_score": score, "config": cfg}, ckpt_path)
        else:
            bad_epochs += 1
        if epoch % 10 == 0 or epoch == 1:
            logger.info("epoch %d | train_loss %.4f | val %s %.4f%s", epoch, train_loss,
                        metric, score, " *best" if improved else "")
        if bad_epochs >= patience:
            logger.info("early stopping at epoch %d (best epoch %d)", epoch, best_epoch)
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    final_val = best_score if best_state is not None else float("nan")  # metric was never finite
    return {"history": history, "best_epoch": best_epoch, "best_val": final_val, "checkpoint": str(ckpt_path)}


def _num_tasks(model: torch.nn.Module) -> int:
    """Infer number of output tasks from the model's final linear layer."""
    final = [m for m in model.modules() if isinstance(m, nn.Linear)][-1]
    return final.out_features


def run_experiment(cfg: dict[str, Any], seed: int, logger=None,
                   train_frac_override: float | None = None, tag: str = "run") -> dict[str, Any]:
    """End-to-end single run: data -> split -> model -> fit -> test metrics.

    Shared by run_gnn.py, run_ablations.py and run_lowdata.py so all
    experiments use identical data handling. Returns a result row dict.
    """
    logger = logger or setup_logger("molgnn")
    set_seed(seed)
    device = get_device()

    data = get_dataset(cfg["dataset"], cfg, seed=seed)
    loaders = get_loaders(data, cfg, seed=seed, train_frac_override=train_frac_override)
    model = build_model(cfg, data["num_tasks"]).to(device)
    _apply_pretraining(model, cfg, device)

    run_name = f"{tag}_{cfg['dataset']}_seed{seed}"
    result = fit(model, loaders["train"], loaders["val"], cfg, device,
                 data["task_type"], run_name, logger)

    test_metrics = evaluate(model, loaders["test"], device, data["task_type"], data["num_tasks"])
    out_dir = ensure_dir(cfg.get("output", {}).get("results_dir", "results"))
    save_json({**result, "test": test_metrics, "seed": seed, "dataset": cfg["dataset"],
               "config": cfg}, out_dir / "runs" / f"{run_name}.json")

    return {
        "dataset": cfg["dataset"], "seed": seed, "tag": tag,
        "n_train": int(len(loaders["splits"]["train"])),
        "n_val": int(len(loaders["splits"]["val"])),
        "n_test": int(len(loaders["splits"]["test"])),
        "best_epoch": result["best_epoch"], "best_val": result["best_val"],
        "split": cfg.get("split", {}).get("type", "scaffold"),
        "architecture": cfg.get("model", {}).get("architecture", "gin"),
        **{f"test_{k}": v for k, v in test_metrics.items()},
    }
