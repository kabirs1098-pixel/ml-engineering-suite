"""
Shared utilities for the ML Engineering Suite:
- Deterministic seeding across Python, NumPy, and PyTorch
- Standardization (fit on train only to prevent data leakage)
- Classification & regression evaluation metrics
- Weight & bias health diagnostics (mean, std, min/max, L2 norm, spectral norm)
- Artifact saving/loading helpers
"""

from __future__ import annotations

import json
import os
import random
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn


ARTIFACTS_DIR = Path(__file__).resolve().parent / "artifacts"


def ensure_artifacts_dir() -> Path:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    return ARTIFACTS_DIR


def set_seed(seed: int = 42) -> None:
    """Set deterministic random seeds for reproducible training and testing."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(False)


class StandardScalerNP:
    """Zero-mean, unit-variance feature/target scaler (fit strictly on training data)."""

    def __init__(self) -> None:
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None

    def fit(self, x: np.ndarray) -> "StandardScalerNP":
        self.mean_ = x.mean(axis=0, keepdims=True)
        self.std_ = x.std(axis=0, keepdims=True)
        self.std_ = np.where(self.std_ < 1e-8, 1.0, self.std_)
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        assert self.mean_ is not None and self.std_ is not None, "Call fit() first."
        return (x - self.mean_) / self.std_

    def fit_transform(self, x: np.ndarray) -> np.ndarray:
        return self.fit(x).transform(x)

    def inverse_transform(self, x_scaled: np.ndarray) -> np.ndarray:
        assert self.mean_ is not None and self.std_ is not None, "Call fit() first."
        return x_scaled * self.std_ + self.mean_

    def to_dict(self) -> Dict[str, List[float]]:
        assert self.mean_ is not None and self.std_ is not None
        return {
            "mean": self.mean_.squeeze(0).tolist(),
            "std": self.std_.squeeze(0).tolist(),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, List[float]]) -> "StandardScalerNP":
        scaler = cls()
        scaler.mean_ = np.array(data["mean"], dtype=np.float64)[None, :]
        scaler.std_ = np.array(data["std"], dtype=np.float64)[None, :]
        return scaler


def split_dataset(
    X: np.ndarray,
    *targets: np.ndarray,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> Tuple[Tuple[np.ndarray, ...], Tuple[np.ndarray, ...], Tuple[np.ndarray, ...]]:
    """Randomly split X and any number of aligned target arrays into train/val/test."""
    rng = np.random.default_rng(seed)
    n = len(X)
    idx = rng.permutation(n)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)

    train_idx = idx[:n_train]
    val_idx = idx[n_train : n_train + n_val]
    test_idx = idx[n_train + n_val :]

    train_split = (X[train_idx],) + tuple(t[train_idx] for t in targets)
    val_split = (X[val_idx],) + tuple(t[val_idx] for t in targets)
    test_split = (X[test_idx],) + tuple(t[test_idx] for t in targets)
    return train_split, val_split, test_split


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray, names: List[str]) -> Dict[str, Any]:
    """Compute per-target and overall R2, RMSE, MAE, and MAPE."""
    y_true = np.atleast_2d(y_true)
    y_pred = np.atleast_2d(y_pred)
    if y_true.shape[0] == 1 and len(names) == 1:
        y_true = y_true.T
        y_pred = y_pred.T

    per_target: Dict[str, Dict[str, float]] = {}
    r2_list, rmse_list, mae_list = [], [], []
    for i, name in enumerate(names):
        yt = y_true[:, i]
        yp = y_pred[:, i]
        err = yt - yp
        mse = float(np.mean(err**2))
        rmse = float(np.sqrt(mse))
        mae = float(np.mean(np.abs(err)))
        ss_res = float(np.sum(err**2))
        ss_tot = float(np.sum((yt - np.mean(yt)) ** 2)) + 1e-12
        r2 = float(1.0 - ss_res / ss_tot)
        mape = float(np.mean(np.abs(err) / (np.abs(yt) + 1e-6)) * 100.0)
        per_target[name] = {
            "r2": round(r2, 5),
            "rmse": round(rmse, 4),
            "mae": round(mae, 4),
            "mape_pct": round(mape, 3),
        }
        r2_list.append(r2)
        rmse_list.append(rmse)
        mae_list.append(mae)

    return {
        "overall_r2": round(float(np.mean(r2_list)), 5),
        "overall_rmse": round(float(np.mean(rmse_list)), 4),
        "overall_mae": round(float(np.mean(mae_list)), 4),
        "per_target": per_target,
    }


def classification_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, class_names: List[str]
) -> Dict[str, Any]:
    """Compute accuracy, macro precision/recall/F1, per-class F1, and confusion matrix."""
    num_classes = len(class_names)
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for t, p in zip(y_true.astype(int), y_pred.astype(int)):
        cm[t, p] += 1

    accuracy = float(np.trace(cm) / max(np.sum(cm), 1))
    per_class: Dict[str, Dict[str, float]] = {}
    f1s, precs, recs = [], [], []

    for c, name in enumerate(class_names):
        tp = float(cm[c, c])
        fp = float(cm[:, c].sum() - tp)
        fn = float(cm[c, :].sum() - tp)
        prec = tp / (tp + fp + 1e-12)
        rec = tp / (tp + fn + 1e-12)
        f1 = 2.0 * prec * rec / (prec + rec + 1e-12)
        per_class[name] = {
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "support": int(cm[c, :].sum()),
        }
        precs.append(prec)
        recs.append(rec)
        f1s.append(f1)

    return {
        "accuracy": round(accuracy, 5),
        "macro_precision": round(float(np.mean(precs)), 5),
        "macro_recall": round(float(np.mean(recs)), 5),
        "macro_f1": round(float(np.mean(f1s)), 5),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
    }


def inspect_numpy_weights(params: Dict[str, np.ndarray]) -> Dict[str, Dict[str, Any]]:
    """Summarize learned weights & biases for a NumPy model."""
    report: Dict[str, Dict[str, Any]] = {}
    for name, arr in params.items():
        finite = bool(np.all(np.isfinite(arr)))
        entry: Dict[str, Any] = {
            "shape": list(arr.shape),
            "count": int(arr.size),
            "finite": finite,
            "mean": round(float(np.mean(arr)), 5),
            "std": round(float(np.std(arr)), 5),
            "min": round(float(np.min(arr)), 5),
            "max": round(float(np.max(arr)), 5),
            "l2_norm": round(float(np.linalg.norm(arr)), 5),
            "near_zero_pct": round(float(np.mean(np.abs(arr) < 1e-4) * 100.0), 2),
        }
        if arr.ndim == 2:
            # Largest singular value (spectral norm) measures Lipschitz stability
            entry["spectral_norm"] = round(float(np.linalg.norm(arr, ord=2)), 5)
        report[name] = entry
    return report


def inspect_torch_weights(model: nn.Module) -> Dict[str, Dict[str, Any]]:
    """Summarize learned weights & biases for every parameter tensor in a PyTorch model."""
    params = {
        name: param.detach().cpu().numpy()
        for name, param in model.named_parameters()
    }
    return inspect_numpy_weights(params)


def save_json(data: Dict[str, Any], filename: str) -> Path:
    path = ensure_artifacts_dir() / filename
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    return path


def print_weight_summary(title: str, report: Dict[str, Dict[str, Any]]) -> None:
    print(f"\n--- Weight & Bias Diagnostics: {title} ---")
    header = f"{'Parameter':<28} {'Shape':<14} {'Mean':>9} {'Std':>9} {'L2 Norm':>9} {'SpecNorm':>9}"
    print(header)
    print("-" * len(header))
    for name, stats in report.items():
        spec = f"{stats['spectral_norm']:.4f}" if "spectral_norm" in stats else "-"
        print(
            f"{name:<28} {str(stats['shape']):<14} "
            f"{stats['mean']:>9.4f} {stats['std']:>9.4f} "
            f"{stats['l2_norm']:>9.4f} {spec:>9}"
        )
