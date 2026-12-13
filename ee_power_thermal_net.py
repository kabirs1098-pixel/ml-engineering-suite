"""
Project 1 — Electrical Engineering (Regression, Pure NumPy Neural Network)
==========================================================================
3-Phase Power Transformer Thermal & Power-Loss Predictor.

Why pure NumPy?
Every matrix multiply, bias addition, activation derivative, AdamW weight update,
and L2 weight-decay step is written explicitly so weights (W) and biases (b)
are 100% transparent and inspectable.

Physics-inspired domain model (IEEE C57.91 thermal model + copper/core losses):
  Inputs (8 features):
    0. load_current_pu      : Per-unit load current (0.15 .. 1.35 p.u.)
    1. ambient_temp_c       : Ambient temperature (-5 .. 48 °C)
    2. power_factor         : Load power factor (0.72 .. 0.99)
    3. thd_pct              : Total Harmonic Distortion (1.0 .. 14.0 %)
    4. cooling_fan_rpm_norm : Normalized cooling system speed (0.2 .. 1.0)
    5. oil_health_index     : Insulating oil dielectric/viscosity health (0.5 .. 1.0)
    6. voltage_pu           : Grid terminal voltage (0.92 .. 1.08 p.u.)
    7. duty_cycle_hours     : Sustained high-load hours (0.0 .. 12.0 h)

  Outputs (2 continuous targets):
    0. hotspot_temp_c       : Winding hot-spot temperature (°C)
    1. total_loss_kw        : Combined copper (I^2*R + harmonic eddy) & core loss (kW)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np

from common import (
    StandardScalerNP,
    ensure_artifacts_dir,
    inspect_numpy_weights,
    print_weight_summary,
    regression_metrics,
    save_json,
    set_seed,
    split_dataset,
)

FEATURE_NAMES = [
    "load_current_pu",
    "ambient_temp_c",
    "power_factor",
    "thd_pct",
    "cooling_fan_rpm_norm",
    "oil_health_index",
    "voltage_pu",
    "duty_cycle_hours",
]
TARGET_NAMES = ["hotspot_temp_c", "total_loss_kw"]


def generate_transformer_dataset(
    n_samples: int = 8000, seed: int = 42
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate realistic nonlinear 3-phase transformer thermal & loss data."""
    rng = np.random.default_rng(seed)

    load_i = rng.uniform(0.15, 1.35, n_samples)
    ambient = rng.uniform(-5.0, 48.0, n_samples)
    pf = rng.uniform(0.72, 0.99, n_samples)
    thd = rng.uniform(1.0, 14.0, n_samples)
    fan = rng.uniform(0.20, 1.00, n_samples)
    oil = rng.uniform(0.50, 1.00, n_samples)
    volt = rng.uniform(0.92, 1.08, n_samples)
    duty = rng.uniform(0.0, 12.0, n_samples)

    X = np.column_stack([load_i, ambient, pf, thd, fan, oil, volt, duty])

    # Electrical loss physics (scaled for a 25 MVA industrial substation transformer):
    # - No-load core loss scales roughly with V^2.1 (hysteresis + eddy current in core)
    core_loss_kw = 18.0 * (volt ** 2.1) * (1.0 + 0.008 * thd)

    # - Copper I^2*R loss increases with reactive current (1/pf) and harmonic eddy currents
    harmonic_factor = 1.0 + 0.0018 * (thd ** 1.75)
    reactive_penalty = 1.0 + 0.14 * ((1.0 / pf) - 1.0)
    copper_loss_kw = 95.0 * (load_i ** 2) * harmonic_factor * reactive_penalty

    # - Temperature-dependent copper resistance feedback & oil aging stray loss
    stray_loss_kw = 6.5 * (load_i ** 1.6) * (1.25 - 0.35 * oil)
    total_loss_kw = core_loss_kw + copper_loss_kw + stray_loss_kw

    # IEEE C57.91-inspired nonlinear thermal rise:
    # Top-oil rise ~ (total_loss / rated_loss)^0.8, mitigated by forced-air cooling & oil health
    cooling_eff = 0.62 + 0.48 * (fan ** 0.75) * (0.75 + 0.25 * oil)
    thermal_saturation = 1.0 - np.exp(-(duty + 1.2) / 3.2)
    top_oil_rise = 42.0 * ((total_loss_kw / 120.0) ** 0.82) / cooling_eff * (0.55 + 0.45 * thermal_saturation)
    winding_gradient = 21.0 * (load_i ** 1.65) * (1.0 + 0.012 * thd) / (0.8 + 0.25 * oil)

    hotspot_temp_c = ambient + top_oil_rise + winding_gradient

    # Add realistic sensor noise (thermocouple ±0.45°C, wattmeter ±0.6 kW)
    hotspot_temp_c += rng.normal(0.0, 0.45, n_samples)
    total_loss_kw += rng.normal(0.0, 0.60, n_samples)

    y = np.column_stack([hotspot_temp_c, total_loss_kw])
    return X, y


def silu(z: np.ndarray) -> np.ndarray:
    """Smooth SiLU (Swish) activation: z * sigmoid(z)."""
    sig = 1.0 / (1.0 + np.exp(-np.clip(z, -40.0, 40.0)))
    return z * sig


def silu_grad(z: np.ndarray) -> np.ndarray:
    """Analytical derivative of SiLU: sig(z) * (1 + z * (1 - sig(z)))."""
    sig = 1.0 / (1.0 + np.exp(-np.clip(z, -40.0, 40.0)))
    return sig * (1.0 + z * (1.0 - sig))


@dataclass
class NumpyMLPConfig:
    layer_dims: Tuple[int, ...] = (8, 96, 96, 48, 2)
    epochs: int = 260
    batch_size: int = 128
    lr_max: float = 3e-3
    lr_min: float = 1e-4
    weight_decay: float = 1e-4
    grad_clip_norm: float = 5.0
    patience: int = 35
    seed: int = 42


class NumpyPowerThermalMLP:
    """
    Pure NumPy Multi-Layer Perceptron with:
    - He/Kaiming normal initialization for hidden weights, Xavier for output weights
    - Zero-initialized biases (preventing initial symmetry bias)
    - SiLU smooth nonlinearities (no dead ReLU neurons!)
    - Decoupled AdamW optimizer + Cosine Annealing LR schedule + Gradient Clipping
    """

    def __init__(self, layer_dims: Tuple[int, ...], seed: int = 42) -> None:
        self.layer_dims = layer_dims
        self.num_layers = len(layer_dims) - 1
        self.params: Dict[str, np.ndarray] = {}
        self._init_weights(seed)

        # AdamW first & second moment buffers
        self.m: Dict[str, np.ndarray] = {k: np.zeros_like(v) for k, v in self.params.items()}
        self.v: Dict[str, np.ndarray] = {k: np.zeros_like(v) for k, v in self.params.items()}
        self.step_count: int = 0

    def _init_weights(self, seed: int) -> None:
        rng = np.random.default_rng(seed)
        for i in range(self.num_layers):
            fan_in, fan_out = self.layer_dims[i], self.layer_dims[i + 1]
            if i < self.num_layers - 1:
                # He/Kaiming initialization tailored for SiLU/ReLU hidden layers
                std = np.sqrt(2.0 / fan_in)
            else:
                # Xavier/Glorot initialization for linear regression output layer
                std = np.sqrt(2.0 / (fan_in + fan_out))
            self.params[f"W{i + 1}"] = rng.normal(0.0, std, size=(fan_in, fan_out))
            self.params[f"b{i + 1}"] = np.zeros((1, fan_out), dtype=np.float64)

    def forward(self, X: np.ndarray) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
        cache: Dict[str, np.ndarray] = {"A0": X}
        A = X
        for i in range(1, self.num_layers + 1):
            W = self.params[f"W{i}"]
            b = self.params[f"b{i}"]
            Z = A @ W + b
            cache[f"Z{i}"] = Z
            if i < self.num_layers:
                A = silu(Z)
            else:
                A = Z  # Linear output for continuous regression
            cache[f"A{i}"] = A
        return A, cache

    def predict(self, X: np.ndarray) -> np.ndarray:
        preds, _ = self.forward(X)
        return preds

    def backward(
        self, y_true: np.ndarray, cache: Dict[str, np.ndarray]
    ) -> Tuple[float, Dict[str, np.ndarray]]:
        """Compute Huber-like / MSE loss and exact analytical gradients for every W and b."""
        batch_size = y_true.shape[0]
        y_pred = cache[f"A{self.num_layers}"]
        diff = y_pred - y_true
        loss = float(np.mean(diff**2))

        grads: Dict[str, np.ndarray] = {}
        dA = (2.0 / (batch_size * y_true.shape[1])) * diff

        for i in range(self.num_layers, 0, -1):
            if i < self.num_layers:
                dZ = dA * silu_grad(cache[f"Z{i}"])
            else:
                dZ = dA
            A_prev = cache[f"A{i - 1}"]
            grads[f"W{i}"] = A_prev.T @ dZ
            grads[f"b{i}"] = np.sum(dZ, axis=0, keepdims=True)
            dA = dZ @ self.params[f"W{i}"].T

        return loss, grads

    def adamw_step(
        self,
        grads: Dict[str, np.ndarray],
        lr: float,
        weight_decay: float,
        grad_clip_norm: float,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
    ) -> None:
        """Global-norm gradient clipping + decoupled AdamW weight update."""
        total_norm = np.sqrt(sum(float(np.sum(g**2)) for g in grads.values()))
        if total_norm > grad_clip_norm:
            scale = grad_clip_norm / (total_norm + 1e-12)
            for k in grads:
                grads[k] *= scale

        self.step_count += 1
        bc1 = 1.0 - beta1**self.step_count
        bc2 = 1.0 - beta2**self.step_count

        for name, param in self.params.items():
            g = grads[name]
            self.m[name] = beta1 * self.m[name] + (1.0 - beta1) * g
            self.v[name] = beta2 * self.v[name] + (1.0 - beta2) * (g**2)
            m_hat = self.m[name] / bc1
            v_hat = self.v[name] / bc2

            # Decoupled weight decay applied ONLY to weights W, never biases b
            if name.startswith("W"):
                param -= lr * weight_decay * param
            param -= lr * m_hat / (np.sqrt(v_hat) + eps)

    def copy_params(self) -> Dict[str, np.ndarray]:
        return {k: v.copy() for k, v in self.params.items()}

    def load_params(self, state: Dict[str, np.ndarray]) -> None:
        self.params = {k: v.copy() for k, v in state.items()}


def train_power_thermal_model(
    cfg: NumpyMLPConfig = NumpyMLPConfig(), verbose: bool = True
) -> Dict:
    set_seed(cfg.seed)
    X, y = generate_transformer_dataset(n_samples=8000, seed=cfg.seed)
    (X_train, y_train), (X_val, y_val), (X_test, y_test) = split_dataset(
        X, y, train_ratio=0.70, val_ratio=0.15, seed=cfg.seed
    )

    x_scaler = StandardScalerNP().fit(X_train)
    y_scaler = StandardScalerNP().fit(y_train)

    X_train_s = x_scaler.transform(X_train)
    y_train_s = y_scaler.transform(y_train)
    X_val_s = x_scaler.transform(X_val)
    y_val_s = y_scaler.transform(y_val)
    X_test_s = x_scaler.transform(X_test)

    model = NumpyPowerThermalMLP(cfg.layer_dims, seed=cfg.seed)
    rng = np.random.default_rng(cfg.seed)

    best_val_loss = float("inf")
    best_params = model.copy_params()
    best_epoch = 0
    no_improve = 0
    n_train = len(X_train_s)

    for epoch in range(1, cfg.epochs + 1):
        # Cosine annealing learning rate
        progress = (epoch - 1) / max(cfg.epochs - 1, 1)
        lr = cfg.lr_min + 0.5 * (cfg.lr_max - cfg.lr_min) * (1.0 + np.cos(np.pi * progress))

        perm = rng.permutation(n_train)
        train_losses: List[float] = []
        for start in range(0, n_train, cfg.batch_size):
            idx = perm[start : start + cfg.batch_size]
            _, cache = model.forward(X_train_s[idx])
            loss, grads = model.backward(y_train_s[idx], cache)
            model.adamw_step(grads, lr=lr, weight_decay=cfg.weight_decay, grad_clip_norm=cfg.grad_clip_norm)
            train_losses.append(loss)

        val_pred_s = model.predict(X_val_s)
        val_loss = float(np.mean((val_pred_s - y_val_s) ** 2))

        if val_loss < best_val_loss - 1e-6:
            best_val_loss = val_loss
            best_params = model.copy_params()
            best_epoch = epoch
            no_improve = 0
        else:
            no_improve += 1

        if verbose and (epoch == 1 or epoch % 50 == 0 or epoch == cfg.epochs):
            print(
                f"[EE Thermal MLP] Epoch {epoch:3d}/{cfg.epochs} | "
                f"lr={lr:.5f} | train_mse={np.mean(train_losses):.5f} | val_mse={val_loss:.5f}"
            )

        if no_improve >= cfg.patience:
            if verbose:
                print(f"[EE Thermal MLP] Early stopping at epoch {epoch} (best epoch {best_epoch}).")
            break

    # Restore best weights & biases
    model.load_params(best_params)

    # Evaluate on held-out test split in physical units (°C and kW)
    test_pred_s = model.predict(X_test_s)
    test_pred = y_scaler.inverse_transform(test_pred_s)
    metrics = regression_metrics(y_test, test_pred, TARGET_NAMES)
    weight_report = inspect_numpy_weights(model.params)

    # Save weights, biases, and scalers
    artifacts_dir = ensure_artifacts_dir()
    npz_path = artifacts_dir / "ee_power_thermal_weights.npz"
    np.savez(npz_path, **model.params)

    summary = {
        "project": "EE Power Transformer Thermal & Loss Predictor (Pure NumPy MLP)",
        "architecture": list(cfg.layer_dims),
        "activation": "SiLU",
        "optimizer": "AdamW + CosineAnnealing + GradClip",
        "best_epoch": best_epoch,
        "best_val_mse_scaled": round(best_val_loss, 6),
        "test_metrics": metrics,
        "x_scaler": x_scaler.to_dict(),
        "y_scaler": y_scaler.to_dict(),
        "weight_bias_diagnostics": weight_report,
        "weights_file": str(npz_path.name),
    }
    save_json(summary, "ee_power_thermal_summary.json")

    if verbose:
        print(f"\n[EE Thermal MLP] Held-Out Test Metrics (n={len(y_test)}):")
        print(f"  Overall R2: {metrics['overall_r2']:.5f}")
        for tname, tstats in metrics["per_target"].items():
            print(
                f"  - {tname:<16}: R2={tstats['r2']:.5f}, "
                f"RMSE={tstats['rmse']:.3f}, MAE={tstats['mae']:.3f}, MAPE={tstats['mape_pct']:.2f}%"
            )
        print_weight_summary("EE Power Thermal MLP (NumPy)", weight_report)

    return summary


if __name__ == "__main__":
    train_power_thermal_model(verbose=True)
