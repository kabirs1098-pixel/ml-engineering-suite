"""
Project 2 — Electrical Engineering (Multi-Class Classification, PyTorch ResNet-MLP)
===================================================================================
3-Phase Power System Protection Fault Classifier.

In electrical power substations, digital protective relays monitor 3-phase voltages,
currents, symmetrical components, frequency, and harmonics to classify faults in
milliseconds and trip the right circuit breakers.

Features (12 electrical measurements):
  0..2 : Va, Vb, Vc          (per-unit phase voltages)
  3..5 : Ia, Ib, Ic          (per-unit phase currents)
  6    : V_zero_seq          (zero-sequence voltage |V0| = |Va+Vb+Vc|/3)
  7    : I_zero_seq          (zero-sequence ground current |I0|)
  8    : I_neg_seq           (negative-sequence unbalance current |I2|)
  9    : phase_angle_shift   (max phase shift deviation in degrees)
  10   : freq_dev_hz         (grid frequency deviation from 50/60 Hz)
  11   : thd_pct             (total harmonic distortion %)

Classes (6 operating / fault regimes):
  0 : Normal_Operation
  1 : Single_Line_to_Ground (SLG)
  2 : Line_to_Line (LL)
  3 : Double_Line_to_Ground (DLG)
  4 : Three_Phase_Symmetrical (LLL)
  5 : Harmonic_Overvoltage_Surge
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from common import (
    StandardScalerNP,
    classification_metrics,
    ensure_artifacts_dir,
    inspect_torch_weights,
    print_weight_summary,
    save_json,
    set_seed,
    split_dataset,
)

FEATURE_NAMES = [
    "Va_pu",
    "Vb_pu",
    "Vc_pu",
    "Ia_pu",
    "Ib_pu",
    "Ic_pu",
    "V_zero_seq",
    "I_zero_seq",
    "I_neg_seq",
    "phase_angle_shift_deg",
    "freq_dev_hz",
    "thd_pct",
]

CLASS_NAMES = [
    "Normal_Operation",
    "Single_Line_to_Ground",
    "Line_to_Line",
    "Double_Line_to_Ground",
    "Three_Phase_Symmetrical",
    "Harmonic_Overvoltage_Surge",
]


def generate_fault_dataset(
    n_per_class: int = 1600, seed: int = 42
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate realistic 3-phase power-system fault signatures with sensor noise & random faulted phases."""
    rng = np.random.default_rng(seed)
    X_list: List[np.ndarray] = []
    y_list: List[np.ndarray] = []

    for cls in range(len(CLASS_NAMES)):
        rows = np.zeros((n_per_class, 12), dtype=np.float32)

        for i in range(n_per_class):
            # Baseline balanced load
            base_v = rng.normal(1.00, 0.025, 3)
            base_i = rng.normal(0.75, 0.14, 3)
            base_i = np.clip(base_i, 0.2, 1.25)

            if cls == 0:  # Normal Operation
                v = base_v
                curr = base_i
                v0 = abs(rng.normal(0.01, 0.008))
                i0 = abs(rng.normal(0.02, 0.012))
                i2 = abs(rng.normal(0.03, 0.015))
                angle = rng.normal(0.0, 2.5)
                fdev = rng.normal(0.0, 0.06)
                thd = abs(rng.normal(2.2, 0.7))

            elif cls == 1:  # Single Line-to-Ground (SLG): 1 phase voltage dips, 1 phase current spikes, high I0
                p = rng.integers(0, 3)
                sev = rng.uniform(0.35, 0.85)  # fault severity / impedance
                v = base_v.copy()
                curr = base_i.copy()
                v[p] *= (1.0 - 0.72 * sev)
                other = [k for k in range(3) if k != p]
                v[other] *= rng.uniform(1.02, 1.12, 2)  # healthy-phase neutral shift rise
                curr[p] += rng.uniform(1.6, 4.2) * sev
                v0 = rng.uniform(0.18, 0.45) * sev
                i0 = rng.uniform(0.75, 2.20) * sev
                i2 = rng.uniform(0.60, 1.80) * sev
                angle = rng.normal(18.0 * sev, 5.0)
                fdev = rng.normal(-0.08 * sev, 0.07)
                thd = abs(rng.normal(4.8, 1.4))

            elif cls == 2:  # Line-to-Line (LL): 2 phases dip & surge, near-zero ground current I0, high I2
                p1, p2 = rng.choice(3, size=2, replace=False)
                sev = rng.uniform(0.40, 0.90)
                v = base_v.copy()
                curr = base_i.copy()
                v[p1] *= (1.0 - 0.52 * sev)
                v[p2] *= (1.0 - 0.52 * sev)
                curr[p1] += rng.uniform(1.8, 4.4) * sev
                curr[p2] += rng.uniform(1.8, 4.4) * sev
                v0 = abs(rng.normal(0.02, 0.015))  # no ground path!
                i0 = abs(rng.normal(0.04, 0.025))  # distinguishes LL from DLG
                i2 = rng.uniform(1.10, 2.90) * sev
                angle = rng.normal(32.0 * sev, 6.0)
                fdev = rng.normal(-0.12 * sev, 0.08)
                thd = abs(rng.normal(5.2, 1.5))

            elif cls == 3:  # Double Line-to-Ground (DLG): 2 phases dip & surge + strong ground current I0
                p1, p2 = rng.choice(3, size=2, replace=False)
                sev = rng.uniform(0.40, 0.90)
                v = base_v.copy()
                curr = base_i.copy()
                v[p1] *= (1.0 - 0.65 * sev)
                v[p2] *= (1.0 - 0.65 * sev)
                curr[p1] += rng.uniform(2.0, 4.8) * sev
                curr[p2] += rng.uniform(2.0, 4.8) * sev
                v0 = rng.uniform(0.22, 0.52) * sev
                i0 = rng.uniform(1.10, 2.90) * sev
                i2 = rng.uniform(0.95, 2.50) * sev
                angle = rng.normal(28.0 * sev, 6.0)
                fdev = rng.normal(-0.18 * sev, 0.09)
                thd = abs(rng.normal(6.0, 1.6))

            elif cls == 4:  # Three-Phase Symmetrical (LLL): all 3 voltages collapse, all 3 currents surge, balanced
                sev = rng.uniform(0.45, 0.95)
                v = base_v * (1.0 - 0.75 * sev)
                curr = base_i + rng.uniform(2.6, 5.5) * sev
                v0 = abs(rng.normal(0.02, 0.015))
                i0 = abs(rng.normal(0.04, 0.025))
                i2 = abs(rng.normal(0.06, 0.035))  # symmetrical => low negative sequence
                angle = rng.normal(42.0 * sev, 7.0)
                fdev = rng.normal(-0.35 * sev, 0.12)
                thd = abs(rng.normal(6.5, 1.8))

            else:  # Harmonic / Overvoltage Surge (capacitor switching / inverter resonance)
                sev = rng.uniform(0.35, 1.0)
                v = base_v * rng.uniform(1.14, 1.38, 3)
                curr = base_i * rng.uniform(0.90, 1.35, 3)
                v0 = abs(rng.normal(0.05, 0.03))
                i0 = abs(rng.normal(0.08, 0.04))
                i2 = abs(rng.normal(0.12, 0.06))
                angle = rng.normal(8.0, 4.0)
                fdev = rng.normal(0.14 * sev, 0.10)
                thd = rng.uniform(11.5, 28.0)

            # Add realistic CT/PT measurement noise
            v += rng.normal(0.0, 0.025, 3)
            curr += rng.normal(0.0, 0.08, 3)

            rows[i] = np.array(
                [v[0], v[1], v[2], curr[0], curr[1], curr[2], v0, i0, i2, angle, fdev, thd],
                dtype=np.float32,
            )

        X_list.append(rows)
        y_list.append(np.full(n_per_class, cls, dtype=np.int64))

    X = np.vstack(X_list)
    y = np.concatenate(y_list)
    return X, y


class ResidualBlock(nn.Module):
    """Pre-norm style tabular residual block with BatchNorm, GELU, Dropout, and skip connection."""

    def __init__(self, dim: int, dropout: float = 0.12) -> None:
        super().__init__()
        self.fc1 = nn.Linear(dim, dim)
        self.bn1 = nn.BatchNorm1d(dim)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)
        self.fc2 = nn.Linear(dim, dim)
        self.bn2 = nn.BatchNorm1d(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        out = self.drop(self.act(self.bn1(self.fc1(x))))
        out = self.bn2(self.fc2(out))
        return self.act(out + residual)


class PowerFaultResNet(nn.Module):
    """Residual MLP for 3-phase power fault classification with Kaiming weight initialization."""

    def __init__(self, in_dim: int = 12, hidden_dim: int = 128, num_classes: int = 6) -> None:
        super().__init__()
        self.input_proj = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.GELU(),
        )
        self.block1 = ResidualBlock(hidden_dim, dropout=0.12)
        self.block2 = ResidualBlock(hidden_dim, dropout=0.12)
        self.head = nn.Linear(hidden_dim, num_classes)
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
        # Smaller Xavier scale on final classification logits for well-calibrated initial probabilities
        nn.init.xavier_uniform_(self.head.weight, gain=0.5)
        nn.init.zeros_(self.head.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.input_proj(x)
        h = self.block1(h)
        h = self.block2(h)
        return self.head(h)


@dataclass
class FaultClassifierConfig:
    n_per_class: int = 1600
    hidden_dim: int = 128
    epochs: int = 65
    batch_size: int = 128
    lr: float = 2.5e-3
    weight_decay: float = 2e-4
    label_smoothing: float = 0.04
    seed: int = 42


def train_fault_classifier(
    cfg: FaultClassifierConfig = FaultClassifierConfig(), verbose: bool = True
) -> Dict:
    set_seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    X, y = generate_fault_dataset(n_per_class=cfg.n_per_class, seed=cfg.seed)
    (X_train, y_train), (X_val, y_val), (X_test, y_test) = split_dataset(
        X, y, train_ratio=0.70, val_ratio=0.15, seed=cfg.seed
    )

    scaler = StandardScalerNP().fit(X_train)
    X_train_t = torch.tensor(scaler.transform(X_train), dtype=torch.float32)
    y_train_t = torch.tensor(y_train, dtype=torch.long)
    X_val_t = torch.tensor(scaler.transform(X_val), dtype=torch.float32)
    y_val_t = torch.tensor(y_val, dtype=torch.long)
    X_test_t = torch.tensor(scaler.transform(X_test), dtype=torch.float32)

    train_loader = DataLoader(
        TensorDataset(X_train_t, y_train_t), batch_size=cfg.batch_size, shuffle=True
    )

    model = PowerFaultResNet(
        in_dim=X.shape[1], hidden_dim=cfg.hidden_dim, num_classes=len(CLASS_NAMES)
    ).to(device)

    # Decouple weight decay: apply to 2D weights only, not biases or BatchNorm parameters
    decay_params = [p for n, p in model.named_parameters() if p.ndim >= 2]
    no_decay_params = [p for n, p in model.named_parameters() if p.ndim < 2]
    optimizer = torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": cfg.weight_decay},
            {"params": no_decay_params, "weight_decay": 0.0},
        ],
        lr=cfg.lr,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs, eta_min=1e-5)
    criterion = nn.CrossEntropyLoss(label_smoothing=cfg.label_smoothing)

    best_val_acc = 0.0
    best_state = None
    best_epoch = 0

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        total_loss = 0.0
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            logits = model(bx)
            loss = criterion(logits, by)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=3.0)
            optimizer.step()
            total_loss += float(loss.item()) * len(bx)
        scheduler.step()

        model.eval()
        with torch.no_grad():
            val_logits = model(X_val_t.to(device))
            val_preds = val_logits.argmax(dim=1).cpu().numpy()
            val_acc = float(np.mean(val_preds == y_val))

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_epoch = epoch

        if verbose and (epoch == 1 or epoch % 15 == 0 or epoch == cfg.epochs):
            print(
                f"[EE Fault ResNet] Epoch {epoch:2d}/{cfg.epochs} | "
                f"train_loss={total_loss / len(X_train):.4f} | val_acc={val_acc * 100:.2f}%"
            )

    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()

    with torch.no_grad():
        test_logits = model(X_test_t.to(device))
        test_probs = torch.softmax(test_logits, dim=1).cpu().numpy()
        test_preds = test_probs.argmax(axis=1)

    metrics = classification_metrics(y_test, test_preds, CLASS_NAMES)
    avg_confidence = float(np.mean(np.max(test_probs, axis=1)))
    metrics["avg_confidence"] = round(avg_confidence, 4)

    weight_report = inspect_torch_weights(model)

    artifacts_dir = ensure_artifacts_dir()
    ckpt_path = artifacts_dir / "ee_fault_classifier.pt"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "in_dim": X.shape[1],
            "hidden_dim": cfg.hidden_dim,
            "num_classes": len(CLASS_NAMES),
            "class_names": CLASS_NAMES,
            "feature_names": FEATURE_NAMES,
            "scaler": scaler.to_dict(),
        },
        ckpt_path,
    )

    summary = {
        "project": "EE 3-Phase Power System Fault Classifier (PyTorch Residual MLP)",
        "architecture": f"Linear(12->{cfg.hidden_dim}) + 2xResBlock({cfg.hidden_dim}) + Linear({cfg.hidden_dim}->6)",
        "best_epoch": best_epoch,
        "best_val_accuracy": round(best_val_acc, 5),
        "test_metrics": metrics,
        "weight_bias_diagnostics": weight_report,
        "checkpoint_file": str(ckpt_path.name),
    }
    save_json(summary, "ee_fault_classifier_summary.json")

    if verbose:
        print(f"\n[EE Fault ResNet] Held-Out Test Metrics (n={len(y_test)}):")
        print(
            f"  Accuracy={metrics['accuracy'] * 100:.2f}% | "
            f"Macro-F1={metrics['macro_f1']:.4f} | Avg Conf={avg_confidence:.4f}"
        )
        for cname, cstats in metrics["per_class"].items():
            print(
                f"  - {cname:<27}: P={cstats['precision']:.3f}, "
                f"R={cstats['recall']:.3f}, F1={cstats['f1']:.3f} (n={cstats['support']})"
            )
        print_weight_summary("EE Fault ResNet (PyTorch)", weight_report)

    return summary


if __name__ == "__main__":
    train_fault_classifier(verbose=True)
