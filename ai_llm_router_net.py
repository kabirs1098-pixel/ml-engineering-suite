"""
Project 3 — AI Systems Development (Multi-Task Neural Network, PyTorch)
=======================================================================
LLM Inference Router & Latency/Cost Predictor.

In production AI engineering, sending every prompt to a massive frontier model
wastes GPU budget and hurts latency, while sending hard reasoning prompts to a
small model hurts accuracy. A learned multi-task router predicts BOTH:
  Task A (Classification): Optimal Model Tier
      0 : Small_Fast     (e.g., 8B model — simple Q&A, extraction, classification)
      1 : Medium_General (e.g., 32B model — summarization, standard coding, multi-turn)
      2 : Large_Frontier (e.g., 70B+ model — complex architecture, deep synthesis)
      3 : Reasoning_CoT  (e.g., reasoning model — multi-step math, formal proof, hard debugging)
  Task B (Regression): Expected End-to-End Inference Latency (ms) & Cost ($ per 1k requests)

Features (10 AI workload & serving telemetry features):
  0. prompt_tokens         : Input prompt length (50 .. 24,000 tokens)
  1. expected_out_tokens   : Expected output length (20 .. 4,000 tokens)
  2. reasoning_depth       : Estimated reasoning hops / complexity score (0.0 .. 1.0)
  3. code_math_density     : Fraction of code/math/symbolic syntax (0.0 .. 1.0)
  4. tool_calls_needed     : Expected external tool/function calls (0 .. 8)
  5. context_util_ratio    : Context window utilization (0.01 .. 0.95)
  6. kv_cache_hit_rate     : Prefix KV-cache reuse rate (0.0 .. 0.95)
  7. batch_concurrency     : Active concurrent batch size on GPU server (1 .. 64)
  8. quant_bits            : Quantization precision (4, 8, or 16 bits)
  9. sla_tightness         : Latency sensitivity priority (0.0 relaxed .. 1.0 strict)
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
    regression_metrics,
    save_json,
    set_seed,
    split_dataset,
)

FEATURE_NAMES = [
    "prompt_tokens",
    "expected_out_tokens",
    "reasoning_depth",
    "code_math_density",
    "tool_calls_needed",
    "context_util_ratio",
    "kv_cache_hit_rate",
    "batch_concurrency",
    "quant_bits",
    "sla_tightness",
]

TIER_NAMES = [
    "Small_Fast_8B",
    "Medium_General_32B",
    "Large_Frontier_70B",
    "Reasoning_CoT",
]

REG_TARGET_NAMES = ["latency_ms", "cost_per_1k_usd"]


def generate_llm_workload_dataset(
    n_samples: int = 10000, seed: int = 42
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate realistic AI inference workload data with nonlinear routing boundaries & GPU queueing physics."""
    rng = np.random.default_rng(seed)

    prompt_tok = np.exp(rng.uniform(np.log(50), np.log(24000), n_samples))
    out_tok = np.exp(rng.uniform(np.log(20), np.log(4000), n_samples))
    reasoning = rng.beta(1.8, 1.8, n_samples)
    code_math = rng.beta(1.5, 2.0, n_samples)
    tools = rng.integers(0, 9, n_samples).astype(np.float64)
    ctx_util = np.clip(prompt_tok / 26000.0 + rng.normal(0.0, 0.04, n_samples), 0.01, 0.96)
    kv_hit = rng.uniform(0.0, 0.95, n_samples)
    batch_size = rng.integers(1, 65, n_samples).astype(np.float64)
    quant_bits = rng.choice([4.0, 8.0, 16.0], size=n_samples, p=[0.30, 0.40, 0.30])
    sla = rng.uniform(0.0, 1.0, n_samples)

    X = np.column_stack(
        [
            prompt_tok,
            out_tok,
            reasoning,
            code_math,
            tools,
            ctx_util,
            kv_hit,
            batch_size,
            quant_bits,
            sla,
        ]
    )

    # Nonlinear difficulty score determines optimal model tier
    difficulty = (
        2.40 * (reasoning ** 1.25)
        + 1.35 * (code_math ** 1.15)
        + 0.42 * np.log1p(tools)
        + 0.38 * ctx_util
        + 0.55 * (reasoning * code_math)
        - 0.35 * sla  # strict SLA nudges borderline tasks to faster tier
    )
    difficulty_noisy = difficulty + rng.normal(0.0, 0.025, n_samples)

    # Fixed domain policy thresholds (consistent across train, val, and any unseen test seed)
    t1, t2, t3 = 1.20, 1.95, 2.75
    y_tier = np.zeros(n_samples, dtype=np.int64)
    y_tier[difficulty_noisy >= t1] = 1
    y_tier[difficulty_noisy >= t2] = 2
    y_tier[difficulty_noisy >= t3] = 3

    # Realistic GPU serving latency model (TTFT prefill + decode * output tokens + queueing):
    # Tier compute multipliers (8B=1.0, 32B=2.4, 70B=4.6, Reasoning=6.8)
    tier_mult = np.array([1.0, 2.4, 4.6, 6.8])[y_tier]
    quant_speedup = np.where(quant_bits == 4.0, 0.58, np.where(quant_bits == 8.0, 0.76, 1.0))

    effective_prefill_tokens = prompt_tok * (1.0 - 0.80 * kv_hit)
    ttft_ms = 28.0 + 0.018 * effective_prefill_tokens * tier_mult * quant_speedup
    decode_ms_per_tok = (0.42 * tier_mult * quant_speedup) * (1.0 + 0.018 * (batch_size ** 1.12))
    reasoning_overhead = np.where(y_tier == 3, 1.45 * out_tok * decode_ms_per_tok * 0.35, 0.0)
    tool_overhead_ms = tools * 55.0

    latency_ms = ttft_ms + out_tok * decode_ms_per_tok + reasoning_overhead + tool_overhead_ms
    latency_ms += rng.normal(0.0, np.maximum(15.0, 0.015 * latency_ms), n_samples)
    latency_ms = np.clip(latency_ms, 30.0, None)

    # Cost ($ per 1,000 requests): input tokens (cached discounted 75%) + output tokens
    in_price_per_m = np.array([0.12, 0.45, 1.80, 3.20])[y_tier]
    out_price_per_m = np.array([0.36, 1.35, 5.40, 11.50])[y_tier]
    billable_in = prompt_tok * (1.0 - 0.75 * kv_hit)
    cost_per_1k_usd = (
        (billable_in * in_price_per_m + out_tok * out_price_per_m) / 1000.0
    ) * (0.85 + 0.15 * (quant_bits / 16.0))
    cost_per_1k_usd += rng.normal(0.0, np.maximum(0.01, 0.012 * cost_per_1k_usd), n_samples)
    cost_per_1k_usd = np.clip(cost_per_1k_usd, 0.005, None)

    y_reg = np.column_stack([latency_ms, cost_per_1k_usd])
    return X.astype(np.float32), y_tier, y_reg.astype(np.float32)


class MultiTaskLLMRouterNet(nn.Module):
    """
    Shared-trunk Multi-Task Neural Network with LayerNorm + SiLU + Residual Skip:
    - Trunk extracts rich representations of prompt complexity & GPU serving pressure
    - Classification head predicts optimal model tier logits
    - Regression head takes [trunk_features, softmax(tier_logits)] to predict latency & cost
      (conditioning regression on predicted tier mirrors real serving physics!)
    """

    def __init__(self, in_dim: int = 10, hidden_dim: int = 160, num_tiers: int = 4) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.trunk_block1 = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(0.05),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )
        self.trunk_block2 = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(0.05),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )
        self.act = nn.SiLU()

        # Task A: Model tier routing classifier
        self.cls_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(hidden_dim // 2, num_tiers),
        )

        # Task B: Latency & Cost regressor conditioned on trunk + raw scaled inputs + tier probs
        self.reg_head = nn.Sequential(
            nn.Linear(hidden_dim + in_dim + num_tiers, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(hidden_dim // 2, 2),
        )
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
        # Controlled Xavier scale on final heads
        nn.init.xavier_uniform_(self.cls_head[-1].weight, gain=0.6)
        nn.init.xavier_uniform_(self.reg_head[-1].weight, gain=0.6)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.stem(x)
        h = self.act(h + self.trunk_block1(h))
        h = self.act(h + self.trunk_block2(h))

        tier_logits = self.cls_head(h)
        tier_probs = torch.softmax(tier_logits, dim=-1)
        reg_pred = self.reg_head(torch.cat([h, x, tier_probs], dim=-1))
        return tier_logits, reg_pred


@dataclass
class LLMRouterConfig:
    n_samples: int = 10000
    hidden_dim: int = 160
    epochs: int = 70
    batch_size: int = 128
    lr: float = 2.0e-3
    weight_decay: float = 5e-4
    cls_weight: float = 1.0
    reg_weight: float = 2.5
    seed: int = 42


def train_llm_router(cfg: LLMRouterConfig = LLMRouterConfig(), verbose: bool = True) -> Dict:
    set_seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    X, y_tier, y_reg = generate_llm_workload_dataset(n_samples=cfg.n_samples, seed=cfg.seed)

    # Log-transform skewed positive features & targets (np.log guarantees strictly positive predictions via np.exp)
    X_proc = X.copy()
    X_proc[:, 0] = np.log1p(X_proc[:, 0])
    X_proc[:, 1] = np.log1p(X_proc[:, 1])
    y_reg_log = np.log(y_reg)

    (X_tr, yt_tr, yr_tr), (X_va, yt_va, yr_va), (X_te, yt_te, yr_te) = split_dataset(
        X_proc, y_tier, y_reg_log, train_ratio=0.70, val_ratio=0.15, seed=cfg.seed
    )

    x_scaler = StandardScalerNP().fit(X_tr)
    y_scaler = StandardScalerNP().fit(yr_tr)

    X_tr_t = torch.tensor(x_scaler.transform(X_tr), dtype=torch.float32)
    yt_tr_t = torch.tensor(yt_tr, dtype=torch.long)
    yr_tr_t = torch.tensor(y_scaler.transform(yr_tr), dtype=torch.float32)

    X_va_t = torch.tensor(x_scaler.transform(X_va), dtype=torch.float32)
    yt_va_t = torch.tensor(yt_va, dtype=torch.long)
    yr_va_t = torch.tensor(y_scaler.transform(yr_va), dtype=torch.float32)

    X_te_t = torch.tensor(x_scaler.transform(X_te), dtype=torch.float32)

    train_loader = DataLoader(
        TensorDataset(X_tr_t, yt_tr_t, yr_tr_t), batch_size=cfg.batch_size, shuffle=True
    )

    model = MultiTaskLLMRouterNet(
        in_dim=X.shape[1], hidden_dim=cfg.hidden_dim, num_tiers=len(TIER_NAMES)
    ).to(device)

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
    cls_loss_fn = nn.CrossEntropyLoss(label_smoothing=0.01)
    reg_loss_fn = nn.MSELoss()

    best_val_loss = float("inf")
    best_state = None
    best_epoch = 0

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        running_loss = 0.0
        for bx, byt, byr in train_loader:
            bx, byt, byr = bx.to(device), byt.to(device), byr.to(device)
            optimizer.zero_grad()
            logits, rpred = model(bx)
            loss = cfg.cls_weight * cls_loss_fn(logits, byt) + cfg.reg_weight * reg_loss_fn(rpred, byr)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=3.0)
            optimizer.step()
            running_loss += float(loss.item()) * len(bx)
        scheduler.step()

        model.eval()
        with torch.no_grad():
            v_logits, v_rpred = model(X_va_t.to(device))
            v_loss = float(
                (
                    cfg.cls_weight * cls_loss_fn(v_logits, yt_va_t.to(device))
                    + cfg.reg_weight * reg_loss_fn(v_rpred, yr_va_t.to(device))
                ).item()
            )
            v_acc = float((v_logits.argmax(dim=1).cpu().numpy() == yt_va).mean())

        if v_loss < best_val_loss:
            best_val_loss = v_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_epoch = epoch

        if verbose and (epoch == 1 or epoch % 20 == 0 or epoch == cfg.epochs):
            print(
                f"[AI LLM Router] Epoch {epoch:2d}/{cfg.epochs} | "
                f"train_loss={running_loss / len(X_tr):.4f} | "
                f"val_loss={v_loss:.4f} | val_tier_acc={v_acc * 100:.2f}%"
            )

    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()

    with torch.no_grad():
        te_logits, te_rpred_s = model(X_te_t.to(device))
        te_tier_pred = te_logits.argmax(dim=1).cpu().numpy()
        te_rpred_log = y_scaler.inverse_transform(te_rpred_s.cpu().numpy())

    # Convert log targets back to strictly positive original units (ms and USD per 1k requests)
    y_reg_true_orig = np.exp(yr_te)
    y_reg_pred_orig = np.exp(te_rpred_log)

    cls_metrics = classification_metrics(yt_te, te_tier_pred, TIER_NAMES)
    reg_metrics = regression_metrics(y_reg_true_orig, y_reg_pred_orig, REG_TARGET_NAMES)
    reg_metrics_log = regression_metrics(yr_te, te_rpred_log, [f"log_{n}" for n in REG_TARGET_NAMES])
    weight_report = inspect_torch_weights(model)

    artifacts_dir = ensure_artifacts_dir()
    ckpt_path = artifacts_dir / "ai_llm_router.pt"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "in_dim": X.shape[1],
            "hidden_dim": cfg.hidden_dim,
            "num_tiers": len(TIER_NAMES),
            "tier_names": TIER_NAMES,
            "feature_names": FEATURE_NAMES,
            "x_scaler": x_scaler.to_dict(),
            "y_scaler": y_scaler.to_dict(),
        },
        ckpt_path,
    )

    summary = {
        "project": "AI Systems Multi-Task LLM Router & Latency/Cost Predictor (PyTorch)",
        "architecture": f"Shared Residual Trunk({cfg.hidden_dim}) -> ClsHead(4) + Conditioned RegHead(2)",
        "best_epoch": best_epoch,
        "best_val_loss": round(best_val_loss, 5),
        "test_classification_metrics": cls_metrics,
        "test_regression_metrics": reg_metrics,
        "test_regression_metrics_log_space": reg_metrics_log,
        "weight_bias_diagnostics": weight_report,
        "checkpoint_file": str(ckpt_path.name),
    }
    save_json(summary, "ai_llm_router_summary.json")

    if verbose:
        print(f"\n[AI LLM Router] Held-Out Test Metrics (n={len(yt_te)}):")
        print(
            f"  Routing Accuracy={cls_metrics['accuracy'] * 100:.2f}% | "
            f"Macro-F1={cls_metrics['macro_f1']:.4f}"
        )
        print(f"  Regression Overall R2 (original units): {reg_metrics['overall_r2']:.5f}")
        for tname, tstats in reg_metrics["per_target"].items():
            print(
                f"  - {tname:<16}: R2={tstats['r2']:.5f}, "
                f"RMSE={tstats['rmse']:.3f}, MAE={tstats['mae']:.3f}, MAPE={tstats['mape_pct']:.2f}%"
            )
        print_weight_summary("AI Multi-Task LLM Router (PyTorch)", weight_report)

    return summary


if __name__ == "__main__":
    train_llm_router(verbose=True)
