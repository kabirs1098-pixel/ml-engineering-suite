"""
Automated Verification & Generalization Test Suite
==================================================
Loads saved weights & biases from ./artifacts/ and verifies:
  1. Weight & bias health (all finite, no exploding spectral norms, non-trivial learned values)
  2. Out-of-sample generalization on brand-new unseen test datasets (different random seed = 999!)
  3. Physics & domain sanity checks (monotonicity / edge-case behavior)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

from ai_llm_router_net import (
    MultiTaskLLMRouterNet,
    REG_TARGET_NAMES,
    TIER_NAMES,
    generate_llm_workload_dataset,
)
from common import (
    ARTIFACTS_DIR,
    StandardScalerNP,
    classification_metrics,
    inspect_numpy_weights,
    inspect_torch_weights,
    regression_metrics,
)
from ee_fault_classifier import (
    CLASS_NAMES,
    PowerFaultResNet,
    generate_fault_dataset,
)
from ee_power_thermal_net import (
    NumpyPowerThermalMLP,
    TARGET_NAMES,
    generate_transformer_dataset,
)


def assert_weight_health(report: dict, model_name: str, max_spectral_norm: float = 20.0) -> None:
    for pname, stats in report.items():
        assert stats["finite"], f"{model_name}.{pname} has NaN/Inf!"
        assert stats["l2_norm"] > 0.0, f"{model_name}.{pname} collapsed to all zeros!"
        if "spectral_norm" in stats:
            assert (
                stats["spectral_norm"] < max_spectral_norm
            ), f"{model_name}.{pname} spectral norm too large: {stats['spectral_norm']}"
    print(f"  [PASS] {model_name}: All {len(report)} weight/bias tensors are finite & well-conditioned.")


def test_ee_power_thermal() -> None:
    print("\n[TEST 1] EE Power Transformer Thermal & Loss MLP (Pure NumPy)")
    summary = json.loads((ARTIFACTS_DIR / "ee_power_thermal_summary.json").read_text())
    npz = np.load(ARTIFACTS_DIR / summary["weights_file"])
    params = {k: npz[k] for k in npz.files}

    model = NumpyPowerThermalMLP(tuple(summary["architecture"]))
    model.load_params(params)
    assert_weight_health(inspect_numpy_weights(model.params), "EE_Thermal_MLP")

    x_scaler = StandardScalerNP.from_dict(summary["x_scaler"])
    y_scaler = StandardScalerNP.from_dict(summary["y_scaler"])

    # Brand-new unseen dataset with seed=999
    X_unseen, y_unseen = generate_transformer_dataset(n_samples=2000, seed=999)
    preds = y_scaler.inverse_transform(model.predict(x_scaler.transform(X_unseen)))
    metrics = regression_metrics(y_unseen, preds, TARGET_NAMES)
    print(
        f"  Unseen Test (n=2000, seed=999): Overall R2={metrics['overall_r2']:.5f} | "
        f"Temp R2={metrics['per_target']['hotspot_temp_c']['r2']:.5f} (MAE={metrics['per_target']['hotspot_temp_c']['mae']:.2f} C) | "
        f"Loss R2={metrics['per_target']['total_loss_kw']['r2']:.5f} (MAE={metrics['per_target']['total_loss_kw']['mae']:.2f} kW)"
    )
    assert metrics["overall_r2"] >= 0.99, f"Expected R2 >= 0.99, got {metrics['overall_r2']}"

    # Physics monotonicity check: higher load current MUST predict higher temp & higher loss
    low_load = np.array([[0.30, 25.0, 0.95, 3.0, 0.7, 0.9, 1.0, 4.0]])
    high_load = np.array([[1.20, 25.0, 0.95, 3.0, 0.7, 0.9, 1.0, 4.0]])
    pred_low = y_scaler.inverse_transform(model.predict(x_scaler.transform(low_load)))[0]
    pred_high = y_scaler.inverse_transform(model.predict(x_scaler.transform(high_load)))[0]
    assert pred_high[0] > pred_low[0] + 30.0, "High load should raise hot-spot temp substantially!"
    assert pred_high[1] > pred_low[1] + 80.0, "High load should raise I^2*R losses substantially!"
    print(
        f"  [PASS] Physics monotonicity: 0.30 p.u. -> ({pred_low[0]:.1f} C, {pred_low[1]:.1f} kW) vs "
        f"1.20 p.u. -> ({pred_high[0]:.1f} C, {pred_high[1]:.1f} kW)"
    )


def test_ee_fault_classifier() -> None:
    print("\n[TEST 2] EE 3-Phase Power System Fault Classifier (PyTorch ResNet-MLP)")
    ckpt = torch.load(ARTIFACTS_DIR / "ee_fault_classifier.pt", map_location="cpu", weights_only=False)
    model = PowerFaultResNet(
        in_dim=ckpt["in_dim"], hidden_dim=ckpt["hidden_dim"], num_classes=ckpt["num_classes"]
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    assert_weight_health(inspect_torch_weights(model), "EE_Fault_ResNet")

    scaler = StandardScalerNP.from_dict(ckpt["scaler"])

    # Brand-new unseen fault test set (seed=999)
    X_unseen, y_unseen = generate_fault_dataset(n_per_class=400, seed=999)
    with torch.no_grad():
        logits = model(torch.tensor(scaler.transform(X_unseen), dtype=torch.float32))
        preds = logits.argmax(dim=1).numpy()

    metrics = classification_metrics(y_unseen, preds, CLASS_NAMES)
    print(
        f"  Unseen Test (n={len(y_unseen)}, seed=999): "
        f"Accuracy={metrics['accuracy'] * 100:.2f}% | Macro-F1={metrics['macro_f1']:.4f}"
    )
    assert metrics["accuracy"] >= 0.985, f"Expected Accuracy >= 98.5%, got {metrics['accuracy']}"
    assert metrics["macro_f1"] >= 0.985, f"Expected Macro-F1 >= 0.985, got {metrics['macro_f1']}"

    # Domain check: clean balanced normal grid vs severe 3-phase symmetrical fault
    normal_sample = np.array([[1.0, 1.0, 1.0, 0.7, 0.7, 0.7, 0.01, 0.01, 0.02, 0.0, 0.0, 2.0]])
    lll_fault = np.array([[0.30, 0.31, 0.29, 4.8, 4.9, 4.7, 0.02, 0.03, 0.04, 38.0, -0.30, 6.0]])
    with torch.no_grad():
        p_norm = int(model(torch.tensor(scaler.transform(normal_sample), dtype=torch.float32)).argmax(1).item())
        p_lll = int(model(torch.tensor(scaler.transform(lll_fault), dtype=torch.float32)).argmax(1).item())
    assert p_norm == 0, f"Expected Normal_Operation, got {CLASS_NAMES[p_norm]}"
    assert p_lll == 4, f"Expected Three_Phase_Symmetrical, got {CLASS_NAMES[p_lll]}"
    print(f"  [PASS] Domain checks: normal -> {CLASS_NAMES[p_norm]}, 3-phase collapse -> {CLASS_NAMES[p_lll]}")


def test_ai_llm_router() -> None:
    print("\n[TEST 3] AI Systems Multi-Task LLM Router & Latency/Cost Net (PyTorch)")
    ckpt = torch.load(ARTIFACTS_DIR / "ai_llm_router.pt", map_location="cpu", weights_only=False)
    model = MultiTaskLLMRouterNet(
        in_dim=ckpt["in_dim"], hidden_dim=ckpt["hidden_dim"], num_tiers=ckpt["num_tiers"]
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    assert_weight_health(inspect_torch_weights(model), "AI_LLM_Router")

    x_scaler = StandardScalerNP.from_dict(ckpt["x_scaler"])
    y_scaler = StandardScalerNP.from_dict(ckpt["y_scaler"])

    # Brand-new unseen workload test set (seed=999)
    X_unseen, y_tier_u, y_reg_u = generate_llm_workload_dataset(n_samples=2500, seed=999)
    X_proc = X_unseen.copy()
    X_proc[:, 0] = np.log1p(X_proc[:, 0])
    X_proc[:, 1] = np.log1p(X_proc[:, 1])

    with torch.no_grad():
        logits, rpred_s = model(torch.tensor(x_scaler.transform(X_proc), dtype=torch.float32))
        tier_preds = logits.argmax(dim=1).numpy()
        reg_preds_orig = np.exp(y_scaler.inverse_transform(rpred_s.numpy()))

    cls_m = classification_metrics(y_tier_u, tier_preds, TIER_NAMES)
    reg_m = regression_metrics(y_reg_u, reg_preds_orig, REG_TARGET_NAMES)
    print(
        f"  Unseen Test (n={len(y_tier_u)}, seed=999): "
        f"Tier Acc={cls_m['accuracy'] * 100:.2f}% (F1={cls_m['macro_f1']:.4f}) | "
        f"Reg Overall R2={reg_m['overall_r2']:.5f} "
        f"(Latency R2={reg_m['per_target']['latency_ms']['r2']:.5f}, "
        f"Cost R2={reg_m['per_target']['cost_per_1k_usd']['r2']:.5f})"
    )
    assert cls_m["accuracy"] >= 0.94, f"Expected Tier Acc >= 94%, got {cls_m['accuracy']}"
    assert reg_m["overall_r2"] >= 0.96, f"Expected Regression R2 >= 0.96, got {reg_m['overall_r2']}"

    # Domain check: easy short prompt vs hard multi-step reasoning prompt
    easy = np.array([[np.log1p(120), np.log1p(40), 0.10, 0.05, 0.0, 0.02, 0.80, 4.0, 4.0, 0.90]])
    hard = np.array([[np.log1p(12000), np.log1p(2200), 0.92, 0.88, 5.0, 0.65, 0.10, 32.0, 16.0, 0.10]])
    with torch.no_grad():
        e_log, e_reg = model(torch.tensor(x_scaler.transform(easy), dtype=torch.float32))
        h_log, h_reg = model(torch.tensor(x_scaler.transform(hard), dtype=torch.float32))
    e_tier = int(e_log.argmax(1).item())
    h_tier = int(h_log.argmax(1).item())
    e_vals = np.exp(y_scaler.inverse_transform(e_reg.numpy()))[0]
    h_vals = np.exp(y_scaler.inverse_transform(h_reg.numpy()))[0]
    assert e_tier == 0, f"Expected Small_Fast_8B for easy prompt, got {TIER_NAMES[e_tier]}"
    assert h_tier == 3, f"Expected Reasoning_CoT for hard prompt, got {TIER_NAMES[h_tier]}"
    assert e_vals[0] > 0.0 and e_vals[1] > 0.0, "Predicted latency and cost must be strictly positive!"
    assert h_vals[0] > e_vals[0] * 10.0, "Hard reasoning prompt should have much higher latency!"
    print(
        f"  [PASS] Routing checks: easy -> {TIER_NAMES[e_tier]} ({e_vals[0]:.0f} ms, ${e_vals[1]:.3f}/1k) | "
        f"hard -> {TIER_NAMES[h_tier]} ({h_vals[0]:.0f} ms, ${h_vals[1]:.2f}/1k)"
    )


def main() -> None:
    print("=" * 72)
    print("RUNNING AUTOMATED MODEL, WEIGHT/BIAS, AND GENERALIZATION TEST SUITE")
    print("=" * 72)
    test_ee_power_thermal()
    test_ee_fault_classifier()
    test_ai_llm_router()
    print("\nALL TESTS PASSED SUCCESSFULLY!")


if __name__ == "__main__":
    try:
        main()
    except AssertionError as exc:
        print(f"\n[FAIL] {exc}", file=sys.stderr)
        sys.exit(1)
