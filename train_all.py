"""
Master training pipeline for the ML Engineering Suite.
Trains all 3 models (EE Thermal Regression, EE 3-Phase Fault Classification,
and AI Multi-Task LLM Router & Latency/Cost Prediction), saves all weights,
biases, scalers, and evaluation summaries into ./artifacts/.
"""

from __future__ import annotations

import time
from typing import Dict

from ai_llm_router_net import train_llm_router
from common import save_json
from ee_fault_classifier import train_fault_classifier
from ee_power_thermal_net import train_power_thermal_model


def main() -> Dict:
    t0 = time.perf_counter()

    print("=" * 78)
    print("1/3  ELECTRICAL ENGINEERING — TRANSFORMER THERMAL & LOSS MLP (PURE NUMPY)")
    print("=" * 78)
    res_thermal = train_power_thermal_model(verbose=True)

    print("\n" + "=" * 78)
    print("2/3  ELECTRICAL ENGINEERING — 3-PHASE POWER FAULT CLASSIFIER (PYTORCH RESNET)")
    print("=" * 78)
    res_fault = train_fault_classifier(verbose=True)

    print("\n" + "=" * 78)
    print("3/3  AI DEVELOPMENT — MULTI-TASK LLM ROUTER & LATENCY/COST NET (PYTORCH)")
    print("=" * 78)
    res_router = train_llm_router(verbose=True)

    elapsed = round(time.perf_counter() - t0, 2)

    overview = {
        "total_training_seconds": elapsed,
        "ee_power_thermal": {
            "overall_r2": res_thermal["test_metrics"]["overall_r2"],
            "hotspot_temp_r2": res_thermal["test_metrics"]["per_target"]["hotspot_temp_c"]["r2"],
            "total_loss_r2": res_thermal["test_metrics"]["per_target"]["total_loss_kw"]["r2"],
        },
        "ee_fault_classifier": {
            "accuracy": res_fault["test_metrics"]["accuracy"],
            "macro_f1": res_fault["test_metrics"]["macro_f1"],
        },
        "ai_llm_router": {
            "routing_accuracy": res_router["test_classification_metrics"]["accuracy"],
            "routing_macro_f1": res_router["test_classification_metrics"]["macro_f1"],
            "regression_overall_r2": res_router["test_regression_metrics"]["overall_r2"],
            "latency_r2": res_router["test_regression_metrics"]["per_target"]["latency_ms"]["r2"],
            "cost_r2": res_router["test_regression_metrics"]["per_target"]["cost_per_1k_usd"]["r2"],
        },
    }
    save_json(overview, "suite_overview.json")

    print("\n" + "=" * 78)
    print(f"SUITE SUMMARY (Completed in {elapsed:.2f}s)")
    print("=" * 78)
    print(
        f"  1. EE Transformer Thermal/Loss (NumPy MLP)  -> "
        f"Overall R2 = {overview['ee_power_thermal']['overall_r2']:.5f}"
    )
    print(
        f"  2. EE 3-Phase Fault Classifier (ResNet MLP) -> "
        f"Accuracy   = {overview['ee_fault_classifier']['accuracy'] * 100:.2f}%, "
        f"Macro-F1 = {overview['ee_fault_classifier']['macro_f1']:.4f}"
    )
    print(
        f"  3. AI Multi-Task LLM Router (PyTorch)       -> "
        f"Tier Acc   = {overview['ai_llm_router']['routing_accuracy'] * 100:.2f}%, "
        f"Reg R2   = {overview['ai_llm_router']['regression_overall_r2']:.5f}"
    )
    print("=" * 78)
    return overview


if __name__ == "__main__":
    main()
