# ML Engineering Suite — Electrical Engineering & AI Systems

A modular collection of three trained, verified neural network projects spanning **Electrical Engineering** and **AI Systems Development**, engineered with principled weight/bias initialization, decoupled AdamW regularization, cosine annealing learning rates, and automated out-of-sample generalization tests.

## Repository Branches

Each machine learning model lives in its own dedicated branch with its own focused `README.md`, code, and saved weights/biases, while `main` brings the entire suite and cross-model test runner together:

| Branch | Domain | Model & Framework | Key Test Metrics |
|---|---|---|---|
| `main` | Full Suite | All 3 models + `train_all.py` + `test_models.py` | All tests passing (`seed=999`) |
| `ee-transformer-thermal-mlp` | Electrical Engineering | Pure NumPy 4-layer SiLU MLP (Multi-Output Regression) | **\(R^2 = 0.99977\)** (Temp MAE `0.45°C`, Loss MAE `0.61 kW`) |
| `ee-power-fault-classifier` | Electrical Engineering | PyTorch Residual MLP (6-Class Classification) | **Accuracy `99.93%`** (`99.96%` unseen), Macro-F1 `0.9993` |
| `ai-llm-router-multitask` | AI Systems Development | PyTorch Multi-Task Shared-Trunk Net (Routing + Regression) | **Tier Acc `94.80%`**, **Reg \(R^2 = 0.96272\)** |

## Weight & Bias Engineering Principles Used Across All Models

1. **Variance-Preserving Initialization:** He/Kaiming normal initialization on hidden layers (`std = sqrt(2 / fan_in)`), scaled Xavier/Glorot on output heads, zero-initialized biases, and unit-scale normalization layers.
2. **Decoupled Weight Decay (AdamW):** L2 decay is applied strictly to 2D weight matrices (`W`), never to 1D biases (`b`) or `BatchNorm`/`LayerNorm` parameters.
3. **Zero-Leakage Scaling:** `StandardScalerNP` is fit exclusively on training splits before transforming validation and test splits.
4. **Stability & Generalization:** Cosine annealing learning rate schedules, global-norm gradient clipping, best-validation-checkpoint restoration, and spectral-norm weight health diagnostics in `common.py`.

## Quick Start

```bash
# Requirements: Python 3.10+, numpy, torch
pip install numpy torch

# Train all 3 models and export checkpoints + weight/bias diagnostics to ./artifacts/
python train_all.py

# Load saved weights and run unseen-seed generalization + physics/domain sanity tests
python test_models.py
```

## Project Files (`main`)

- `common.py` — Deterministic seeding, `StandardScalerNP`, regression/classification metrics, and weight/bias health diagnostics (mean, std, L2 norm, spectral norm).
- `ee_power_thermal_net.py` — Pure NumPy MLP predicting 3-phase transformer winding hot-spot temperature (°C) and total power loss (kW).
- `ee_fault_classifier.py` — PyTorch Residual MLP classifying 6 3-phase power-system fault regimes from voltages, currents, symmetrical components, and THD.
- `ai_llm_router_net.py` — PyTorch Multi-Task network routing prompts across 4 LLM tiers (`8B / 32B / 70B / Reasoning_CoT`) while jointly predicting end-to-end latency (ms) and cost ($/1k requests).
- `train_all.py` — Master training pipeline.
- `test_models.py` — Automated verification suite checking weight health, unseen generalization (`seed=999`), and physical monotonicity / domain edge cases.
- `artifacts/` — Saved `.npz` / `.pt` model weights, scalers, and JSON diagnostic summaries.
