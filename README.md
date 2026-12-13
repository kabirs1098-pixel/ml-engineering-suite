# EE 3-Phase Power System Fault Classifier (PyTorch Residual MLP)

**Branch:** `ee-power-fault-classifier`  
**Domain:** Electrical Engineering — Power System Protection & Digital Relays  
**Task:** 6-Class Fault Regime Classification  
**Implementation:** PyTorch Tabular ResNet-MLP (`BatchNorm1d`, `GELU`, `Dropout`, skip connections, Label Smoothing, AdamW + Cosine Annealing)

---

## 1. Engineering Problem & Fault Physics

Digital protective relays in substations continuously monitor 3-phase voltages, currents, symmetrical components, phase angles, frequency, and harmonics to classify faults in milliseconds and isolate only the faulted feeder.

### Input Features (12)
| # | Feature | Physical Meaning |
|---|---|---|
| 0–2 | `Va_pu, Vb_pu, Vc_pu` | Per-unit 3-phase terminal voltages |
| 3–5 | `Ia_pu, Ib_pu, Ic_pu` | Per-unit 3-phase line currents |
| 6 | `V_zero_seq` | Zero-sequence voltage magnitude |
| 7 | `I_zero_seq` | Zero-sequence ground return current (separates grounded vs ungrounded faults) |
| 8 | `I_neg_seq` | Negative-sequence unbalance current (separates symmetrical vs asymmetrical faults) |
| 9 | `phase_angle_shift_deg` | Maximum phase-angle deviation during fault transient |
| 10 | `freq_dev_hz` | Grid frequency deviation from nominal 50/60 Hz |
| 11 | `thd_pct` | Total Harmonic Distortion (%) |

### Fault Classes (6)
| ID | Class Name | Characteristic Electrical Signature |
|---:|---|---|
| 0 | `Normal_Operation` | Balanced voltages (`~1.0 p.u.`), balanced currents, low zero/neg sequence, low THD |
| 1 | `Single_Line_to_Ground` (SLG) | 1 phase voltage dips & current spikes, healthy phases swell, strong `I0, V0` |
| 2 | `Line_to_Line` (LL) | 2 phases dip & surge, strong `I2`, **near-zero `I0`** (no ground return path) |
| 3 | `Double_Line_to_Ground` (DLG) | 2 phases dip & surge + **strong `I0, V0, I2`** |
| 4 | `Three_Phase_Symmetrical` (LLL) | All 3 voltages collapse & all 3 currents surge symmetrically (low `I0, I2`) |
| 5 | `Harmonic_Overvoltage_Surge` | Voltage swell (`1.14–1.38 p.u.`) + extreme THD (`11.5–28%`) |

Faulted phase indices (A, B, or C) and fault severities are randomized across samples, with realistic CT/PT sensor noise added.

---

## 2. Network Architecture & Weight Engineering

- **Architecture (`PowerFaultResNet`):**
  - Input projection: `Linear(12 -> 128) -> BatchNorm1d -> GELU`
  - **2 Residual Blocks** (`dim = 128`): `Linear -> BatchNorm1d -> GELU -> Dropout(0.12) -> Linear -> BatchNorm1d + Skip -> GELU`
  - Classification head: `Linear(128 -> 6)`
- **Weight & Bias Initialization:**
  - Hidden `Linear` layers: **Kaiming Normal**; biases initialized to **0**
  - `BatchNorm1d`: scale `gamma = 1`, shift `beta = 0`
  - Final logit head: **Xavier Uniform (`gain=0.5`)** for calm, well-calibrated initial probabilities
- **Optimization & Regularization:**
  - **Decoupled AdamW** (`weight_decay = 2e-4` strictly on 2D weight tensors; `0.0` on biases and BatchNorm parameters)
  - **Cosine Annealing LR** (`2.5e-3 -> 1e-5` over 65 epochs) + gradient clipping (`max_norm = 3.0`)
  - **`CrossEntropyLoss(label_smoothing=0.04)`** prevents logit weight explosion and improves confidence calibration

---

## 3. Verified Test Performance

| Split | Accuracy | Macro-F1 | Avg Confidence |
|---|---:|---:|---:|
| Held-out Test (`n = 1,440`) | **99.93%** | **0.9993** | `0.9703` |
| Unseen `seed=999` Test (`n = 2,400`) | **99.96%** | **0.9996** | — |

### Per-Class Held-Out Test Metrics
| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| `Normal_Operation` | `1.000` | `1.000` | `1.000` | 255 |
| `Single_Line_to_Ground` | `0.996` | `1.000` | `0.998` | 250 |
| `Line_to_Line` | `1.000` | `1.000` | `1.000` | 233 |
| `Double_Line_to_Ground` | `1.000` | `0.995` | `0.998` | 208 |
| `Three_Phase_Symmetrical` | `1.000` | `1.000` | `1.000` | 264 |
| `Harmonic_Overvoltage_Surge` | `1.000` | `1.000` | `1.000` | 230 |

---

## 4. Learned Weight & Bias Health Highlights

Full 22-tensor diagnostics are saved in `artifacts/ee_fault_classifier_summary.json`:

| Parameter | Shape | Mean | Std | Spectral Norm |
|---|---|---:|---:|---:|
| `input_proj.0.weight` | `[128, 12]` | `0.0029` | `0.4206` | `5.9332` |
| `block1.fc1.weight` | `[128, 128]` | `-0.0034` | `0.1267` | `2.8279` |
| `block1.fc2.weight` | `[128, 128]` | `-0.0034` | `0.1275` | `2.8582` |
| `block2.fc1.weight` | `[128, 128]` | `-0.0006` | `0.1261` | `2.8034` |
| `block2.fc2.weight` | `[128, 128]` | `-0.0029` | `0.1274` | `2.8852` |
| `head.weight` | `[6, 128]` | `-0.0055` | `0.0647` | `0.8503` |
| `head.bias` | `[6]` | `-0.0032` | `0.0118` | — |

All residual layers stay tightly conditioned around `std ≈ 0.127` and spectral norm `~2.85`, with the final classification head at `0.8503` (zero logit explosion).

---

## 5. How to Run

```bash
pip install numpy torch
python ee_fault_classifier.py
```

### Files on This Branch
- `ee_fault_classifier.py` — 3-phase fault generator, `PowerFaultResNet`, trainer, and evaluator
- `common.py` — Standardization, classification metrics, and PyTorch weight diagnostics
- `artifacts/ee_fault_classifier.pt` — Trained PyTorch weights, biases, and feature scaler
- `artifacts/ee_fault_classifier_summary.json` — Confusion matrix, per-class F1, and weight diagnostics
