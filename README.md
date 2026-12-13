# AI Systems Multi-Task LLM Router & Latency/Cost Predictor (PyTorch)

**Branch:** `ai-llm-router-multitask`  
**Domain:** AI Systems Development — LLM Inference Serving & Intelligent Routing  
**Tasks:** Joint 4-Class Model-Tier Routing + 2-Target Continuous Regression (`latency_ms`, `cost_per_1k_usd`)  
**Implementation:** PyTorch Shared Residual Trunk + Tier-Conditioned Regression Head (`LayerNorm`, `SiLU`, `Dropout`, AdamW + Cosine Annealing)

---

## 1. Engineering Problem & Serving Physics

In production AI gateways, sending every simple extraction request to a frontier reasoning model wastes GPU budget and blows latency budgets, while sending complex multi-step math/code requests to an 8B model degrades answer quality.

This multi-task network predicts **both** the right model tier and its expected serving performance simultaneously from 10 prompt & GPU telemetry features:

### Input Features (10)
| # | Feature | Range | Role |
|---|---|---|---|
| 0 | `prompt_tokens` | `50 – 24,000` (log-scaled) | Prefill compute & input billing |
| 1 | `expected_out_tokens` | `20 – 4,000` (log-scaled) | Autoregressive decode time & output billing |
| 2 | `reasoning_depth` | `0.0 – 1.0` | Multi-hop reasoning complexity |
| 3 | `code_math_density` | `0.0 – 1.0` | Symbolic / code / formal math density |
| 4 | `tool_calls_needed` | `0 – 8` | External tool/function round-trips (`+55 ms` each) |
| 5 | `context_util_ratio` | `0.01 – 0.96` | Context window utilization |
| 6 | `kv_cache_hit_rate` | `0.0 – 0.95` | Prefix KV-cache reuse (cuts prefill compute & input cost) |
| 7 | `batch_concurrency` | `1 – 64` | Active GPU batch size (nonlinear queueing overhead) |
| 8 | `quant_bits` | `4, 8, or 16` | Weight quantization precision (FP16 / INT8 / INT4 speedup) |
| 9 | `sla_tightness` | `0.0 – 1.0` | Strict latency SLA nudges borderline requests to faster tiers |

### Multi-Task Outputs
- **Task A — Optimal Model Tier (4 classes):**
  - `0: Small_Fast_8B` — extraction, simple Q&A, classification
  - `1: Medium_General_32B` — summarization, standard coding, multi-turn chat
  - `2: Large_Frontier_70B` — system architecture, deep synthesis
  - `3: Reasoning_CoT` — multi-step math, hard debugging, formal verification
- **Task B — Serving Performance (2 strictly positive targets):**
  - `latency_ms` — TTFT prefill + batched autoregressive decode + reasoning CoT overhead + tool calls
  - `cost_per_1k_usd` — billable cached/uncached input tokens + output tokens per 1,000 requests

---

## 2. Network Architecture & Key Engineering Choices

- **Shared Residual Trunk (`MultiTaskLLMRouterNet`):**
  - Stem: `Linear(10 -> 160) -> LayerNorm -> SiLU`
  - 2 Residual Blocks (`dim = 160`) with `LayerNorm`, `SiLU`, `Dropout(0.05)`, and skip connections
- **Classification Head (`cls_head`):** `160 -> 80 -> 4` producing tier logits
- **Conditioned Regression Head (`reg_head`):**
  - Takes `[trunk_features (160), raw_scaled_inputs (10), softmax(tier_logits) (4)]` (`174 -> 80 -> 2`)
  - Feeding both raw scaled inputs (exact token counts, batch size, quantization, KV-cache) and predicted tier probabilities lets `reg_head` mirror true serving physics without losing precision through trunk compression.
- **Strictly Positive Log-Space Regression (`np.log` / `np.exp`):**
  - Latency and cost span orders of magnitude (`$0.025/1k` to `$75+/1k`). Predicting standardized `log(y)` with `MSELoss` guarantees strictly positive predictions (`exp(...) > 0`) and balanced relative accuracy across all scales.
- **Weight & Bias Engineering:**
  - Kaiming Normal hidden weights, scaled Xavier (`gain=0.6`) output heads, zero biases, unit LayerNorm weights
  - Decoupled AdamW (`weight_decay = 5e-4` strictly on 2D weights, `0.0` on biases and LayerNorm)
  - Joint loss: `1.0 * CrossEntropy(label_smoothing=0.01) + 2.5 * MSE(log_targets)` with Cosine Annealing LR and gradient clipping (`max_norm = 3.0`)

---

## 3. Verified Test Performance

| Split | Routing Accuracy | Routing Macro-F1 | Overall Reg `R²` | `latency_ms` `R²` | `cost_per_1k_usd` `R²` |
|---|---:|---:|---:|---:|---:|
| Held-out Test (`n = 1,500`) | **94.80%** | **0.9478** | **0.96272** | `0.95891` | `0.96652` |
| Unseen `seed=999` Test (`n = 2,500`) | **94.44%** | **0.9445** | **0.96387** | `0.96387` | `0.96388` |

### Domain Sanity Predictions
- Short easy prompt (120 in / 40 out, INT4, 80% KV hit, strict SLA) → **`Small_Fast_8B`** (`61 ms`, `$0.025 / 1k`)
- Hard reasoning prompt (12k in / 2.2k out, FP16, batch 32, 5 tool calls) → **`Reasoning_CoT`** (`16,061 ms`, `$75.81 / 1k`)

---

## 4. Learned Weight & Bias Health Highlights

Full 32-tensor diagnostics are saved in `artifacts/ai_llm_router_summary.json`:

| Parameter | Shape | Mean | Std | Spectral Norm |
|---|---|---:|---:|---:|
| `stem.0.weight` | `[160, 10]` | `0.0190` | `0.4305` | `6.9562` |
| `trunk_block1.0.weight` | `[160, 160]` | `0.0007` | `0.1272` | `5.9703` |
| `trunk_block2.4.weight` | `[160, 160]` | `-0.0003` | `0.1200` | `5.0956` |
| `cls_head.3.weight` | `[4, 80]` | `-0.0019` | `0.1315` | `1.3308` |
| `cls_head.3.bias` | `[4]` | `-0.0032` | `0.0298` | — |
| `reg_head.3.weight` | `[2, 80]` | `0.0035` | `0.1053` | `1.0969` |
| `reg_head.3.bias` | `[2]` | `-0.0013` | `0.0061` | — |

All 32 weight/bias tensors are finite, zero-centered, and smoothly bounded in spectral norm (`6.96 -> 5.10 -> 1.10`).

---

## 5. How to Run

```bash
pip install numpy torch
python ai_llm_router_net.py
```

### Files on This Branch
- `ai_llm_router_net.py` — LLM workload generator, `MultiTaskLLMRouterNet`, joint trainer, and evaluator
- `common.py` — Standardization, classification & regression metrics, and PyTorch weight diagnostics
- `artifacts/ai_llm_router.pt` — Trained PyTorch checkpoint + input/target scalers
- `artifacts/ai_llm_router_summary.json` — Held-out metrics and 32-tensor weight/bias diagnostics
