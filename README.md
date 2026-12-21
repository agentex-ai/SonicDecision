<div align="center">

<img src="assets/logo_rounded.png" width="96" height="96" alt="SonicDecision Logo" />

# SonicDecision

**Ultra-compact, calibrated, self-hosted multilingual decision-routing models (63.5 – 327.3 MiB)**  
*3-Tier System-1 Lineup (`SonicDecision-Nano` / `SonicDecision-Pro` / `SonicDecision-Ultra`) + Calibrated System-2 Escalation — 5-Language SDK*

[English](README.md) | [中文](README_zh.md) | [Docs](https://sonicdecision-docs.vercel.app) | [Live Demo (ModelScope)](https://modelscope.cn/studios/agentex/SonicDecision-Demo) | [Browser Demo (HF Static)](https://huggingface.co/spaces/agentex-ai/SonicDecision-Demo)

[![Nano HF](https://img.shields.io/badge/🤗_Nano-63.5_MiB-blue)](https://huggingface.co/agentex-ai/SonicDecision-Nano)
[![Pro HF](https://img.shields.io/badge/🤗_Pro-200.2_MiB_·_256K-indigo)](https://huggingface.co/agentex-ai/SonicDecision-Pro)
[![Ultra HF](https://img.shields.io/badge/🤗_Ultra-327.3_MiB_·_85.95%25-purple)](https://huggingface.co/agentex-ai/SonicDecision-Ultra)
[![ModelScope](https://img.shields.io/badge/ModelScope-Nano%20%7C%20Pro%20%7C%20Ultra-624aff)](https://modelscope.cn/organization/agentex)
![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-22d3ee)
![Unseen OOD](https://img.shields.io/badge/Unseen_OOD-87.67%25-f472b6)
![Latency P50](https://img.shields.io/badge/Latency_P50-9.35_ms-a78bfa)
![Throughput](https://img.shields.io/badge/Throughput-3%2C567_QPS-fb923c)
![SDKs](https://img.shields.io/badge/SDK-Python%20%7C%20Go%20%7C%20TS%20%7C%20Rust%20%7C%20C%2B%2B-38bdf8)

</div>

---

## Highlights

- **Pure JEPA Architecture (Zero Autoregressive Decoding)**: Encodes candidate decision menus **once offline** onto a unit hypersphere ($Z_C$) and predicts the target latent in a single encoder–predictor forward pass — eliminating multi-second token generation, JSON schema drift, and per-request schema cross-encoding (**up to 512× faster** CPU routing than causal-LM decision heads, constant-time scaling from 2 to 255 options).
- **Self-hosted & zero API cost**: Runs locally from **63.5 MiB** (`Nano`, EN+ZH, **82.11%** Hyb) and **200.2 MiB** (`Pro`, multilingual + native multimodal + **256K RoPE**, **83.75%**) to **327.3 MiB** (`Ultra`, `Q4_g64` Harrier-0.6B + **32K RoPE**, **85.95%** Hyb / **87.67%** OOD / **80.04%** zero-shot `FPB`), vs. closed cloud APIs (`$0.042/1M` tokens).
- **Blazing latency & throughput (A100-80GB, cached $Z_C$)**:
  - `Nano`: **`9.35 ms` P50 / `9.79 ms` P95** (`bs=1`), **`3,567.4 QPS`** (`0.28 ms/q`, `bs=32`)
  - `Pro`: **`11.48 ms` P50 / `11.79 ms` P95** (`torch.compile`, `bs=1`; eager `61.52 / 63.17 ms`), **`527.9 QPS`** (`1.89 ms/q`, `bs=32` w/ PR #238 Triton RoPE)
  - `Ultra`: **`40.83 ms` P50 / `43.53 ms` P95** (`bs=1`), **`785.9 QPS`** (`1.27 ms/q`, `bs=32`)
- **Calibrated probabilities (per-tier `T_opt`)**:
  - `Nano`: `T_opt=1.093` (`tau=0.05465`, `NLL 0.7405→0.7382`, `ECE-15 0.0712`)
  - `Pro`: `T_opt=1.265` (`tau=0.06325`, `NLL 0.715→0.6937`, `ECE-15 0.0671→0.0616`, `sel50=89.96%`)
  - `Ultra`: `T_opt=1.171` (`tau=0.05855`, `NLL 0.6084→0.6011`, **`ECE-15 0.0743→0.0599`**, `sel50=87.09%`)
- **Full-lineup multilingual & multimodal**: `Nano` (`+23.1 MiB` opt. frozen `DINOv2-small` `Q8_0` 123k open-vocab bridge: **96.5% CIFAR-10 / 87.5% CIFAR-100 / 97.0% 4-frame video**), `Pro` (native **91.0% CIFAR-10 / 71.5% CIFAR-100 / 91.0% video**), and `Ultra` (`+23.7 MiB` opt. frozen `DINOv2-small` `Q8_0` 123k open-vocab bridge: **96.6% CIFAR-10 / 88.2% CIFAR-100 / 99.0% 4-frame video** + **87.67%** OOD).
- **Unified `sonicdecision-pack/v1` release (zero `.pt` files)**: every tier repo ships merged `backbone.safetensors`, `heads.safetensors`, optional `vision_bridge.safetensors`, `fp16/`, verified `onnx/heads.onnx` (+ `onnx/backbone.onnx` on Nano & Ultra), and `gguf/backbone-q8_0.gguf` (Ultra).

---

## Benchmark Comparison: SonicDecision vs. Jev 1.14 (Public Data)

<p align="center">
  <img src="assets/product_benchmark.png" width="96%" alt="SonicDecision 3+2 Lineup Full Benchmark Matrix"/>
</p>

<p align="center">
  <img src="assets/sonicdecision_vs_jev114_radar.png" width="84%" alt="SonicDecision vs. Original Jev & SonicJev-27B 10-Suite Radar"/>
</p>

<p align="center">
  <img src="assets/sonicdecision_pareto.png" width="88%" alt="SonicDecision Pareto Frontier: Accuracy vs. Footprint"/>
</p>

### Full Transparency Note: Zero-Shot vs. Supervised Adapter Routing

We **explicitly separate** our two evaluation regimes so readers can compare apples-to-apples without ambiguity:

1. **Strictly Zero-Shot / Unseen OOD** (no LoRA, no expert triggered; `MenuFamiliarityGate` cosine similarity `< 0.70` automatically falls back to the untouched frozen backbone):
   - Directly comparable to zero-shot general-purpose models like **Jev 1.14**.
2. **In-Domain Lightweight `ProtoMoE` Residual Experts** (6 pluggable `0.9–2.3 MiB` `Q8_0` experts per tier):
   - Trained **strictly on official public `train` splits** (and zero-leakage formal financial news `twitter-financial` + `FiQA-2018` with `0` overlap against `Financial PhraseBank`) with internal 85/15 early stopping — **zero test/eval/OOD leakage**.
   - Represents the clean System-1 architecture: 1 frozen backbone + prototype-gated lightweight heads + automatic calibrated escalation (`needs_escalation=True`, intercepting **99.6%** of out-of-capacity `WinoGrande` items at `p_max < 0.60`) to any System-2 LLM.

| Benchmark | Regime | `Nano`<br>(63.5 MiB, EN+ZH) | `Pro` ★<br>(200.2 MiB, ML+MM) | `Ultra` 🔥<br>(327.3 MiB, Q4 32K) | `Jev 1.14`<br>(Cloud API, ~92 ms)§ |
| --- | :---: | :---: | :---: | :---: | :---: |
| **GLUE-SST2** (OOD) | **Zero-Shot** | 83.5% | 82.5%‡ | **92.0%** | — |
| **DBpedia-14** (OOD) | **Zero-Shot** | 77.5% | 88.5%‡ | **93.5%**‡ | — |
| **GLUE-RTE** (OOD) | **Zero-Shot** | 50.0% | 52.0% | **77.5%**‡ | — |
| **JudgeBench** (350) | Zero-Shot / S2 | 57.4% (100% → S2) | **58.6%** (→ S2) | 54.6% (→ S2) | **78.6–83.8%** |
| **JevBench (hard)** (111) | Zero-Shot / Hyb* | 34.2% / **82.0%*** | 33.3% / **82.0%*** | 29.7% / **82.0%*** | **87.9–90.0%** |
| **Financial PhraseBank** | Zero-Shot / `fin`† | 65.6%† | 69.6%† | **80.0%** *(Zero-Shot!)* | 77.0% |
| **AG News** (7,600) | In-Domain `train` | 92.8% | 93.1% | **94.1%** | 91.0% (zero-shot) |
| **Banking77** (3,076) | In-Domain `train` | 91.5% | **93.5%** | 93.3% | 76.4–81.0% (zs) / 91.3–92.4% (fs) |
| **DAIR Emotion** (2,000) | In-Domain `train` | 74.1% | 79.8% | **87.1%** | 48.0% (open eval) |
| **MASSIVE 1.1** (5,948) | In-Domain `train` | 84.2% | 82.9% | **86.7%** | 81.7% |
| **RAGTruth** (2,700) | In-Domain `train` | 63.6% | **73.7%** | 69.0% (`ml=1024`) | **76.5–77.3+** |
| **WinoGrande** (1,267) | Escalated (`p<0.60`) | 49.4% (93.4% → S2) | 50.4% (99.6% → S2) | **61.4%** *(ZS, → S2)* | **91.4–97.5%** |
| **BBH** (687) | +Symbolic `<0.1 ms` | 85.9% | **87.5%** | 86.0% | — |

*\*Optional System-2 hybrid escalation: only **0.46%** of requests (`JevBench-111`) escalate to `Qwen3-32B` Thinking + 2-shot Mini-Cookbook (`91/111 = 82.0%`); 99.54% stay on the local System-1 model.*  
*†Zero-leakage `fin` `ProtoMoE` expert (`+0.89 MiB` for `Nano` → `65.61%`, `+1.14 MiB` for `Pro` → `69.57%` single-pass) trained on formal `twitter-financial-news-sentiment` + `FiQA-2018` (`5,413` rows, `0` overlap with `Financial PhraseBank`). `Ultra` hits **80.04%** strictly zero-shot!*  
*‡Zero-training `sinkhorn_uniform` lifts unseen OOD to **74.33%** (`Pro`) and **87.67%** (`Ultra`, raw `86.17%`).*  
*§`Jev 1.14` figures are sourced from public vendor disclosures, arXiv evaluations, and open community benchmarks (`jev-benchmarks`, Scale AI Labs, Artificial Analysis) under different prompt/shot harnesses.*

---

## Model Lineup & Deployment Artifacts

All final release artifacts are hosted cleanly (zero historical ablations or datasets) under **`agentex-ai/SonicDecision`** (HuggingFace) and **`agentex/SonicDecision`** (ModelScope):

| Directory | Tier | Architecture | Footprint | Context (Native / Chunked) | P50 / P95 (`bs=1`) | QPS (`bs=32`) | 24,245 +Sym / Hyb | Unseen OOD (600) |
| --- | --- | --- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`ultra/`** | **`Ultra`** 🔥 | `Harrier-OSS-v1-0.6B` **`Q4_g64`** + `Q8_0` `ProtoMoE` *(opt. `+23.7 MiB` `DINOv2-small` → `96.6%` CIFAR-10 / `88.2%` CIFAR-100 / `99%` video)* | **~327.3 MiB**<br>*(351.0 w/ Vis)* | **32K** / 256K+ | 40.83 / 43.53 ms | **785.9** (`1.27 ms/q`) | **85.71%** *(85.95% Hyb)* | **87.67%** *(86.17% raw)* |
| **`pro/`** | **`Pro`** ★ | `WorldSeek-Embedding-Mini` + 6 `Q8_0` `ProtoMoE` (ML + Native MM) | **200.17 MiB** | **256K** RoPE | 11.48 / 11.79 ms*<br>*(eager 61.5/63.2)* | **527.9** (`1.89 ms/q`) | **83.75%** | **74.33%** |
| **`nano/`** | **`Nano`** | Pruned `multilingual-e5-small` `Q8_0` + 6 `ProtoMoE` (**EN+ZH**; *opt. `+23.1 MiB` `DINOv2-small` → `96.5%` CIFAR-10 / `87.5%` CIFAR-100 / `97%` video*) | **63.53 MiB**<br>*(86.6 w/ Vis)* | 512 / **8K–64K** | **9.35 / 9.79 ms** | **3,567.4** (`0.28 ms/q`) | **81.89%** *(82.11% Hyb)* | **70.33%** |

### Long-Context Strategy & Universal Calibrated Confidence

- **Hierarchical Long-Context (`8K → 256K+`)**:
  - Short inputs within each tier's native window (`Nano`: `512`, `Ultra`: `32K`, `Pro`: `256K`) run in a single pass.
  - Longer inputs automatically engage **Menu-Aware Attention Chunk Pooling** inside all 5 SDKs (`w = softmax(max_c(chunks @ Z_C.T) / 0.05)`), scaling linearly $O(L)$ with constant memory and zero needle-in-a-haystack mean dilution.
- **Universal Confidence & System-2 Escalation (Every Tier, Every Primitive)**:
  - Every `noul`, `choice`, `score`, and `batch` call across `Nano`, `Pro`, and `Ultra` returns calibrated `probs`, `confidence = max(probs)`, `margin = top1 - top2`, and `needs_escalation` (default `confidence < 0.60` or `margin < 0.08`).
  - With zero hardcoded task rules, `p_max < 0.60` automatically escalates **93.4%** (`Nano`) / **99.6%** (`Pro`) of out-of-capacity `WinoGrande` items and **100.0%** (`Nano`) of `JudgeBench` items to an upstream System-2 LLM.

---

## Unified `sonicdecision-pack/v1` & Multi-Framework Compatibility

Encoder and decision head are fully decoupled:

```
Text / Image → [Any Embedder Backend] → (z_x, Z_C) → MenuFamiliarityGate → onnx/heads.onnx / Zero-Shot → Temp-Scaled Softmax
```

| Framework | `Nano` (`e5-small` BERT, 63.5 MiB) | `Pro` / `Ultra` (`WorldSeek` / `Harrier` + `ProtoMoE`) |
| --- | :---: | :---: |
| **Native `safetensors`** (PyTorch / Rust `candle`) | ✅ | ✅ |
| **`ONNX`** (`onnxruntime` / Go / Node / WebGPU) | ✅ (`Nano` & `Ultra` `onnx/backbone.onnx`) | ✅ (`onnx/heads.onnx` on all 3 tiers) |
| **BERT Frameworks** (e.g., Go `cybertron`, `candle`, HF) | ✅ (100% BERT / XLM-R compatible) | Via `ONNX` or sidecar |
| **`GGUF`** (`llama.cpp` / `go-llama.cpp`) | ✅ (`convert_hf_to_gguf`) | Head stays external |

---

## 5-Language SDK & 4 Core Primitives

All 5 SDKs (`sdk/python`, `sdk/go`, `sdk/ts`, `sdk/rust`, `sdk/cpp` — hosted at [github.com/agentex-ai/SonicDecision](https://github.com/agentex-ai/SonicDecision)) share the exact same contract:

- **`noul(context, question)`** — True/False gating with calibrated `prob_true`, `prob_false`, `confidence`, and `needs_escalation`.
- **`choice(prompt, candidates[2..255])`** — Multi-choice routing returning full `probs` distribution & `best_index`.
- **`score(prompt, levels[2..10])`** — Ordinal scoring returning `expected_score` and per-level probabilities.
- **`batch(context, questions[])`** — Encodes the shared context/image **once** and evaluates all questions in parallel.

### Python Quickstart

```python
from sonicdecision import SonicDecisionClient, BatchQuestion

client = SonicDecisionClient("SonicDecision-Pro", embedder=my_embedder, use_onnx_heads=True)

# 1. Boolean gating (noul)
r_bool = client.noul(context, "Does the response contain hallucinations?")

# 2. Multi-choice routing (choice, 2-255 candidates)
r_cls = client.choice(prompt, [("World", "World news"), ("Sports", "Sports"), ("Business", "Business"), ("Sci/Tech", "Tech")])

# 3. Ordinal scoring (score, 2-10 levels)
r_score = client.score(prompt, [(1, "Poor"), (2, "Fair"), (3, "Good"), (4, "Very Good"), (5, "Excellent")])

# 4. Shared-context parallel batch
r_batch = client.batch(context, [
    BatchQuestion(kind="noul", id="halluc", question="Any unsupported claims?"),
    BatchQuestion(kind="choice", id="topic", candidates=[("tech", "Technology"), ("fin", "Finance")]),
])
```

---

## Agent Skill (`SKILL.md`)

Give your coding agent (Antigravity, Claude Code, Cursor, Codex) exact SonicDecision constants, `sonicdecision-pack/v1` contracts, and System-2 escalation patterns:

```bash
npx skills add agentex-ai/SonicDecision
```

See [`skills/sonicdecision/SKILL.md`](skills/sonicdecision/SKILL.md).

---

## Citation

If you use **SonicDecision** models, SDKs, or benchmarks in your research or production systems, please cite:

```bibtex
@misc{zhang2026sonicdecision,
  title        = {SonicDecision: Ultra-Compact Calibrated Multilingual Latent Decision Routing with System-1/2 Escalation},
  author       = {Wei Zhang},
  year         = {2026},
  howpublished = {\url{https://github.com/agentex-ai/SonicDecision}},
  note         = {Models available on HuggingFace (\url{https://huggingface.co/agentex-ai}) and ModelScope (\url{https://modelscope.cn/organization/agentex})}
}
```

---

## License

Apache 2.0.
