---
name: sonicdecision
description: Integrate, configure, and debug SonicDecision self-hosted multilingual System-1 decision-routing models (Nano EN+ZH / Pro & Ultra multilingual) across Python, Go, TypeScript, Rust, and C++ using the unified sonicdecision-pack/v1 format (safetensors, FP16, ONNX, GGUF). Use whenever building text classification, intent routing, RAG hallucination guardrails (noul), ordinal scoring (score), shared-context parallel batching, calibrated System-2 LLM escalation, or zero-shot image/video classification with SonicDecision.
---

# SonicDecision Integration Skill

Use this skill when writing or reviewing code that loads, runs, or routes decisions with **SonicDecision** (`agentex-ai/SonicDecision-{Nano,Pro,Ultra}` on HuggingFace or `agentex/SonicDecision-{Nano,Pro,Ultra}` on ModelScope).

## 1. Tier Selection & Exact Per-Tier Constants

Never guess calibration or gating hyperparameters — each tier has its own fitted constants in `manifest.json`:

| Tier | HF / MS Repo | Size | Native / Chunked Ctx | `gate_thr` | `T_opt` | `effective_tau` | Formats Shipped | Best For |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- | :--- |
| **Nano** | `agentex-ai/SonicDecision-Nano` | `63.5 MiB` (`+23.1` vis) | `512` / `64K` | **`0.99`** | `1.093` | **`0.05465`** | `safetensors`, `fp16/`, `onnx/` (`backbone` + `heads`) | CPU/edge, browser WASM, Go `cybertron`, `3,567 QPS` |
| **Pro** ★ | `agentex-ai/SonicDecision-Pro` | `200.2 MiB` (native MM) | **`262,144` (256K)** | **`0.90`** | `1.265` | **`0.06325`** | `safetensors`, `fp16/`, `onnx/` (`heads` + `pair_scorer`) | Long docs (`256K` single-pass), native multimodal |
| **Ultra** 🔥 | `agentex-ai/SonicDecision-Ultra` | `327.3 MiB` (`+23.8` vis) | **`32,768`** / `256K` | **`0.90`** | `1.171` | **`0.05855`** | `safetensors`, `fp16/`, `onnx/`, **`gguf/backbone-q8_0.gguf`** | Max accuracy (`85.95%`), OOD (`87.67%`), `llama.cpp` |

> **Critical**: `Nano` uses an anisotropic E5 embedding space — **`gate_thr` MUST be `0.99`** (setting `0.90` causes false expert routing on OOD menus like DBpedia-14 and degrades accuracy).

## 2. Unified `sonicdecision-pack/v1` File Contract (Zero `.pt` Files)

All three model repos share the exact same layout — never look for legacy `.pt` or `pilot_pack/` files:

```text
SonicDecision-{Nano,Pro,Ultra}/
├── config.json / manifest.json / tokenizer.json / tokenizer_config.json
├── backbone.safetensors        # Quantized production backbone (Nano Q8 / Pro FP16 / Ultra Q4_g64)
├── heads.safetensors           # ALL ProtoMoE experts + meta.train_protos merged into 1 file
├── vision_bridge.safetensors   # Optional vision plugin (DINOv2-small + proj on Nano/Ultra; native on Pro)
├── fp16/{backbone,heads}.safetensors
├── onnx/{backbone,heads}.onnx  # Pro ships onnx/heads.onnx + onnx/pair_scorer.onnx
└── gguf/backbone-q8_0.gguf     # Ultra only
```

## 3. Mandatory Runtime Gotchas

### A. Nano Vocab-Pruning `keep_ids` Remapping (ONNX / `backbone.safetensors`)
`SonicDecision-Nano` prunes `intfloat/multilingual-e5-small` from `250,037` to `100,213` EN+ZH tokens. Before feeding `input_ids` into `onnx/backbone.onnx`:
1. Read `keep_ids` from `backbone.safetensors` safetensors metadata (`json.loads(sf.metadata()["meta"])["keep_ids"]`).
2. Build a lookup table `id_map = np.full(250037, 3, dtype=np.int64); id_map[keep_ids] = np.arange(len(keep_ids))` and remap `input_ids = id_map[input_ids]`.
3. Prefix texts with `"query: "` (for both queries and zero-shot labels unless matching E5 asymmetric retrieval).

### B. ONNX Session I/O Signatures
- `onnx/backbone.onnx` (Nano & Ultra): inputs `input_ids: int64[B, S]`, `attention_mask: int64[B, S]` → output `embedding: float32[B, D]` (L2-normalized).
- `onnx/heads.onnx` (Nano & Ultra): inputs `z: float32[B, D]`, `menu_proto: float32[B, D]` → output `z_out: float32[B, D]` (L2-normalized).
- `onnx/heads.onnx` (Pro): inputs `sx: float32[B, 768]`, `mu_c: float32[B, 768]` → outputs `q`, `gate_sim`, `route_idx`.

### C. `vision_bridge.safetensors` Q8_0 Dequantization & 4-Frame Video Pooling (Nano & Ultra)
- Quantized weights are stored as paired keys `<name>.weight.q` (`int8 [out, in]`) and `<name>.weight.s` (`float16 [out, 1]`). Dequantize with `w = q.float() * s.float()`.
- Prefixes: `dino.*` (`facebook/dinov2-small`, `image_size=518`, `patch_size=14`, `hidden_size=384`) and `proj.*` (`LayerNorm(768) -> Linear(768, 1024) -> GELU -> Dropout -> LayerNorm(1024) -> Linear(1024, 384)`).
- Feature extraction: concatenate `[cls_token, patch_tokens.mean(dim=1)]` (`768`-d) → `proj.net(feat)` → L2-normalize.
- **Video**: uniformly sample `4` keyframes (`np.linspace(0, total-1, 4, dtype=int)`), encode each frame, mean-pool, and L2-normalize into the shared text space. Score with `tau = 0.05` (matching the base JEPA `1/20` scale for strong cross-lingual image/video margins) and `use_heads = False`.

## 4. Universal Decision Primitives & System-2 Escalation

Every SDK (`sdk/{python,go,ts,rust,cpp}`) exposes 4 primitives and returns calibrated `confidence` (`p_max`), `margin` (`top1 - top2`), `route` (`expert:<slot>` | `zeroshot`), `gate_sim`, and `needs_escalation`:

- `SonicDecisionClient(pack_dir, embedder, use_onnx_heads=True, escalation_threshold=0.60)`
- `client.choice(prompt, [(key, text), ...])` → winning key is **`res.choice`** (not `res.route`!)
- `client.noul(context, question="")` → boolean decision is **`res.value`** (`prob_true`, `prob_false`)
- `client.score(prompt, [(level_num, text), ...])` → **`res.expected_score`**, `res.best_level`
- `client.batch(context, [BatchQuestion(...), ...])` → single context encode for parallel evaluation

```python
from sonicdecision import SonicDecisionClient

client = SonicDecisionClient(
    pack_dir="./SonicDecision-Nano",
    embedder=my_embedder,
    use_onnx_heads=True,
    escalation_threshold=0.60,  # Default S2 escalation threshold
)

res = client.choice(prompt, [("billing", "Billing refund"), ("tech", "Technical support")])
if res.needs_escalation:  # Automatically catches >93% WinoGrande / 100% JudgeBench ambiguity
    decision = call_system2_llm(prompt, candidates)
else:
    decision = res.choice  # res.route is the internal expert/zeroshot route

guard = client.noul(context, "Does the answer contain unsupported claims?")
is_hallucinated = guard.value if not guard.needs_escalation else call_system2_llm_bool(context)
```

- **Cardinality-Aware Escalation (Production / Demo Best Practice)**: Keep `noul` and binary `K = 2` choices strictly at `p_max >= 0.60` (preserving `93.4%–99.6%` WinoGrande & `100%` JudgeBench interception). For `K >= 3` open-vocabulary menus, scale the floor via equal-odds `max(0.15, R / (R + K - 1))` (`R = 1.50` at `0.60`) paired with partition-invariant pairwise confidence `p1 / (p1 + p2) >= pair_thr` (`0.60` Ultra / expert routes; `0.58` Nano/Pro text zero-shot; `0.53` cross-lingual `vision:` / `video:` zero-shot). For `score` (`K >= 3`), also allow adjacent top-2 concentration `p1 + p2 >= 2R / (2R + K - 2)` when `|idx1 - idx2| == 1`.
- **Long Context (`8K–256K`)**: Prompts exceeding `single_pass_max_chars` automatically switch to **Menu-Aware Attention Chunk Pooling** (salience-weighted over chunks against candidate menu embeddings `Z_C`). Never truncate long prompts blindly when using `Nano`.
- **China Mainland / ModelScope Deployments**: Load from `modelscope.hub.snapshot_download("agentex/SonicDecision-Nano")` with `MODELSCOPE_API_TOKEN` before falling back to HuggingFace.
