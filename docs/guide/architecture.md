# Architecture & Calibration

SonicDecision is built on a **Pure JEPA (Joint-Embedding Predictive Architecture)** paired with a **calibrated System-1 / System-2 cascade**.

## Why Pure JEPA?

Unlike autoregressive SLMs or causal-LM decision heads (which re-encode the entire candidate schema on every request over a 150K–250K vocabulary and suffer multi-second decoding or JSON format drift), **SonicDecision** operates purely in a shared unit-hypersphere latent space:

- **Encode menus once offline**: Candidate options $C = \{c_1, \dots, c_K\}$ (`2–255` choices) are embedded once into cached unit vectors $Z_C$.
- **Single-pass latent prediction**: Each incoming request (text, image, or 4-frame video) runs **one** encoder–predictor forward pass ($z_x \to q$) and scores all $K$ candidates via a single dot product $q^\top Z_C / \tau_{\text{eff}}$.
- **Zero autoregressive decoding & up to 512× speedup**: No token-by-token generation, zero schema hallucination, and near-constant latency whether routing across 2 or 255 options (**`9.35 ms` P50** / **`3,567.4 QPS`** on `Nano`).

## End-to-End Decision Pipeline

```text
Input (Text / Image / 4-Frame Video)
  │
  ▼
[Backbone Embedder: Nano E5 / Pro WorldSeek / Ultra Harrier-0.6B]
  │   (Native 512 / 256K / 32K RoPE + Menu-Aware Chunk Attention up to 256K+)
  ▼
Normalized Query Embedding (z_x) + Cached Menu Embeddings (Z_C)
  │
  ▼
[MenuFamiliarityGate]  ── sim(μ_C, train_protos) ≥ gate_thr? ──┐
  │                                                            │
  │ YES (Familiar Domain)                                      │ NO (Unseen OOD Menu)
  ▼                                                            ▼
[ProtoMoE Residual Expert]                             [Pure Zero-Shot Cosine]
  │                                                            │
  └──────────────────────────┬─────────────────────────────────┘
                             ▼
            [Per-Tier Temperature Softmax (effective_tau)]
                             │
                             ▼
       { choice, probs, confidence (p_max), margin, route }
                             │
                confidence < escalation_threshold?
                    ├── NO  ──► ✅ System-1 Fast Path (9–40 ms)
                    └── YES ──► ⚠️ Escalate to System-2 LLM
```

## 1. MenuFamiliarityGate & ProtoMoE

- Instead of modifying the frozen multilingual backbone (which would cause catastrophic forgetting on unseen zero-shot menus), SonicDecision attaches compact **residual ProtoMoE heads** (`5.3 – 25.1 MiB` in `Q8_0`).
- Given any candidate menu $C$, the gate computes the cosine similarity between the normalized menu centroid $\mu_C$ and stored training domain prototypes (`meta.train_protos`).
- **Familiar menus** (`gate_sim >= gate_thr`) route through their specialized residual expert; **strictly unseen OOD menus** bypass the experts cleanly and fall back to pure zero-shot cosine matching (`Ultra` achieves **87.67%** OOD!).
- On anisotropic E5 spaces (`Nano`), `gate_thr = 0.99` cleanly separates all 6 familiar domains (`0.99999+`) from unseen OOD menus (`0.877–0.954`).

## 2. Per-Tier Temperature Calibration & System-2 Escalation

Every SonicDecision call returns:
- `confidence` (`p_max`): calibrated top-1 probability using per-tier fitted `T_opt` (`Nano 1.093`, `Pro 1.265`, `Ultra 1.171`).
- `margin`: gap between top-1 and top-2 probabilities.
- `needs_escalation`: `true` whenever `confidence < escalation_threshold` (default `0.60`).

On hard commonsense/reasoning benchmarks where tiny System-1 encoders should not guess (`WinoGrande`, `JudgeBench`), SonicDecision naturally produces low confidence and escalates **93.4% – 100%** of uncertain cases to System-2 while handling routine routing locally in milliseconds.

## 3. Long-Context Support (`8K → 256K`)

- **`Pro`**: Native **`262,144` (256K)** RoPE accelerated via **Unsloth PR #238 head-grouped Triton RoPE** (`ROPE_GROUP_SIZE=4`), boosting `bs=32` throughput from `493.9` to **`527.9 QPS`**.
- **`Ultra`**: Native **`32,768` (32K)** RoPE, seamlessly extended to **`256K`** via Menu-Aware Chunk Attention.
- **`Nano`**: Native `512` tokens, extended to **`8K–64K`** via **Menu-Aware Attention Chunk Pooling** built directly into all 5 SDKs (weighting chunks by maximum salience against the candidate menu $Z_C$).

## 4. Multimodal Vision Bridge (`DINOv2-small`)

- **`Pro`** includes a native lightweight vision tower (`1.98 MiB` `vision_bridge.safetensors`) delivering **91.0% CIFAR-10 / 71.5% CIFAR-100 / 91.0% 4-frame video**.
- **`Nano`** and **`Ultra`** support an optional **`+23 MiB` frozen `DINOv2-small` (`Q8_0`) + 2-layer open-vocabulary projection head** (`vision_bridge.safetensors`, aligned across 123k multi-source images: CIFAR-100, CIFAR-10, Tiny-ImageNet, Food-101, and Flickr8k), mapping single images or 4 uniformly sampled video frames directly into the bilingual text space (**96.5%–96.6% CIFAR-10**, **87.5%–88.2% CIFAR-100**, **97.0%–99.0% 4-frame video**).
