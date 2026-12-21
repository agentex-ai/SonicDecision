# 3-Tier Model Lineup

Every SonicDecision tier is published as its own standalone repository on both **HuggingFace** and **ModelScope**, using the unified **`sonicdecision-pack/v1`** release format (**zero `.pt` files**).

## Tier Comparison

| Tier | Footprint | Backbone | Native Context | Full Jev (`24,245`) | Unseen OOD (`600`) | Image (`CIFAR-100`) | Video (`4-Frame`) | Repositories |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **SonicDecision-Nano** | **`63.5 MiB`** (`+23.1` vis) | Vocab-pruned `multilingual-e5-small` (`100k` EN+ZH, `Q8_0`) | `512` (`64K` chunked) | `82.11%` | `70.33%` | `96.5%` C10 / `87.5%` C100 | `97.0%` | [HF](https://huggingface.co/agentex-ai/SonicDecision-Nano) · [MS](https://modelscope.cn/models/agentex/SonicDecision-Nano) |
| **SonicDecision-Pro** ★ | **`200.2 MiB`** (native MM) | Frozen `WorldSeek-Embedding-Mini` + `ProtoMoE` | **`262,144` (256K)** | `83.75%` | `74.33%` | `71.5%` | `91.0%` | [HF](https://huggingface.co/agentex-ai/SonicDecision-Pro) · [MS](https://modelscope.cn/models/agentex/SonicDecision-Pro) |
| **SonicDecision-Ultra** 🔥 | **`327.3 MiB`** (`+23.7` vis) | `harrier-oss-v1-0.6b` (`Q4_g64`) + Champion `ProtoMoE` | **`32,768` (32K)** (`256K` chunked) | **`85.95%`** | **`87.67%`** | **`96.6%` C10 / `88.2%` C100** | **`99.0%`** | [HF](https://huggingface.co/agentex-ai/SonicDecision-Ultra) · [MS](https://modelscope.cn/models/agentex/SonicDecision-Ultra) |

## Which Tier Should I Choose?

- **Choose `Nano`** for CPU-only microservices, edge devices, browser WASM (`onnxruntime-web`), Go BERT frameworks (`cybertron`), or ultra-high throughput (**`3,567 QPS`**, **`9.35 ms` P50**).
- **Choose `Pro`** when you need **native `256K` single-pass context** (long legal/RAG documents) or **native end-to-end multimodal** encoding in one 200 MiB package.
- **Choose `Ultra`** when you want **maximum accuracy (`85.95%` full Jev, `80.04%` pure zero-shot Financial PhraseBank)**, **highest unseen OOD generalization (`87.67%`)**, **lowest calibration error (`ECE-15 = 0.0599`)**, or **`GGUF` (`llama.cpp`)** deployment.

## Unified `sonicdecision-pack/v1` Directory Layout

All three repositories share the same clean, zero-pickle directory layout:

```text
SonicDecision-{Nano,Pro,Ultra}/
├── README.md / README_zh.md
├── config.json                  # Standard HuggingFace model config
├── manifest.json                # Calibration (T_opt, effective_tau), gate_thr, ctx
├── tokenizer.json               # Tokenizer (+ tokenizer_config.json)
├── eval_report.json             # Verified benchmark report
├── backbone.safetensors         # Quantized production backbone (Nano Q8 / Pro FP16 / Ultra Q4_g64)
├── heads.safetensors            # All ProtoMoE experts + prototypes merged into ONE file
├── vision_bridge.safetensors    # Optional vision plugin (DINOv2-small + proj on Nano/Ultra)
├── fp16/
│   ├── backbone.safetensors     # Unquantized FP16 backbone for fine-tuning / re-quantization
│   └── heads.safetensors        # Unquantized FP16 ProtoMoE heads
├── onnx/
│   ├── backbone_q8.onnx         # Compact WebGPU/edge ONNX (Nano 57.8 MiB / Pro 597.5 MiB)
│   ├── backbone_q4.onnx         # Single-file MatMulNBits Q4 + INT8 embed ONNX (Ultra 373.5 MiB, zero WebGPU NaN)
│   └── heads.onnx               # Unified ProtoMoE routing + expert graph (all 3 tiers)
├── ncnn/
│   ├── backbone.ncnn.{param,bin}# Mobile Android/iOS ncnn backbone (Nano, 114.4 MiB FP16)
│   └── heads.ncnn.{param,bin}   # Mobile Android/iOS ncnn ProtoMoE heads (Nano, 10.7 MiB FP16)
├── gguf/
│   └── backbone-q8_0.gguf       # llama.cpp GGUF backbone (Ultra, 609.8 MiB)
└── assets/                      # 6 EN/ZH benchmark charts
```
