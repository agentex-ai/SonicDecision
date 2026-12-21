---
layout: home

hero:
  name: "SonicDecision"
  text: "Ultra-Compact Multilingual System-1 Decision Models"
  tagline: "Pure JEPA Latent Decision Routing (Zero Autoregressive Decoding) · 63.5 – 327.3 MiB · Up to 85.95% on 24,245 Benchmarks · 87.67% OOD · 3,567 QPS"
  image:
    src: /logo.png
    alt: SonicDecision Logo
  actions:
    - theme: brand
      text: ⚡ Quickstart
      link: /guide/quickstart
    - theme: alt
      text: 📊 Benchmarks
      link: /guide/benchmarks
    - theme: alt
      text: 🎬 Live Demo (ModelScope)
      link: https://modelscope.cn/studios/agentex/SonicDecision-Demo
    - theme: alt
      text: GitHub
      link: https://github.com/agentex-ai/SonicDecision

features:
  - icon: 🧠
    title: Pure JEPA Architecture (Zero Decoding)
    details: Candidate menus are encoded once offline onto a unit hypersphere; requests route in a single latent predictor pass—eliminating autoregressive token latency and JSON drift (up to 512× faster than causal-LM decision heads).
  - icon: ⚡
    title: 3-Tier Lineup (63.5 – 327.3 MiB)
    details: Choose Nano (63.5 MiB, 9.35 ms P50, 3,567 QPS), Pro (200.2 MiB, native 256K RoPE & multimodal), or Ultra (327.3 MiB Q4_g64, 85.95% acc & 87.67% OOD).
  - icon: 🎯
    title: Calibrated System-2 Escalation
    details: Per-tier temperature calibration (ECE-15 down to 0.0599) returns confidence (p_max) and margin on every call, automatically escalating uncertain cases (p_max < 0.60) to System-2 LLMs.
  - icon: 🖼️
    title: Full Multimodal (Text + Image + Video)
    details: Up to 86.71% full CIFAR-100 and 99.0% 4-frame video classification via Pro's native vision tower or Nano/Ultra's optional +23 MiB frozen DINOv2-small bridge.
  - icon: 📦
    title: Unified sonicdecision-pack/v1
    details: Zero scattered .pt files. Every repo ships clean safetensors, FP16 weights, verified ONNX graphs, and GGUF (Ultra) for frictionless cross-runtime deployment.
  - icon: 📏
    title: Long-Context Ready (8K → 256K)
    details: Native 256K RoPE on Pro (accelerated with Unsloth PR #238 Triton RoPE), 32K RoPE on Ultra, and Menu-Aware Attention Chunk Pooling across all 5 SDKs.
  - icon: 🛠️
    title: 5-Language Zero-Bloat SDKs
    details: Consistent noul, choice (2–255), score (2–10), and parallel batch APIs in Python, Go, TypeScript/JS, Rust, and C++17.
---
