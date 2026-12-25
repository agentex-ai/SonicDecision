---
title: SonicDecision Demo
emoji: ⚡
colorFrom: indigo
colorTo: blue
sdk: gradio
sdk_version: 5.20.0
app_file: app.py
pinned: false
short_description: Pure-JEPA Multilingual Text, Image & Video Decision Router
---

# ⚡ SonicDecision — Interactive System-1 Demo

Live CPU demo powered by **`SonicDecision`** (Pure-JEPA Multilingual System-1 Decision Router, `sonicdecision-pack/v1`):

- **Text Decision (`Choice` / `Noul` / `Score`)**: Multilingual EN+ZH+ classification with ProtoMoE routing, calibrated confidence (`T_opt`), pairwise margin (`p12`), and automatic **K-Adaptive System-2 Escalation** (`0.60` for `K=2`/Noul, auto-adjusted for `K≥3` & ordinal `Score`). Supports switching between `Nano`, `Pro`, and `Ultra`.
- **Image Zero-Shot**: Upload any image or try bundled presets with arbitrary EN/ZH candidate menus via the open-vocabulary `DINOv2-small` (`Q8_0`) vision bridge (`96.5%` CIFAR-10 / `87.5%` CIFAR-100).
- **Video 4-Frame Classification**: Uniform 4-frame keyframe extraction + temporal pooling into the shared multilingual decision space (`97.0%–99.0%`).
- **Batch Multi-Question**: Evaluate multiple independent `Noul` / `Choice` / `Score` questions against one shared context in a single pass.

### Model Family, Docs & SDKs
- **Docs (EN / 中文)**: [sonicdecision-docs.vercel.app](https://sonicdecision-docs.vercel.app)
- **Nano (`63.5 MiB`)**: [ModelScope](https://modelscope.cn/models/agentex/SonicDecision-Nano) · [HuggingFace](https://huggingface.co/agentex-ai/SonicDecision-Nano)
- **Pro (`200.2 MiB`, 256K ctx)**: [ModelScope](https://modelscope.cn/models/agentex/SonicDecision-Pro) · [HuggingFace](https://huggingface.co/agentex-ai/SonicDecision-Pro)
- **Ultra (`327.3 MiB`, 85.95% acc)**: [ModelScope](https://modelscope.cn/models/agentex/SonicDecision-Ultra) · [HuggingFace](https://huggingface.co/agentex-ai/SonicDecision-Ultra)
- **5-Language SDKs (Python / Go / TS / Rust / C++)**: [github.com/agentex-ai/SonicDecision](https://github.com/agentex-ai/SonicDecision)
