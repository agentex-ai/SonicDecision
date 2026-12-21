---
title: SonicDecision Demo
emoji: ⚡
colorFrom: indigo
colorTo: cyan
sdk: gradio
sdk_version: 5.20.0
app_file: app.py
pinned: false
short_description: Bilingual System-1 Text, Image & Video Decision Router (Nano 86.6 MiB)
---

# ⚡ SonicDecision — Interactive System-1 Demo

Live CPU demo powered by **`agentex-ai/SonicDecision-Nano`** (`63.5 MiB` text + `23.1 MiB` `DINOv2-small` vision bridge, `sonicdecision-pack/v1`):

- **Text Decision (`Choice` / `Noul` / `Score`)**: Bilingual EN+ZH classification with ProtoMoE routing, calibrated confidence (`T_opt = 1.093`), margin, and automatic **System-2 Escalation** (`p_max < 0.60`).
- **Image Zero-Shot**: Upload any image or try bundled presets with arbitrary EN/ZH candidate menus via the frozen `DINOv2-small` (`Q8_0`) vision bridge.
- **Video 4-Frame Classification**: Uniform 4-frame keyframe extraction + temporal pooling into the shared bilingual decision space.
- **Batch Multi-Question**: Evaluate multiple independent `Noul` / `Choice` / `Score` questions against one shared context in a single pass.

### Model Family & SDKs
- **Nano (`63.5 MiB`)**: [agentex-ai/SonicDecision-Nano](https://huggingface.co/agentex-ai/SonicDecision-Nano)
- **Pro (`200.2 MiB`, 256K ctx)**: [agentex-ai/SonicDecision-Pro](https://huggingface.co/agentex-ai/SonicDecision-Pro)
- **Ultra (`327.3 MiB`, 85.95% acc)**: [agentex-ai/SonicDecision-Ultra](https://huggingface.co/agentex-ai/SonicDecision-Ultra)
- **5-Language SDKs (Python / Go / TS / Rust / C++)**: [github.com/agentex-ai/SonicDecision](https://github.com/agentex-ai/SonicDecision)
