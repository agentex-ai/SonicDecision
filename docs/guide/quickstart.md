# Quickstart

Get **SonicDecision** running locally in under 60 seconds with zero cloud API fees.

## 1. Try the Live Demos First

- **Full Interactive Demo (Text + Image + Video on Free CPU)**: [ModelScope Studio (`agentex/SonicDecision-Demo`)](https://modelscope.cn/studios/agentex/SonicDecision-Demo)
- **Zero-Server Browser Demo (`onnxruntime-web` WASM)**: [HuggingFace Static Space (`agentex-ai/SonicDecision-Demo`)](https://huggingface.co/spaces/agentex-ai/SonicDecision-Demo)

## 2. Download a Model Pack

Pick the tier that fits your latency, memory, and context budget:

::: code-group

```bash [HuggingFace CLI]
# Ultra-fast edge / CPU (63.5 MiB text + 23.1 MiB optional vision)
hf download agentex-ai/SonicDecision-Nano --local-dir ./SonicDecision-Nano

# Native 256K context & native multimodal (200.2 MiB)
hf download agentex-ai/SonicDecision-Pro --local-dir ./SonicDecision-Pro

# Maximum accuracy & OOD generalization (327.3 MiB Q4_g64)
hf download agentex-ai/SonicDecision-Ultra --local-dir ./SonicDecision-Ultra
```

```python [Python (HF Hub)]
from huggingface_hub import snapshot_download

pack_dir = snapshot_download("agentex-ai/SonicDecision-Nano")
```

```python [Python (ModelScope)]
from modelscope.hub.snapshot_download import snapshot_download

pack_dir = snapshot_download("agentex/SonicDecision-Nano")
```

:::

## 3. Run Your First Decision (Python)

```bash
pip install numpy safetensors onnxruntime transformers huggingface_hub
```

```python
from sonicdecision import SonicDecisionClient, BatchQuestion

client = SonicDecisionClient(
    pack_dir="./SonicDecision-Nano",
    embedder=my_embedder,       # wraps onnx/backbone.onnx, PyTorch, or GGUF
    use_onnx_heads=True,
    escalation_threshold=0.60,  # escalate when calibrated p_max < 0.60
)

# Choice (2–255 arbitrary EN/ZH options)
res = client.choice(
    "帮我定一个明天早上七点半的闹钟",
    [
        ("play_music", "播放音乐 (play_music)"),
        ("weather", "查询天气 (weather_query)"),
        ("alarm_set", "设置闹钟 (alarm_set)"),
    ],
)
print(res.choice, res.confidence, res.margin, res.needs_escalation)
```

## Next Steps

- Compare tiers and inspect the `sonicdecision-pack/v1` file layout in [3-Tier Model Lineup](/guide/models).
- Explore verified accuracy, latency, and calibration numbers in [Benchmarks & Latency](/guide/benchmarks).
- Integrate into your stack with our [5-Language SDKs](/sdk/overview).

## Citation

```bibtex
@misc{zhang2026sonicdecision,
  title        = {SonicDecision: Ultra-Compact Calibrated Bilingual Latent Decision Routing with System-1/2 Escalation},
  author       = {Wei Zhang},
  year         = {2026},
  howpublished = {\url{https://github.com/agentex-ai/SonicDecision}},
  note         = {Models available on HuggingFace (\url{https://huggingface.co/agentex-ai}) and ModelScope (\url{https://modelscope.cn/organization/agentex})}
}
```
