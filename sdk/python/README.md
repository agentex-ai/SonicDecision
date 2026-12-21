# SonicDecision Python SDK

Lightweight Python client for **`sonicdecision-pack/v1`** (`SonicDecision-Nano`, `SonicDecision-Pro`, `SonicDecision-Ultra`) supporting `noul`, `choice` (2–255 options), `score` (2–10 ordinal levels), and shared-context parallel `batch`, with calibrated confidence (`T_opt`) and automatic **System-2 Escalation**.

## Installation

```bash
pip install numpy safetensors onnxruntime huggingface_hub transformers
```

Copy [`sonicdecision.py`](./sonicdecision.py) into your project or add `sdk/python` to `PYTHONPATH`.

## Download a Model Pack

```python
from huggingface_hub import snapshot_download

pack_dir = snapshot_download("agentex-ai/SonicDecision-Nano")   # 63.5 MiB (or Pro / Ultra)
```

## Quickstart

```python
import numpy as np
from sonicdecision import SonicDecisionClient, EmbedderBackend, BatchQuestion


class MyEmbedder(EmbedderBackend):
    """Wrap any local ONNX, PyTorch, safetensors, or HTTP embedding backend."""
    def encode(self, texts, max_length=512) -> np.ndarray:
        # Return shape [len(texts), dim] float32 embeddings
        ...


client = SonicDecisionClient(
    pack_dir="SonicDecision-Nano",
    embedder=MyEmbedder(),
    use_onnx_heads=True,
    escalation_threshold=0.60,
)

# 1. Choice (2–255 arbitrary candidates, EN or 中文)
res = client.choice(
    "帮我定一个明天早上七点半的闹钟",
    [
        ("play_music", "播放音乐 (play_music)"),
        ("weather", "查询天气 (weather_query)"),
        ("alarm_set", "设置闹钟 (alarm_set)"),
    ],
)
print(res.choice, res.confidence, res.margin, res.route, res.needs_escalation)

# 2. Noul (True / False calibrated boolean gate)
noul = client.noul(
    "Context: The Eiffel Tower was built in 1889.\nClaim: It was built in 1925."
)
if noul.needs_escalation:
    # Route ambiguous cases (p_max < 0.60) to your System-2 LLM
    ...

# 3. Score (2–10 ordinal rating levels)
score = client.score(
    "Operating profit rose 18.4% YoY with record cloud margins.",
    [(1, "Strongly negative"), (3, "Neutral"), (5, "Strongly positive")],
)
print(score.expected_score, score.confidence)

# 4. Batch (encode shared context once -> evaluate multiple independent questions)
batch = client.batch(
    "Q3 cloud revenue beat estimates by 14%, while retail remained flat.",
    [
        BatchQuestion(kind="choice", id="topic", candidates=[("biz", "Business"), ("tech", "Sci/Tech")]),
        BatchQuestion(kind="noul", id="urgent", question="Is this an urgent outage?"),
    ],
)
```

## Key Features
- **Calibrated Confidence & Margin**: Every result exposes `confidence` (`p_max`), `margin` (`top1 - top2`), `route`, `gate_sim`, and `needs_escalation`.
- **Long Context (`8K–256K`)**: Prompts exceeding `single_pass_max_chars` automatically use **Menu-Aware Attention Chunk Pooling**.
- **Unified `onnx/heads.onnx`**: Loads `onnx/heads.onnx` (and legacy `pilot_heads.onnx`) via `onnxruntime` CPU with zero PyTorch dependency required for routing heads.
