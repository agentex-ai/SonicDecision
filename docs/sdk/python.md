# Python SDK

Source: [`sdk/python/sonicdecision.py`](https://github.com/agentex-ai/SonicDecision/blob/main/sdk/python/sonicdecision.py)

## Installation

```bash
pip install numpy safetensors onnxruntime huggingface_hub transformers
```

## Download a Model Pack

```python
from huggingface_hub import snapshot_download

pack_dir = snapshot_download("agentex-ai/SonicDecision-Nano")  # or Pro / Ultra
```

## Usage

```python
import numpy as np
from sonicdecision import SonicDecisionClient, EmbedderBackend, BatchQuestion


class MyEmbedder(EmbedderBackend):
    def encode(self, texts, max_length=512) -> np.ndarray:
        # Wrap onnx/backbone.onnx, PyTorch, or GGUF and return [N, dim] float32
        ...


client = SonicDecisionClient(
    pack_dir="SonicDecision-Nano",
    embedder=MyEmbedder(),
    use_onnx_heads=True,
    escalation_threshold=0.60,
)

# Choice (2–255 options)
res = client.choice(
    "帮我定一个明天早上七点半的闹钟",
    [("play_music", "播放音乐"), ("weather", "查询天气"), ("alarm_set", "设置闹钟")],
)
print(res.choice, res.confidence, res.margin, res.route, res.needs_escalation)

# Noul (True / False)
noul = client.noul("Context: The Eiffel Tower was built in 1889.\nClaim: It was built in 1925.")

# Score (2–10 ordinal levels)
sc = client.score("Operating profit rose 18.4% YoY.", [(1, "Negative"), (3, "Neutral"), (5, "Positive")])

# Batch (shared context encoded once)
batch = client.batch(
    "Q3 cloud revenue beat estimates by 14%.",
    [
        BatchQuestion(kind="choice", id="topic", candidates=[("biz", "Business"), ("tech", "Sci/Tech")]),
        BatchQuestion(kind="noul", id="urgent", question="Is this an urgent outage?"),
    ],
)
```
