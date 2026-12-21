# Python SDK

源码：[`sdk/python/sonicdecision.py`](https://github.com/agentex-ai/SonicDecision/blob/main/sdk/python/sonicdecision.py)

## 安装依赖

```bash
pip install numpy safetensors onnxruntime modelscope huggingface_hub transformers
```

## 下载模型包

```python
# 国内推荐使用 ModelScope（高速免代理）
from modelscope.hub.snapshot_download import snapshot_download
pack_dir = snapshot_download("agentex/SonicDecision-Nano")  # 或 Pro / Ultra

# 海外可使用 HuggingFace Hub
# from huggingface_hub import snapshot_download
# pack_dir = snapshot_download("agentex-ai/SonicDecision-Nano")
```

## 快速用法

```python
import numpy as np
from sonicdecision import SonicDecisionClient, EmbedderBackend, BatchQuestion


class MyEmbedder(EmbedderBackend):
    def encode(self, texts, max_length=512) -> np.ndarray:
        # 封装 onnx/backbone_q8.onnx、PyTorch 或 GGUF，返回 [N, dim] float32 向量
        ...


client = SonicDecisionClient(
    pack_dir="SonicDecision-Nano",
    embedder=MyEmbedder(),
    use_onnx_heads=True,
    escalation_threshold=0.60,
)

# 1. Choice（2–255 自定义候选项）
res = client.choice(
    "帮我定一个明天早上七点半的闹钟",
    [("play_music", "播放音乐"), ("weather", "查询天气"), ("alarm_set", "设置闹钟")],
)
print(res.choice, res.confidence, res.margin, res.route, res.needs_escalation)

# 2. Noul（True / False 布尔护栏）
noul = client.noul("参考资料：埃菲尔铁塔建于 1889 年。\n待核验：埃菲尔铁塔建于 1925 年。")
if noul.needs_escalation:
    # 置信度低于 0.60 时自动交由上游 System-2 LLM
    ...

# 3. Score（2–10 级有序评分）
sc = client.score("第三季度云服务营收同比增长 34.2%。", [(1, "利空"), (3, "中性"), (5, "利好")])
print(sc.expected_score, sc.confidence)

# 4. Batch（共享上下文只编码一次，并行评估多个问题）
batch = client.batch(
    "第三季度云服务营收超出预期 14%，零售板块持平。",
    [
        BatchQuestion(kind="choice", id="topic", candidates=[("biz", "商业财经"), ("tech", "前沿科技")]),
        BatchQuestion(kind="noul", id="urgent", question="这是否是紧急线上故障？"),
    ],
)
```
