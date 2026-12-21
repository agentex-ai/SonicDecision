# 60 秒快速上手

无需昂贵云端 API，60 秒内在本地或浏览器中跑通 **SonicDecision**。

## 1. 直接体验在线 Demo

- **完整交互版（文本 + 图像上传 + 4 帧视频分类，免费 CPU）**：[ModelScope 创空间 (`agentex/SonicDecision-Demo`)](https://modelscope.cn/studios/agentex/SonicDecision-Demo)
- **纯浏览器 WebGPU 零服务器版（支持 Nano / Pro / Ultra 量化 ONNX）**：[HuggingFace Static Space (`agentex-ai/SonicDecision-Demo`)](https://huggingface.co/spaces/agentex-ai/SonicDecision-Demo)

## 2. 下载模型权重包

按延迟、显存与上下文需求选择对应档位（国内推荐优先使用 **魔搭 ModelScope**）：

::: code-group

```python [Python (ModelScope 国内高速)]
from modelscope.hub.snapshot_download import snapshot_download

pack_dir = snapshot_download("agentex/SonicDecision-Nano")   # 或 Pro / Ultra
```

```bash [HuggingFace CLI]
# 极速端侧 / CPU / 浏览器 WebGPU (63.5 MiB 文本 + 23.1 MiB 可选视觉)
hf download agentex-ai/SonicDecision-Nano --local-dir ./SonicDecision-Nano

# 原生 256K 长上下文 + 原生多模态 (200.2 MiB)
hf download agentex-ai/SonicDecision-Pro --local-dir ./SonicDecision-Pro

# 最高精度 + 87.67% OOD + GGUF (327.3 MiB Q4_g64)
hf download agentex-ai/SonicDecision-Ultra --local-dir ./SonicDecision-Ultra
```

:::

## 3. 跑通第一次决策（Python）

```bash
pip install numpy safetensors onnxruntime transformers modelscope
```

```python
from sonicdecision import SonicDecisionClient, BatchQuestion

client = SonicDecisionClient(
    pack_dir="./SonicDecision-Nano",
    embedder=my_embedder,       # 封装 onnx/backbone_q8.onnx、PyTorch 或 GGUF
    use_onnx_heads=True,
    escalation_threshold=0.60,  # 当校准置信度 p_max < 0.60 时触发 System-2 告警
)

# Choice（2–255 任意自定义中英文候选菜单）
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

## 4. 挂载 Agent 技能包（`SKILL.md`）

让你的编码 Agent（Antigravity / Claude Code / Cursor / Codex）一次写对所有精确超参与接口：

```bash
npx skills add agentex-ai/SonicDecision
```

## 引用（Citation）

```bibtex
@misc{zhang2026sonicdecision,
  title        = {SonicDecision: Ultra-Compact Calibrated Multilingual Latent Decision Routing with System-1/2 Escalation},
  author       = {Wei Zhang},
  year         = {2026},
  howpublished = {\url{https://github.com/agentex-ai/SonicDecision}},
  note         = {Models available on HuggingFace (\url{https://huggingface.co/agentex-ai}) and ModelScope (\url{https://modelscope.cn/organization/agentex})}
}
```
