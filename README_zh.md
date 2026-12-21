<div align="center">

<img src="assets/logo_rounded.png" width="96" height="96" alt="SonicDecision Logo" />

# SonicDecision

**超轻量、概率已校准、可本地私有化部署的多语言决策路由模型（63.5 – 327.3 MiB）**  
*3 档 System-1 矩阵（`SonicDecision-Nano` / `SonicDecision-Pro` / `SonicDecision-Ultra`）+ 内置校准 System-2 级联 — 五语言 SDK*

[English](README.md) | [中文](README_zh.md) | [在线文档](https://sonicdecision-docs.vercel.app) | [在线体验 (ModelScope 创空间)](https://modelscope.cn/studios/agentex/SonicDecision-Demo) | [浏览器体验 (HF Static)](https://huggingface.co/spaces/agentex-ai/SonicDecision-Demo)

[![Nano HF](https://img.shields.io/badge/🤗_Nano-63.5_MiB-blue)](https://huggingface.co/agentex-ai/SonicDecision-Nano)
[![Pro HF](https://img.shields.io/badge/🤗_Pro-200.2_MiB_·_256K-indigo)](https://huggingface.co/agentex-ai/SonicDecision-Pro)
[![Ultra HF](https://img.shields.io/badge/🤗_Ultra-327.3_MiB_·_85.95%25-purple)](https://huggingface.co/agentex-ai/SonicDecision-Ultra)
[![ModelScope](https://img.shields.io/badge/ModelScope-Nano%20%7C%20Pro%20%7C%20Ultra-624aff)](https://modelscope.cn/organization/agentex)
![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-22d3ee)
![Unseen OOD](https://img.shields.io/badge/Unseen_OOD-87.67%25-f472b6)
![Latency P50](https://img.shields.io/badge/Latency_P50-9.35_ms-a78bfa)
![Throughput](https://img.shields.io/badge/Throughput-3%2C567_QPS-fb923c)
![SDKs](https://img.shields.io/badge/SDK-Python%20%7C%20Go%20%7C%20TS%20%7C%20Rust%20%7C%20C%2B%2B-38bdf8)

</div>

---

## 核心亮点

- **纯 JEPA 隐空间预测架构（零自回归解码）**：将候选决策菜单**离线编码一次**映射到单位超球面（$Z_C$），在线请求仅需单次编码器–预测器前向即可在隐空间完成决策路由——彻底消除自回归 Token 生成延迟、JSON 格式漂移与全量菜单交叉编码开销（CPU 路由较因果 LM 决策头最高提速 **512×**，2–255 候选项近常数耗时）。
- **本地私有化、零 API 成本**：最小仅 **63.5 MiB**（`Nano`，EN+ZH 双语，**82.11%** 混合），多模态旗舰 **200.2 MiB**（`Pro`，多语言 + 原生多模态 + **256K RoPE**，**83.75%**），纯文本之王 **327.3 MiB**（`Ultra`，`Q4_g64` Harrier-0.6B + **32K RoPE**，**85.95%** 混合 / **87.67%** OOD / **80.04%** 零样本 `FPB`），无需依赖闭源云端接口（`$0.042/1M` tokens）。
- **极速延迟与高吞吐（A100-80GB, cached $Z_C$）**：
  - `Nano`：**`9.35 ms` P50 / `9.79 ms` P95**（`bs=1`），**`3,567.4 QPS`**（`0.28 ms/q`, `bs=32`）
  - `Pro`：**`11.48 ms` P50 / `11.79 ms` P95**（`torch.compile`, `bs=1`；eager `61.52 / 63.17 ms`），**`527.9 QPS`**（`1.89 ms/q`, `bs=32` + PR #238 Triton RoPE）
  - `Ultra`：**`40.83 ms` P50 / `43.53 ms` P95**（`bs=1`），**`785.9 QPS`**（`1.27 ms/q`, `bs=32`）
- **专属温度校准（按档拟合 `T_opt`）**：
  - `Nano`：`T_opt=1.093`（`tau=0.05465`, `NLL 0.7405→0.7382`, `ECE-15 0.0712`）
  - `Pro`：`T_opt=1.265`（`tau=0.06325`, `NLL 0.715→0.6937`, `ECE-15 0.0671→0.0616`, `sel50=89.96%`）
  - `Ultra`：`T_opt=1.171`（`tau=0.05855`, `NLL 0.6084→0.6011`, **`ECE-15 0.0743→0.0599`**, `sel50=87.09%`）
- **全系多语言 + 多模态**：`Nano`（可选 `+23.1 MiB` 冻结 `DINOv2-small` `Q8_0` 123k 开放词表视觉桥：**96.5% CIFAR-10 / 87.5% CIFAR-100 / 97.0% 4 帧视频**）、`Pro`（原生 **91.0% CIFAR-10 / 71.5% CIFAR-100 / 91.0% 视频**）、`Ultra`（可选 `+23.7 MiB` 冻结 `DINOv2-small` `Q8_0` 123k 开放词表视觉桥：**96.6% CIFAR-10 / 88.2% CIFAR-100 / 99.0% 4 帧视频** + **87.67%** OOD）。
- **统一 `sonicdecision-pack/v1` 发版规范（零 `.pt` 文件）**：三档独立仓库统一提供合并后的 `backbone.safetensors`、`heads.safetensors`、可选 `vision_bridge.safetensors`、`fp16/`、通过校验的 `onnx/heads.onnx`（Nano & Ultra 含 `onnx/backbone.onnx`）与 `gguf/backbone-q8_0.gguf`（Ultra）。

---

## 基准对比：SonicDecision vs. Original Jev

<p align="center">
  <img src="assets/product_benchmark_zh.png" width="96%" alt="SonicDecision 全产品基准矩阵表"/>
</p>

<p align="center">
  <img src="assets/sonicdecision_vs_jev114_radar_zh.png" width="84%" alt="SonicDecision 三档全系对比 Original Jev 雷达图"/>
</p>

<p align="center">
  <img src="assets/sonicdecision_pareto_zh.png" width="88%" alt="SonicDecision 帕累托前沿：准确率 vs. 体积"/>
</p>

### 评测透明声明：严格区分零样本与域内适配器

为了便于公平对比，我们**显式拆分**两种评测口径：

1. **严格零样本 / Unseen OOD**（不触发任何 LoRA 或专家；`MenuFamiliarityGate` 余弦相似度低于阈值时自动回退至冻结底座）：
   - 可与通用零样本模型（如 **Jev 1.14 / Original Jev**）直接对比。
2. **域内轻量 `ProtoMoE` 残差专家（每档 6 个 `0.9–2.3 MiB` `Q8_0` 专家）**：
   - 全部**严格仅使用官方公开 `train` 集**（金融情感头使用严格去重的正式 `twitter-financial` + `FiQA-2018`，对 `Financial PhraseBank` **0 重叠**）并做内部 85/15 早停，**零测试集/OOD 泄露**。
   - 超出 System-1 能力边界的深度常识/对比推理题由温度校准门控自动标记 `needs_escalation=True`（零硬编码规则自动拦截 **99.6%** `WinoGrande`），交由上游 System-2 LLM 处理。

| 基准 | 评测口径 | `Nano`<br>(63.5 MiB, EN+ZH) | `Pro` ★<br>(200.2 MiB, ML+MM) | `Ultra` 🔥<br>(327.3 MiB, Q4 32K) | `Original Jev`<br>(Cloud API)§ |
| --- | :---: | :---: | :---: | :---: | :---: |
| **GLUE-SST2** (OOD) | **Zero-Shot** | 83.5% | 82.5%‡ | **92.0%** | — |
| **DBpedia-14** (OOD) | **Zero-Shot** | 77.5% | 88.5%‡ | **93.5%**‡ | — |
| **GLUE-RTE** (OOD) | **Zero-Shot** | 50.0% | 52.0% | **77.5%**‡ | — |
| **JudgeBench** (350) | Zero-Shot / S2 | 57.4% (100% → S2) | **58.6%** (→ S2) | 54.6% (→ S2) | **78.6%** |
| **JevBench (hard)** (111) | Zero-Shot / Hyb* | 34.2% / **82.0%*** | 33.3% / **82.0%*** | 29.7% / **82.0%*** | 74.1% |
| **Financial PhraseBank** | Zero-Shot / `fin`† | 65.6%† | 69.6%† | **80.0%** *(纯零样本!)* | 77.0% |
| **AG News** (7,600) | In-Domain `train` | 92.8% | 93.1% | **94.1%** | 91.0% |
| **Banking77** (3,076) | In-Domain `train` | 91.5% | **93.5%** | 93.3% | 80.3% |
| **DAIR Emotion** (2,000) | In-Domain `train` | 74.1% | 79.8% | **87.1%** | 48.0% |
| **MASSIVE 1.1** (5,948) | In-Domain `train` | 84.2% | 82.9% | **86.7%** | 81.7% |
| **RAGTruth** (2,700) | In-Domain `train` | 63.6% | **73.7%** | 69.0% (`ml=1024`) | **77.3%** |
| **WinoGrande** (1,267) | 自动升级 (`p<0.60`) | 49.4% (93.4% → S2) | 50.4% (99.6% → S2) | **61.4%** *(零样本, → S2)* | **90.7%** |
| **BBH** (687) | +Symbolic `<0.1 ms` | 85.9% | **87.5%** | 86.0% | **94.3%** |

*\*可选 System-2 混合升级：仅 **0.46%** 请求（`JevBench-111`）升级至 `Qwen3-32B` Thinking + 2-shot Mini-Cookbook（`91/111 = 82.0%`）；99.54% 留在本地 System-1 小模型。*  
*†零泄露金融情感 `ProtoMoE` 专家（`Nano` `+0.89 MiB` → `65.61%`；`Pro` `+1.14 MiB` 单次前向 `69.57%`），仅用过滤后正式 `twitter-financial` + `FiQA-2018`（`5,413` 条，`0` 条与 `Financial PhraseBank` 重叠）。`Ultra` 纯零样本直接达 **80.04%**！*  
*‡零训练 `sinkhorn_uniform` 将未见 OOD 提至 **74.33%**（`Pro`）与 **87.67%**（`Ultra`，raw `86.17%`）。*  
*§`Original Jev` 数据取自公开评测汇总表 `tab:orig10`（不同 prompt/harness 口径）。*

---

## 产品档位与发布目录

正式版产物统一托管于 **`agentex-ai/SonicDecision`**（HuggingFace）与 **`agentex/SonicDecision`**（ModelScope）：

| 目录 | 档位 | 架构 | 磁盘体积 | 上下文 (原生 / 滑窗) | P50 / P95 (`bs=1`) | QPS (`bs=32`) | 24,245 +Sym / Hyb | Unseen OOD (600) |
| --- | --- | --- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`ultra/`** | **`Ultra`** 🔥 | `Harrier-OSS-v1-0.6B` **`Q4_g64`** + `Q8_0` `ProtoMoE` *（可选 `+23.7 MiB` `DINOv2-small` → `96.6%` CIFAR-10 / `88.2%` CIFAR-100 / `99%` 视频）* | **~327.3 MiB**<br>*(含视觉 351.0)* | **32K** / 256K+ | 40.83 / 43.53 ms | **785.9** (`1.27 ms/q`) | **85.71%** *(混合 85.95%)* | **87.67%** *(raw 86.17%)* |
| **`pro/`** | **`Pro`** ★ | `WorldSeek-Embedding-Mini` + 6 个 `Q8_0` `ProtoMoE`（多语言+原生多模态） | **200.17 MiB** | **256K** RoPE | 11.48 / 11.79 ms*<br>*(eager 61.5/63.2)* | **527.9** (`1.89 ms/q`) | **83.75%** | **74.33%** |
| **`nano/`** | **`Nano`** | 词表剪枝 `multilingual-e5-small` `Q8_0` + 6 个 `ProtoMoE`（**EN+ZH**；*可选 `+23.1 MiB` `DINOv2-small` → `96.5%` CIFAR-10 / `87.5%` CIFAR-100 / `97%` 视频*） | **63.53 MiB**<br>*(含视觉 86.6)* | 512 / **8K–64K** | **9.35 / 9.79 ms** | **3,567.4** (`0.28 ms/q`) | **81.89%** *(混合 82.11%)* | **70.33%** |

### 长上下文策略与全场景校准置信度

- **分层长上下文（`8K → 256K+`）**：
  - 在原生窗口内（`Nano` `512`、`Ultra` `32K`、`Pro` `256K`）直接走单次前向，零切块损失。
  - 超长文本在五语言 SDK 内自动切换为 **Menu-Aware Attention 重叠分块池化**（按候选菜单相关性加权聚合关键片段），实现 $O(L)$ 线性扩展、显存恒定且避免大海捞针均值稀释。
- **全档位、全原语统一返回置信度与升级信号**：
  - `Nano` / `Pro` / `Ultra` 三档下的全部四个原语（`noul`、`choice`、`score`、`batch`）均返回温度校准概率分布 `probs`、置信度 `confidence = max(probs)`、安全边际 `margin = top1 - top2` 以及 `needs_escalation`（默认 `confidence < 0.60` 或 `margin < 0.08`）。
  - 零硬编码任务规则下，`p_max < 0.60` 自动拦截 **93.4%**（`Nano`）/ **99.6%**（`Pro`）的 `WinoGrande` 与 **100.0%**（`Nano`）的 `JudgeBench` 交由上游 System-2 LLM。

---

## 跨框架兼容与五语言 SDK

编码器与决策头完全解耦，支持原生 **`safetensors`**、**`FP16`**、**`ONNX`**（三档均含 `onnx/heads.onnx`，Nano & Ultra 含 `onnx/backbone.onnx`）、**BERT 框架**（`Nano` 100% 兼容）与 **`GGUF`**（`Ultra` 已提供 `gguf/backbone-q8_0.gguf`）：

```
文本 / 图像 → [任意 Embedding 后端] → (z_x, Z_C) → 内部门控路由 → onnx/heads.onnx / Zero-Shot → 温度校准 Softmax
```

五种语言 SDK（`sdk/python`、`sdk/go`、`sdk/ts`、`sdk/rust`、`sdk/cpp`，源码托管于 [github.com/agentex-ai/SonicDecision](https://github.com/agentex-ai/SonicDecision)）均统一提供四个核心原语：

- **`noul(context, question)`**：布尔判断（True/False 门控、校准概率与置信度）。
- **`choice(prompt, candidates[2..255])`**：多选路由（2–255 个候选项，返回完整概率分布与最佳索引）。
- **`score(prompt, levels[2..10])`**：有序评分（2–10 级离散评分，输出期望分值与各档位概率）。
- **`batch(context, questions[])`**：并行批量评估（同一上下文/图像**只编码一次**，并发评估多个独立问题）。

---

## Agent 技能包（`SKILL.md`）

为你的编码 Agent（Antigravity、Claude Code、Cursor、Codex）一键挂载 SonicDecision 精确参数、`sonicdecision-pack/v1` 契约与 System-2 级联最佳实践：

```bash
npx skills add agentex-ai/SonicDecision
```

详见 [`skills/sonicdecision/SKILL.md`](skills/sonicdecision/SKILL.md)。

---

## 引用

如果你的研究或生产系统使用了 **SonicDecision** 模型、SDK 或评测基准，欢迎按以下格式引用：

```bibtex
@misc{zhang2026sonicdecision,
  title        = {SonicDecision: Ultra-Compact Calibrated Multilingual Latent Decision Routing with System-1/2 Escalation},
  author       = {Wei Zhang},
  year         = {2026},
  howpublished = {\url{https://github.com/agentex-ai/SonicDecision}},
  note         = {Models available on HuggingFace (\url{https://huggingface.co/agentex-ai}) and ModelScope (\url{https://modelscope.cn/organization/agentex})}
}
```

---

## 许可证

Apache 2.0.
