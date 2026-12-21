# 三档模型矩阵与打包规范

每个档位均在 **HuggingFace** 与 **ModelScope** 上作为独立仓库发布，严格遵循统一的 **`sonicdecision-pack/v1`** 生产发版结构（**0 个散落 `.pt` 文件**）。

## 三档核心指标对比

| 档位 | 核心体积 | 底座架构 | 原生上下文 | 全量 Jev (`24,245`) | 零泄露 OOD (`600`) | 图像 (`C10 / C100`) | 视频 (`4 帧`) | 仓库地址 |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **SonicDecision-Nano** | **`63.5 MiB`** (`+23.1` 视觉) | 词表裁剪 `multilingual-e5-small` (`100k` EN+ZH, `Q8_0`) | `512` (`64K` 分块) | `82.11%` | `70.33%` | `96.5%` / `87.5%` | `97.0%` | [HF](https://huggingface.co/agentex-ai/SonicDecision-Nano) · [MS](https://modelscope.cn/models/agentex/SonicDecision-Nano) |
| **SonicDecision-Pro** ★ | **`200.2 MiB`** (原生多模态) | 冻结 `WorldSeek-Embedding-Mini` + `ProtoMoE` | **`262,144` (256K)** | `83.75%` | `74.33%` | `91.0%` / `71.5%` | `91.0%` | [HF](https://huggingface.co/agentex-ai/SonicDecision-Pro) · [MS](https://modelscope.cn/models/agentex/SonicDecision-Pro) |
| **SonicDecision-Ultra** 🔥 | **`327.3 MiB`** (`+23.7` 视觉) | `harrier-oss-v1-0.6b` (`Q4_g64`) + 冠军 `ProtoMoE` | **`32,768` (32K)** (`256K` 分块) | **`85.95%`** | **`87.67%`** | **`96.6%` / `88.2%`** | **`99.0%`** | [HF](https://huggingface.co/agentex-ai/SonicDecision-Ultra) · [MS](https://modelscope.cn/models/agentex/SonicDecision-Ultra) |

## 选型建议

- **选 `Nano`**：纯 CPU 微服务、Android/iOS 手机端（内置 **`ncnn/`**）、浏览器 WebGPU/WASM（`57.8 MiB` Q8 ONNX）、Go BERT 框架（`cybertron`）以及超高吞吐路由（**`3,567 QPS` / `9.35 ms` P50**）。
- **选 `Pro`**：需要 **原生 `256K` 单次长文档推理**（合同/长 RAG 检索护栏）或 200 MiB 一体化原生多模态部署。
- **选 `Ultra`**：追求 **全量最高精度（`85.95%`，金融情感 FPB 纯零样本 `80.04%`）**、**最强未知域 OOD 泛化（`87.67%`）**、**最低校准误差（`ECE-15 = 0.0599`）** 或 **`llama.cpp` GGUF** 部署。

## 统一 `sonicdecision-pack/v1` 仓库目录规范

```text
SonicDecision-{Nano,Pro,Ultra}/
├── README.md / README_zh.md
├── config.json                  # 标准 HuggingFace 模型配置
├── manifest.json                # 专属校准参数（T_opt, effective_tau）、gate_thr、ctx
├── tokenizer.json               # 分词器配置
├── eval_report.json             # 完整评测报告
├── backbone.safetensors         # 生产量化底座（Nano Q8 / Pro FP16 / Ultra Q4_g64）
├── heads.safetensors            # 全部 ProtoMoE 专家 + 领域原型合并为单文件
├── vision_bridge.safetensors    # 可选视觉插件（Nano/Ultra 开放词表 DINOv2-small；Pro 原生）
├── fp16/
│   ├── backbone.safetensors     # 未量化 FP16 原版底座（便于二次微调/再量化）
│   └── heads.safetensors        # 未量化 FP16 专家头
├── onnx/
│   ├── backbone_wasm_q4.onnx    # 极致单文件 WASM Q4 ONNX（Nano 30.0 MiB / Pro 135.3 MiB / Ultra 299.0 MiB）
│   ├── backbone_fp16.onnx       # 零损 FP16 ONNX（Nano 114.8 MiB）
│   └── heads.onnx               # 统一 ProtoMoE 路由 + 专家投影计算图（全三档）
├── ncnn/
│   ├── backbone.ncnn.{param,bin}# 手机端 Android/iOS ncnn 底座（Nano，114.4 MiB FP16）
│   └── heads.ncnn.{param,bin}   # 手机端 Android/iOS ncnn 决策头（Nano，10.7 MiB FP16）
├── gguf/
│   └── backbone-q8_0.gguf       # llama.cpp GGUF 底座（Ultra，609.8 MiB）
└── assets/                      # 6 张中英文评测图
```
