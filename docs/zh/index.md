---
layout: home

hero:
  name: "SonicDecision"
  text: "超轻量纯 JEPA 多语言 System-1 决策路由模型"
  tagline: "纯 JEPA 隐空间预测（零自回归解码）· 63.5 – 327.3 MiB · 全量 24,245 评测最高 85.95% · 87.67% OOD · 3,567 QPS"
  image:
    src: /logo.png
    alt: SonicDecision Logo
  actions:
    - theme: brand
      text: ⚡ 快速上手
      link: /zh/guide/quickstart
    - theme: alt
      text: 📊 评测基准
      link: /zh/guide/benchmarks
    - theme: alt
      text: 🎬 在线体验 (ModelScope)
      link: https://modelscope.cn/studios/agentex/SonicDecision-Demo
    - theme: alt
      text: GitHub 源码
      link: https://github.com/agentex-ai/SonicDecision

features:
  - icon: 🧠
    title: 纯 JEPA 架构（零自回归解码）
    details: 候选决策菜单离线编码一次映射到单位超球面，在线请求仅需单次隐空间预测前向，彻底消除 Token 逐字生成延迟与 JSON 格式漂移（CPU 路由较因果 LM 决策头最高提速 512×）。
  - icon: ⚡
    title: 三档模型矩阵（63.5 – 327.3 MiB）
    details: 按需选择 Nano（63.5 MiB、9.35 ms P50、3,567 QPS）、Pro（200.2 MiB、原生 256K RoPE 与多模态）或 Ultra（327.3 MiB Q4_g64、85.95% 准确率与 87.67% OOD）。
  - icon: 🎯
    title: 温度校准与 System-2 级联
    details: 按档拟合专属 T_opt（ECE-15 低至 0.0599），每次调用均返回校准置信度（p_max）与安全边际（margin），低置信度难例（p_max < 0.60）自动升级交由上游大模型处理。
  - icon: 🖼️
    title: 全系多模态（文本 + 图像 + 4 帧视频）
    details: Pro 内置原生视觉塔，Nano / Ultra 支持可选 +23 MiB 冻结 DINOv2-small 开放词表视觉桥，实现最高 96.6% CIFAR-10、88.2% CIFAR-100 与 99.0% 4 帧视频零样本分类。
  - icon: 📏
    title: 长上下文就绪（8K → 256K）
    details: Pro 原生支持 256K RoPE（集成 Unsloth PR #238 Triton RoPE 加速），Ultra 原生 32K RoPE，全五语言 SDK 内置菜单感知注意力分块池化（Menu-Aware Chunk Attention）。
  - icon: 📦
    title: 统一发版包与五语言 SDK
    details: 零散落 .pt 文件，统一提供 safetensors、FP16、量化 ONNX（WebGPU）、GGUF 与手机端 ncnn，配套 Python、Go、TypeScript、Rust 与 C++17 五语言零膨胀 SDK。
---
