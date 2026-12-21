# 纯 JEPA 架构与温度校准

SonicDecision 基于 **纯 JEPA（联合嵌入预测架构，Joint-Embedding Predictive Architecture）** 与 **温度校准的 System-1 / System-2 级联机制** 构建。

## 为什么选择纯 JEPA？

传统的自回归小模型或因果 LM 决策头在每次请求时都必须重新交叉编码整个候选菜单 Schema，并在 150K–250K 词表上逐 Token 解码，导致秒级延迟与 JSON 格式漂移。**SonicDecision** 完全在共享的单位超球面隐空间内完成推理：

- **候选菜单离线编码一次**：任意 2–255 个候选项 $C = \{c_1, \dots, c_K\}$ 离线编码并缓存为单位向量矩阵 $Z_C$。
- **单次隐空间预测前向**：在线请求（文本、图像或 4 帧视频）仅执行 **一次** 编码器–预测器前向（$z_x \to q$），通过单次点积 $q^\top Z_C / \tau_{\text{eff}}$ 瞬间完成全部 $K$ 个选项打分。
- **零自回归解码，最高提速 512×**：无逐字解码开销、零格式幻觉，无论 2 个还是 255 个选项均保持近常数延迟（`Nano` 低至 **`9.35 ms` P50 / `3,567.4 QPS`**）。

## 1. MenuFamiliarityGate 与 ProtoMoE 残差专家

- 冻结多语言底座权重，避免传统微调带来的未知域遗忘；仅外挂极轻量的 `Q8_0` **ProtoMoE 残差专家头**（`5.3 – 25.1 MiB`）。
- 请求到达时，门控计算当前菜单中心向量 $\mu_C$ 与训练领域原型库 `meta.train_protos` 的余弦相似度：
  - **熟悉菜单**（`gate_sim >= gate_thr`）：路由至对应残差专家精修表征；
  - **未知 OOD 菜单**：直接绕过专家回退到纯零样本余弦匹配（`Ultra` 零泄露 OOD 达 **`87.67%`**）。
- 针对 E5 空间的各向异性，`Nano` 专属设置 `gate_thr = 0.99`，精准隔离熟悉菜单（`0.99999+`）与未知 OOD 菜单（`0.877–0.954`）。

## 2. 按档温度校准与 System-2 级联

每次调用均返回：
- `confidence`（`p_max`）：经专属温度系数 `T_opt`（`Nano 1.093`、`Pro 1.265`、`Ultra 1.171`）校准后的最高概率。
- `margin`：Top-1 与 Top-2 概率安全边际。
- `needs_escalation`：当 `confidence < escalation_threshold`（默认 `0.60`）时自动置为 `true`，将 `WinoGrande`（`93.4%–99.6%`）与 `JudgeBench`（`100%`）等高难推理题交由上游 System-2 LLM。

## 3. 长上下文（`8K → 256K`）与开放词表多模态

- **长上下文**：`Pro` 原生支持 **`262,144` (256K)** RoPE 并集成 **Unsloth PR #238 Triton RoPE**（吞吐 `493.9 → 527.9 QPS`）；`Ultra` 原生 `32K`；全五语言 SDK 内置 **菜单感知注意力分块池化（Menu-Aware Chunk Attention）**。
- **开放词表视觉桥**：`Nano` / `Ultra` 可选 `+23 MiB` 冻结 `DINOv2-small`（`Q8_0`）+ 2 层投影头，经 **123,000 张多源图文联合对齐**（CIFAR-100 + CIFAR-10 + Tiny-ImageNet + Food-101 + Flickr8k），零体积增量达成 **`96.5%–96.6%` CIFAR-10**、**`87.5%–88.2%` CIFAR-100** 与 **`97.0%–99.0%` 4 帧视频**零样本分类。
