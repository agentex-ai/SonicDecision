# 五语言 SDK 总览与四大原语

SonicDecision 提供 **Python、Go、TypeScript/JS、Rust、C++17** 五种零膨胀 SDK，严格遵循同一套 **`sonicdecision-pack/v1`** 契约。

## 四大通用决策原语

| 原语 | 功能说明 | 核心返回字段 |
| :--- | :--- | :--- |
| **`noul`** | 经温度校准的 True / False 布尔门控（安全护栏、RAG 幻觉核验、合规拦截） | `value`、`prob_true`、`prob_false`、`confidence`、`margin`、`needs_escalation` |
| **`choice`** | 2–255 任意自定义候选项多分类与意图路由（原生支持多语言） | `choice`、`best_index`、`probs`、`confidence`、`margin`、`route`、`needs_escalation` |
| **`score`** | 2–10 级有序打分与连续期望分值输出 | `expected_score`、`best_level`、`probs`、`confidence`、`margin`、`needs_escalation` |
| **`batch`** | 同一上下文/图像**只编码一次**，并发评估多个独立 `noul` / `choice` / `score` 问题 | 按问题 ID 索引的结果映射表 |

## 五语言运行时兼容矩阵

| 语言 | 源码文件 | 推荐推理后端 |
| :--- | :--- | :--- |
| **[Python](/zh/sdk/python)** | `sdk/python/sonicdecision.py` | `onnxruntime`、PyTorch (`safetensors`)、`llama-cpp-python` |
| **[Go](/zh/sdk/go)** | `sdk/go/sonicdecision.go` | `onnxruntime_go`、BERT 框架（`Nano` 兼容 `cybertron`）、`go-llama.cpp`、HTTP 边车 |
| **[TypeScript / JS](/zh/sdk/typescript)** | `sdk/ts/sonicdecision.ts` | `onnxruntime-web`（浏览器 WebGPU/WASM）、`onnxruntime-node`、Bun、Cloudflare Workers |
| **[Rust](/zh/sdk/rust)** | `sdk/rust/src/lib.rs` | `candle`（原生 `safetensors`）、`ort`（ONNX Runtime）、`llama-cpp-2`（GGUF） |
| **[C++17](/zh/sdk/cpp)** | `sdk/cpp/sonicdecision.hpp` | ONNX Runtime C++、`ncnn`（手机端 Nano）、`llama.cpp`（Ultra GGUF）、LibTorch |

## 五语言横向对比

::: code-group

```python [Python]
res = client.choice("帮我定个明天七点的闹钟", [("music", "播放音乐"), ("alarm", "设置闹钟")])
if res.needs_escalation:
    fallback_to_llm(...)
```

```go [Go]
res, _ := client.Choice("帮我定个明天七点的闹钟", []sd.Candidate{{Key: "music", Text: "播放音乐"}, {Key: "alarm", Text: "设置闹钟"}}, false)
if res.NeedsEscalation {
    fallbackToLLM(...)
}
```

```ts [TypeScript]
const res = await client.choice("帮我定个明天七点的闹钟", [{ key: "music", text: "播放音乐" }, { key: "alarm", text: "设置闹钟" }]);
if (res.needsEscalation) {
  fallbackToLLM();
}
```

```rust [Rust]
let res = client.choice("帮我定个明天七点的闹钟", &[Candidate { key: "alarm".into(), text: "设置闹钟".into() }], false)?;
if res.needs_escalation {
    fallback_to_llm();
}
```

```cpp [C++17]
auto res = client.choice("帮我定个明天七点的闹钟", {{"music", "播放音乐"}, {"alarm", "设置闹钟"}});
if (res.needs_escalation) {
    fallback_to_llm();
}
```

:::
