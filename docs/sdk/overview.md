# 5-Language SDK Overview

SonicDecision ships zero-bloat SDKs in **Python, Go, TypeScript/JS, Rust, and C++17**, all implementing the exact same **`sonicdecision-pack/v1`** contract.

## 4 Universal Decision Primitives

| Primitive | Description | Key Return Fields |
| :--- | :--- | :--- |
| **`noul`** | Calibrated True/False boolean gating (guardrails, hallucination checks, safety filters) | `value`, `prob_true`, `prob_false`, `confidence`, `margin`, `needs_escalation` |
| **`choice`** | Arbitrary 2–255 candidate classification & intent routing (EN + 中文) | `choice`, `best_index`, `probs`, `confidence`, `margin`, `route`, `needs_escalation` |
| **`score`** | Ordinal 2–10 level rating with continuous expectation | `expected_score`, `best_level`, `probs`, `confidence`, `margin`, `needs_escalation` |
| **`batch`** | Encode one shared context once and evaluate multiple independent `noul` / `choice` / `score` questions in parallel | Per-question result map |

## Runtime Compatibility Matrix

| Language | Source File | Recommended Inference Runtimes |
| :--- | :--- | :--- |
| **[Python](/sdk/python)** | `sdk/python/sonicdecision.py` | `onnxruntime`, PyTorch (`safetensors`), `llama-cpp-python` |
| **[Go](/sdk/go)** | `sdk/go/sonicdecision.go` | `onnxruntime_go`, BERT frameworks (`cybertron` for Nano), `go-llama.cpp`, HTTP sidecar |
| **[TypeScript / JS](/sdk/typescript)** | `sdk/ts/sonicdecision.ts` | `onnxruntime-web` (Browser WASM/WebGPU), `onnxruntime-node`, Bun, Cloudflare Workers |
| **[Rust](/sdk/rust)** | `sdk/rust/src/lib.rs` | `candle` (native `safetensors`), `ort` (ONNX Runtime), `llama-cpp-2` (GGUF) |
| **[C++17](/sdk/cpp)** | `sdk/cpp/sonicdecision.hpp` | ONNX Runtime C++ API, `llama.cpp` (Ultra GGUF), LibTorch |

## Side-by-Side Quick Compare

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
