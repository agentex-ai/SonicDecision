# Rust SDK

源码：[`sdk/rust/src/lib.rs`](https://github.com/agentex-ai/SonicDecision/blob/main/sdk/rust/src/lib.rs)

零外部依赖的纯 Rust SDK，可自由搭配 **`candle`**（直接加载 `safetensors`）、**`ort`**（ONNX Runtime）或 **`llama-cpp-2`**（GGUF）。

## 安装

在 `Cargo.toml` 中引入：

```toml
[dependencies]
sonicdecision = { git = "https://github.com/agentex-ai/SonicDecision", path = "sdk/rust" }
```

## 快速用法

```rust
use sonicdecision::{Candidate, Embedder, ScoreLevel, SonicDecisionClient, UnifiedHeadRunner};

fn run<E: Embedder, H: UnifiedHeadRunner>(embedder: &E, heads: &H) -> Result<(), String> {
    let client = SonicDecisionClient::new(
        embedder,
        Some(heads),
        0.99,    // Nano=0.99, Pro/Ultra=0.90
        0.05465, // Nano=0.05465, Pro=0.06325, Ultra=0.05855
        vec!["ag_news".into(), "banking77".into(), "massive".into(), "dair".into(), "ragtruth".into(), "fin".into()],
    );

    let res = client.choice(
        "NVIDIA 发布了新一代 Blackwell Ultra GPU 架构。",
        &[
            Candidate { key: "World".into(), text: "国际时政".into() },
            Candidate { key: "Sci/Tech".into(), text: "前沿科技".into() },
        ],
        false,
    )?;
    println!("choice={} conf={:.3} escalate={}", res.choice, res.confidence, res.needs_escalation);

    let sc = client.score(
        "第三季度营收超出预期 14%。",
        &[
            ScoreLevel { value: 1.0, text: "利空".into() },
            ScoreLevel { value: 3.0, text: "中性".into() },
            ScoreLevel { value: 5.0, text: "利好".into() },
        ],
        false,
    )?;
    println!("expected_score={:.2}", sc.expected_score);
    Ok(())
}
```
