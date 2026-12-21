# SonicDecision Rust SDK

Zero-dependency, pure-Rust SDK for **`sonicdecision-pack/v1`** supporting `noul`, `choice` (2–255), `score` (2–10), and shared-context `batch`. Pair with **`candle`** (native `safetensors`), **`ort`** (ONNX Runtime), or **`llama-cpp-2`** (GGUF).

## Installation

Add `sdk/rust` as a path or git dependency in your `Cargo.toml`:

```toml
[dependencies]
sonicdecision = { git = "https://github.com/agentex-ai/SonicDecision", path = "sdk/rust" }
```

## Quickstart

Implement the `Embedder` and optional `UnifiedHeadRunner` traits:

```rust
use sonicdecision::{
    BatchQuestion, Candidate, Embedder, ScoreLevel, SonicDecisionClient, UnifiedHeadRunner,
};

fn run<E: Embedder, H: UnifiedHeadRunner>(embedder: &E, heads: &H) -> Result<(), String> {
    let client = SonicDecisionClient::new(
        embedder,
        Some(heads),
        0.99,    // gate_thr (Nano=0.99, Pro/Ultra=0.90)
        0.05465, // effective_tau (Nano=0.05465, Pro=0.06325, Ultra=0.05855)
        vec!["ag_news".into(), "banking77".into(), "massive".into(), "dair".into(), "ragtruth".into(), "fin".into()],
    );

    // 1. Choice
    let res = client.choice(
        "NVIDIA unveiled its next-generation Blackwell Ultra GPU cluster.",
        &[
            Candidate { key: "World".into(), text: "World news".into() },
            Candidate { key: "Sci/Tech".into(), text: "Science and technology".into() },
        ],
        false,
    )?;
    println!("choice={} conf={:.3} margin={:.3} escalate={}",
        res.choice, res.confidence, res.margin, res.needs_escalation);

    // 2. Noul (True / False)
    let noul = client.noul("Is this claim grounded in the passage?")?;
    println!("value={} p_true={:.3}", noul.value, noul.prob_true);

    // 3. Score (2–10 ordinal levels)
    let sc = client.score(
        "Revenue beat expectations by 14%.",
        &[
            ScoreLevel { value: 1.0, text: "Negative".into() },
            ScoreLevel { value: 3.0, text: "Neutral".into() },
            ScoreLevel { value: 5.0, text: "Positive".into() },
        ],
        false,
    )?;
    println!("expected_score={:.2}", sc.expected_score);

    Ok(())
}
```
