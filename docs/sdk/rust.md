# Rust SDK

Source: [`sdk/rust/src/lib.rs`](https://github.com/agentex-ai/SonicDecision/blob/main/sdk/rust/src/lib.rs)

## Installation

```toml
[dependencies]
sonicdecision = { git = "https://github.com/agentex-ai/SonicDecision", path = "sdk/rust" }
```

## Usage

```rust
use sonicdecision::{Candidate, Embedder, ScoreLevel, SonicDecisionClient, UnifiedHeadRunner};

fn run<E: Embedder, H: UnifiedHeadRunner>(embedder: &E, heads: &H) -> Result<(), String> {
    let client = SonicDecisionClient::new(
        embedder,
        Some(heads),
        0.99,
        0.05465,
        vec!["ag_news".into(), "banking77".into(), "massive".into(), "dair".into(), "ragtruth".into(), "fin".into()],
    );

    let res = client.choice(
        "NVIDIA unveiled its Blackwell Ultra GPU cluster.",
        &[
            Candidate { key: "World".into(), text: "World news".into() },
            Candidate { key: "Sci/Tech".into(), text: "Science and technology".into() },
        ],
        false,
    )?;
    println!("choice={} conf={:.3} escalate={}", res.choice, res.confidence, res.needs_escalation);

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
