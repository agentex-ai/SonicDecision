# SonicDecision Go SDK

Zero-Python Go SDK for **`sonicdecision-pack/v1`** supporting `Noul`, `Choice` (2–255), `Score` (2–10), and concurrent shared-context `Batch`, with Menu-Aware Attention Chunking and calibrated System-2 Escalation.

## Installation

```bash
go get github.com/agentex-ai/SonicDecision/sdk/go
```

## Quickstart

Implement the `Embedder` interface using ONNX Runtime (`onnxruntime_go`), a BERT framework (e.g., `cybertron` for `SonicDecision-Nano`), `go-llama.cpp`, or an HTTP embedding sidecar:

```go
package main

import (
	"fmt"
	sd "github.com/agentex-ai/SonicDecision/sdk/go"
)

func main() {
	// Load manifest.json + heads from a downloaded sonicdecision-pack/v1 directory
	client, err := sd.NewClient("SonicDecision-Nano", myEmbedder, myHeadRunner)
	if err != nil {
		panic(err)
	}
	client.EscalationThreshold = 0.60

	// 1. Choice (2–255 candidates)
	res, err := client.Choice(
		"NVIDIA unveiled its Blackwell Ultra GPU cluster for AI inference.",
		[]sd.Candidate{
			{Key: "World", Text: "World news"},
			{Key: "Sports", Text: "Sports"},
			{Key: "Business", Text: "Business & finance"},
			{Key: "Sci/Tech", Text: "Science and technology"},
		},
		false,
	)
	if err != nil {
		panic(err)
	}
	fmt.Printf("choice=%s conf=%.3f margin=%.3f route=%s escalate=%v\n",
		res.Choice, res.Confidence, res.Margin, res.Route, res.NeedsEscalation)

	// 2. Noul (True / False)
	noul, _ := client.Noul("Is the claim supported by the context?")
	fmt.Printf("value=%v p_true=%.3f escalate=%v\n", noul.Value, noul.ProbTrue, noul.NeedsEscalation)

	// 3. Score (ordinal 2–10 levels)
	sc, _ := client.Score("Strong quarterly earnings growth.", []sd.ScoreLevel{
		{Value: 1, Text: "Negative"},
		{Value: 3, Text: "Neutral"},
		{Value: 5, Text: "Positive"},
	}, false)
	fmt.Printf("expected=%.2f best=%.0f\n", sc.ExpectedScore, sc.BestLevel)

	// 4. Batch (shared context encoded once, evaluated concurrently)
	batch, _ := client.Batch("Long document context...", []sd.BatchQuestion{
		{ID: "urgent", Kind: "noul"},
		{ID: "topic", Kind: "choice", Candidates: []sd.Candidate{{Key: "biz", Text: "Business"}, {Key: "tech", Text: "Tech"}}},
	})
	_ = batch
}
```
