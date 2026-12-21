# Go SDK

Source: [`sdk/go/sonicdecision.go`](https://github.com/agentex-ai/SonicDecision/blob/main/sdk/go/sonicdecision.go)

## Installation

```bash
go get github.com/agentex-ai/SonicDecision/sdk/go
```

## Usage

```go
package main

import (
	"fmt"
	sd "github.com/agentex-ai/SonicDecision/sdk/go"
)

func main() {
	client, err := sd.NewClient("SonicDecision-Nano", myEmbedder, myHeadRunner)
	if err != nil {
		panic(err)
	}
	client.EscalationThreshold = 0.60

	res, err := client.Choice(
		"NVIDIA unveiled its Blackwell Ultra GPU cluster for AI inference.",
		[]sd.Candidate{
			{Key: "World", Text: "World news"},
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
}
```
