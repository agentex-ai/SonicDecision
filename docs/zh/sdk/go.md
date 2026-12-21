# Go SDK

源码：[`sdk/go/sonicdecision.go`](https://github.com/agentex-ai/SonicDecision/blob/main/sdk/go/sonicdecision.go)

零 Python 依赖的纯 Go SDK，支持搭配 `onnxruntime_go`、BERT 框架（`Nano` 100% 兼容 `cybertron`）、`go-llama.cpp` 或 HTTP Embedding 边车使用。

## 安装

```bash
go get github.com/agentex-ai/SonicDecision/sdk/go
```

## 快速用法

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

	// 1. Choice（2–255 候选项）
	res, err := client.Choice(
		"国产开源大模型在端侧推理框架上实现 4-bit 量化突破。",
		[]sd.Candidate{
			{Key: "World", Text: "国际时政"},
			{Key: "Business", Text: "商业财经"},
			{Key: "Sci/Tech", Text: "前沿科技"},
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
