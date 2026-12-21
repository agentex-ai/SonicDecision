# TypeScript / JavaScript SDK

Source: [`sdk/ts/sonicdecision.ts`](https://github.com/agentex-ai/SonicDecision/blob/main/sdk/ts/sonicdecision.ts)

Runs in **Node.js, Bun, Deno, Cloudflare Workers, and directly in the browser** via `onnxruntime-web` (WASM / WebGPU).

## Usage

```ts
import {
  SonicDecisionClient,
  type SonicDecisionManifest,
} from "./sonicdecision";

const manifest: SonicDecisionManifest = {
  gateThr: 0.99,
  effectiveTau: 0.05465,
  protoSlots: ["ag_news", "banking77", "massive", "dair", "ragtruth", "fin"],
};

const client = new SonicDecisionClient(manifest, myEmbedder, myHeadRunner, {
  escalationThreshold: 0.60,
});

const res = await client.choice(
  "My contactless debit card was declined twice at checkout.",
  [
    { key: "declined", text: "declined_card_payment" },
    { key: "lost", text: "lost_or_stolen_card" },
    { key: "refund", text: "request_refund" },
  ]
);
console.log(res.choice, res.confidence, res.margin, res.needsEscalation);
```

::: tip Live Browser Example
Try our zero-server **`onnxruntime-web`** demo live on [HuggingFace Static Space](https://huggingface.co/spaces/agentex-ai/SonicDecision-Demo), or inspect [`space_hf_static/index.html`](https://github.com/agentex-ai/SonicDecision/blob/main/space_hf_static/index.html).
:::
