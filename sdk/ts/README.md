# SonicDecision TypeScript / JavaScript SDK

Zero-dependency TypeScript SDK for **`sonicdecision-pack/v1`** designed for Node.js, Bun, Deno, Cloudflare Workers, and in-browser **`onnxruntime-web` (WASM / WebGPU)**.

## Installation

Copy [`sonicdecision.ts`](./sonicdecision.ts) into your TypeScript project and wire `onnxruntime-node` or `onnxruntime-web` into `EmbedderBackend` and `UnifiedHeadRunner`.

## Quickstart

```ts
import {
  SonicDecisionClient,
  type EmbedderBackend,
  type UnifiedHeadRunner,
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

// 1. Choice (2–255 candidates)
const res = await client.choice(
  "My contactless debit card was declined twice at checkout.",
  [
    { key: "declined", text: "declined_card_payment" },
    { key: "lost", text: "lost_or_stolen_card" },
    { key: "refund", text: "request_refund" },
  ]
);
console.log(res.choice, res.confidence, res.margin, res.needsEscalation);

// 2. Noul (True / False)
const guard = await client.noul("Context: ... Claim: ...");
if (guard.needsEscalation) {
  // Escalate uncertain item to System-2 LLM
}

// 3. Score (ordinal 2–10 levels)
const rating = await client.score("Operating profit rose 18.4% YoY.", [
  { value: 1, text: "Negative" },
  { value: 3, text: "Neutral" },
  { value: 5, text: "Positive" },
]);

// 4. Parallel Batch (shared context encoded once)
const batch = await client.batch("Shared earnings release text...", [
  { id: "urgent", kind: "noul" },
  { id: "topic", kind: "choice", candidates: [{ key: "biz", text: "Business" }, { key: "tech", text: "Tech" }] },
]);
```

> **Live Browser Example**: See [`space_hf_static/index.html`](../../space_hf_static/index.html) for a complete client-side `onnxruntime-web` implementation running `SonicDecision-Nano` directly in the browser.
