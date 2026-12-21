# TypeScript / JavaScript SDK

源码：[`sdk/ts/sonicdecision.ts`](https://github.com/agentex-ai/SonicDecision/blob/main/sdk/ts/sonicdecision.ts)

支持 **Node.js、Bun、Deno、Cloudflare Workers 以及浏览器端 `onnxruntime-web`（WebGPU / WASM）** 零后端直接运行。

## 快速用法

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
  "我刚才在超市刷储蓄卡两次都被拒付了，但卡里余额明明够用。",
  [
    { key: "declined", text: "银行卡支付被拒" },
    { key: "lost", text: "挂失或盗刷卡片" },
    { key: "refund", text: "申请交易退款" },
  ]
);
console.log(res.choice, res.confidence, res.margin, res.needsEscalation);
```

::: tip 浏览器 WebGPU 实测示例
直接体验纯前端零服务器 WebGPU Demo：[HuggingFace Static Space](https://huggingface.co/spaces/agentex-ai/SonicDecision-Demo)，或查看完整源码 [`space_hf_static/index.html`](https://github.com/agentex-ai/SonicDecision/blob/main/space_hf_static/index.html)。
:::
