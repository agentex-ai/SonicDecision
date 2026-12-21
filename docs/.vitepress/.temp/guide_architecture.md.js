import { ssrRenderAttrs } from "vue/server-renderer";
import { useSSRContext } from "vue";
import { _ as _export_sfc } from "./plugin-vue_export-helper.1tPrXgE0.js";
const __pageData = JSON.parse('{"title":"Architecture & Calibration","description":"","frontmatter":{},"headers":[],"relativePath":"guide/architecture.md","filePath":"guide/architecture.md"}');
const _sfc_main = { name: "guide/architecture.md" };
function _sfc_ssrRender(_ctx, _push, _parent, _attrs, $props, $setup, $data, $options) {
  _push(`<div${ssrRenderAttrs(_attrs)}><h1 id="architecture-calibration" tabindex="-1">Architecture &amp; Calibration <a class="header-anchor" href="#architecture-calibration" aria-label="Permalink to &quot;Architecture &amp; Calibration&quot;">​</a></h1><p>SonicDecision replaces slow, expensive generative LLM calls for routine classification, routing, guardrails, and scoring with a <strong>calibrated System-1 / System-2 cascade</strong>.</p><h2 id="end-to-end-decision-pipeline" tabindex="-1">End-to-End Decision Pipeline <a class="header-anchor" href="#end-to-end-decision-pipeline" aria-label="Permalink to &quot;End-to-End Decision Pipeline&quot;">​</a></h2><div class="language-text vp-adaptive-theme"><button title="Copy Code" class="copy"></button><span class="lang">text</span><pre class="shiki shiki-themes github-light github-dark vp-code" tabindex="0"><code><span class="line"><span>Input (Text / Image / 4-Frame Video)</span></span>
<span class="line"><span>  │</span></span>
<span class="line"><span>  ▼</span></span>
<span class="line"><span>[Backbone Embedder: Nano E5 / Pro WorldSeek / Ultra Harrier-0.6B]</span></span>
<span class="line"><span>  │   (Native 512 / 256K / 32K RoPE + Menu-Aware Chunk Attention up to 256K+)</span></span>
<span class="line"><span>  ▼</span></span>
<span class="line"><span>Normalized Query Embedding (z_x) + Cached Menu Embeddings (Z_C)</span></span>
<span class="line"><span>  │</span></span>
<span class="line"><span>  ▼</span></span>
<span class="line"><span>[MenuFamiliarityGate]  ── sim(μ_C, train_protos) ≥ gate_thr? ──┐</span></span>
<span class="line"><span>  │                                                            │</span></span>
<span class="line"><span>  │ YES (Familiar Domain)                                      │ NO (Unseen OOD Menu)</span></span>
<span class="line"><span>  ▼                                                            ▼</span></span>
<span class="line"><span>[ProtoMoE Residual Expert]                             [Pure Zero-Shot Cosine]</span></span>
<span class="line"><span>  │                                                            │</span></span>
<span class="line"><span>  └──────────────────────────┬─────────────────────────────────┘</span></span>
<span class="line"><span>                             ▼</span></span>
<span class="line"><span>            [Per-Tier Temperature Softmax (effective_tau)]</span></span>
<span class="line"><span>                             │</span></span>
<span class="line"><span>                             ▼</span></span>
<span class="line"><span>       { choice, probs, confidence (p_max), margin, route }</span></span>
<span class="line"><span>                             │</span></span>
<span class="line"><span>                confidence &lt; escalation_threshold?</span></span>
<span class="line"><span>                    ├── NO  ──► ✅ System-1 Fast Path (9–40 ms)</span></span>
<span class="line"><span>                    └── YES ──► ⚠️ Escalate to System-2 LLM</span></span></code></pre></div><h2 id="_1-menufamiliaritygate-protomoe" tabindex="-1">1. MenuFamiliarityGate &amp; ProtoMoE <a class="header-anchor" href="#_1-menufamiliaritygate-protomoe" aria-label="Permalink to &quot;1. MenuFamiliarityGate &amp; ProtoMoE&quot;">​</a></h2><ul><li>Instead of modifying the frozen multilingual backbone (which would cause catastrophic forgetting on unseen zero-shot menus), SonicDecision attaches compact <strong>residual ProtoMoE heads</strong> (<code>5.3 – 25.1 MiB</code> in <code>Q8_0</code>).</li><li>Given any candidate menu $C$, the gate computes the cosine similarity between the normalized menu centroid $\\mu_C$ and stored training domain prototypes (<code>meta.train_protos</code>).</li><li><strong>Familiar menus</strong> (<code>gate_sim &gt;= gate_thr</code>) route through their specialized residual expert; <strong>strictly unseen OOD menus</strong> bypass the experts cleanly and fall back to pure zero-shot cosine matching (<code>Ultra</code> achieves <strong>87.67%</strong> OOD!).</li><li>On anisotropic E5 spaces (<code>Nano</code>), <code>gate_thr = 0.99</code> cleanly separates all 6 familiar domains (<code>0.99999+</code>) from unseen OOD menus (<code>0.877–0.954</code>).</li></ul><h2 id="_2-per-tier-temperature-calibration-system-2-escalation" tabindex="-1">2. Per-Tier Temperature Calibration &amp; System-2 Escalation <a class="header-anchor" href="#_2-per-tier-temperature-calibration-system-2-escalation" aria-label="Permalink to &quot;2. Per-Tier Temperature Calibration &amp; System-2 Escalation&quot;">​</a></h2><p>Every SonicDecision call returns:</p><ul><li><code>confidence</code> (<code>p_max</code>): calibrated top-1 probability using per-tier fitted <code>T_opt</code> (<code>Nano 1.093</code>, <code>Pro 1.265</code>, <code>Ultra 1.171</code>).</li><li><code>margin</code>: gap between top-1 and top-2 probabilities.</li><li><code>needs_escalation</code>: <code>true</code> whenever <code>confidence &lt; escalation_threshold</code> (default <code>0.60</code>).</li></ul><p>On hard commonsense/reasoning benchmarks where tiny System-1 encoders should not guess (<code>WinoGrande</code>, <code>JudgeBench</code>), SonicDecision naturally produces low confidence and escalates <strong>93.4% – 100%</strong> of uncertain cases to System-2 while handling routine routing locally in milliseconds.</p><h2 id="_3-long-context-support-8k-→-256k" tabindex="-1">3. Long-Context Support (<code>8K → 256K</code>) <a class="header-anchor" href="#_3-long-context-support-8k-→-256k" aria-label="Permalink to &quot;3. Long-Context Support (\`8K → 256K\`)&quot;">​</a></h2><ul><li><strong><code>Pro</code></strong>: Native <strong><code>262,144</code> (256K)</strong> RoPE accelerated via <strong>Unsloth PR #238 head-grouped Triton RoPE</strong> (<code>ROPE_GROUP_SIZE=4</code>), boosting <code>bs=32</code> throughput from <code>493.9</code> to <strong><code>527.9 QPS</code></strong>.</li><li><strong><code>Ultra</code></strong>: Native <strong><code>32,768</code> (32K)</strong> RoPE, seamlessly extended to <strong><code>256K</code></strong> via Menu-Aware Chunk Attention.</li><li><strong><code>Nano</code></strong>: Native <code>512</code> tokens, extended to <strong><code>8K–64K</code></strong> via <strong>Menu-Aware Attention Chunk Pooling</strong> built directly into all 5 SDKs (weighting chunks by maximum salience against the candidate menu $Z_C$).</li></ul><h2 id="_4-multimodal-vision-bridge-dinov2-small" tabindex="-1">4. Multimodal Vision Bridge (<code>DINOv2-small</code>) <a class="header-anchor" href="#_4-multimodal-vision-bridge-dinov2-small" aria-label="Permalink to &quot;4. Multimodal Vision Bridge (\`DINOv2-small\`)&quot;">​</a></h2><ul><li><strong><code>Pro</code></strong> includes a native lightweight vision tower (<code>1.98 MiB</code> <code>vision_bridge.safetensors</code>) delivering <strong>91.0% CIFAR-10 / 71.5% CIFAR-100 / 91.0% 4-frame video</strong>.</li><li><strong><code>Nano</code></strong> and <strong><code>Ultra</code></strong> support an optional <strong><code>+23 MiB</code> frozen <code>DINOv2-small</code> (<code>Q8_0</code>) + 2-layer projection head</strong> (<code>vision_bridge.safetensors</code>), mapping single images or 4 uniformly sampled video frames directly into the bilingual text space (<strong>86.7% full 10k CIFAR-100</strong>, <strong>97.0%–99.0% 4-frame video</strong>).</li></ul></div>`);
}
const _sfc_setup = _sfc_main.setup;
_sfc_main.setup = (props, ctx) => {
  const ssrContext = useSSRContext();
  (ssrContext.modules || (ssrContext.modules = /* @__PURE__ */ new Set())).add("guide/architecture.md");
  return _sfc_setup ? _sfc_setup(props, ctx) : void 0;
};
const architecture = /* @__PURE__ */ _export_sfc(_sfc_main, [["ssrRender", _sfc_ssrRender]]);
export {
  __pageData,
  architecture as default
};
