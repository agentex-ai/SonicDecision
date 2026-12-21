import { ssrRenderAttrs } from "vue/server-renderer";
import { useSSRContext } from "vue";
import { _ as _export_sfc } from "./plugin-vue_export-helper.1tPrXgE0.js";
const __pageData = JSON.parse(`{"title":"","description":"","frontmatter":{"layout":"home","hero":{"name":"SonicDecision","text":"Ultra-Compact Bilingual System-1 Decision Models","tagline":"63.5 – 327.3 MiB · Up to 85.95% on 24,245 Benchmarks · 87.67% Unseen OOD · 9.35 ms P50 · 3,567 QPS · 5-Language SDKs","image":{"src":"/logo.png","alt":"SonicDecision Logo"},"actions":[{"theme":"brand","text":"⚡ Quickstart","link":"/guide/quickstart"},{"theme":"alt","text":"📊 Benchmarks","link":"/guide/benchmarks"},{"theme":"alt","text":"🎬 Live Demo (ModelScope)","link":"https://modelscope.cn/studios/agentex/SonicDecision-Demo"},{"theme":"alt","text":"GitHub","link":"https://github.com/agentex-ai/SonicDecision"}]},"features":[{"icon":"⚡","title":"3-Tier Lineup (63.5 – 327.3 MiB)","details":"Choose Nano (63.5 MiB, 9.35 ms P50, 3,567 QPS), Pro (200.2 MiB, native 256K RoPE & multimodal), or Ultra (327.3 MiB Q4_g64, 85.95% acc & 87.67% OOD)."},{"icon":"🎯","title":"Calibrated System-2 Escalation","details":"Per-tier temperature calibration (ECE-15 down to 0.0599) returns confidence (p_max) and margin on every call, automatically escalating uncertain cases (p_max < 0.60) to System-2 LLMs."},{"icon":"🖼️","title":"Full Multimodal (Text + Image + Video)","details":"Up to 86.71% full CIFAR-100 and 99.0% 4-frame video classification via Pro's native vision tower or Nano/Ultra's optional +23 MiB frozen DINOv2-small bridge."},{"icon":"📦","title":"Unified sonicdecision-pack/v1","details":"Zero scattered .pt files. Every repo ships clean safetensors, FP16 weights, verified ONNX graphs, and GGUF (Ultra) for frictionless cross-runtime deployment."},{"icon":"📏","title":"Long-Context Ready (8K → 256K)","details":"Native 256K RoPE on Pro (accelerated with Unsloth PR"},{"icon":"🛠️","title":"5-Language Zero-Bloat SDKs","details":"Consistent noul, choice (2–255), score (2–10), and parallel batch APIs in Python, Go, TypeScript/JS, Rust, and C++17."}]},"headers":[],"relativePath":"index.md","filePath":"index.md"}`);
const _sfc_main = { name: "index.md" };
function _sfc_ssrRender(_ctx, _push, _parent, _attrs, $props, $setup, $data, $options) {
  _push(`<div${ssrRenderAttrs(_attrs)}></div>`);
}
const _sfc_setup = _sfc_main.setup;
_sfc_main.setup = (props, ctx) => {
  const ssrContext = useSSRContext();
  (ssrContext.modules || (ssrContext.modules = /* @__PURE__ */ new Set())).add("index.md");
  return _sfc_setup ? _sfc_setup(props, ctx) : void 0;
};
const index = /* @__PURE__ */ _export_sfc(_sfc_main, [["ssrRender", _sfc_ssrRender]]);
export {
  __pageData,
  index as default
};
