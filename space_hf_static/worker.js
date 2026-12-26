import * as ort from "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/ort.webgpu.min.mjs";
import { AutoTokenizer, env } from "https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.1.2";

env.allowLocalModels = false;
ort.env.wasm.simd = true;
ort.env.wasm.proxy = false;
ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/";

const HAS_WEBGPU = typeof navigator !== "undefined" && !!navigator.gpu;

const state = {
  ready: false,
  tier: "nano",
  provider: HAS_WEBGPU ? "webgpu" : "wasm",
  preferredEp: HAS_WEBGPU ? "webgpu" : "wasm",
  tokenizer: null,
  bbSess: null,
  headsSess: null,
  bbSource: null,
  headsUrl: null,
  idMap: null,
  manifest: null,
  protos: null,
  protoNames: [],
  labelCache: new Map(),
};

function l2norm(arr) {
  let s = 0;
  for (let i = 0; i < arr.length; i++) s += arr[i] * arr[i];
  const inv = 1 / Math.max(Math.sqrt(s), 1e-8);
  const out = new Float32Array(arr.length);
  for (let i = 0; i < arr.length; i++) out[i] = arr[i] * inv;
  return out;
}

function softmax(logits) {
  let m = -Infinity;
  for (let i = 0; i < logits.length; i++) if (logits[i] > m) m = logits[i];
  const ex = logits.map(v => Math.exp(v - m));
  const sum = ex.reduce((a, b) => a + b, 0);
  return ex.map(v => v / sum);
}

async function fetchWithCacheAndProgress(url, label, reqId) {
  self.postMessage({ type: "progress", reqId, visible: true, pct: 0, indeterminate: false });
  if ("caches" in self) {
    try {
      const cache = await caches.open("sonicdecision-onnx-v2");
      const hit = await cache.match(url);
      if (hit) {
        self.postMessage({
          type: "status",
          reqId,
          html: `⚡ Reading <code>${label}</code> from browser cache...`,
          ready: false,
          timed: true,
        });
        self.postMessage({ type: "progress", reqId, visible: true, pct: 100, indeterminate: true });
        return new Uint8Array(await hit.arrayBuffer());
      }
    } catch (ce) {
      console.warn("Cache read skipped:", ce);
    }
  }

  const resp = await fetch(url);
  if (!resp.ok) throw new Error(`HTTP ${resp.status} fetching ${label}`);
  const total = Number(resp.headers.get("content-length") || 0);
  const reader = resp.body ? resp.body.getReader() : null;
  let bytes;
  if (reader) {
    const chunks = [];
    let received = 0;
    let lastEmit = 0;
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      chunks.push(value);
      received += value.length;
      const now = performance.now();
      if (now - lastEmit > 80 || (total > 0 && received >= total)) {
        lastEmit = now;
        if (total > 0) {
          const pct = Math.min(100, Math.round((received / total) * 100));
          self.postMessage({ type: "progress", reqId, visible: true, pct, indeterminate: false });
          self.postMessage({
            type: "status",
            reqId,
            html: `Downloading <code>${label}</code>: ${(received / 1048576).toFixed(1)} / ${(total / 1048576).toFixed(1)} MiB (${pct}%)`,
            ready: false,
            timed: false,
          });
        } else {
          self.postMessage({
            type: "status",
            reqId,
            html: `Downloading <code>${label}</code>: ${(received / 1048576).toFixed(1)} MiB...`,
            ready: false,
            timed: false,
          });
        }
      }
    }
    bytes = new Uint8Array(received);
    let offset = 0;
    for (const c of chunks) {
      bytes.set(c, offset);
      offset += c.length;
    }
  } else {
    bytes = new Uint8Array(await resp.arrayBuffer());
    self.postMessage({ type: "progress", reqId, visible: true, pct: 100, indeterminate: false });
  }

  if ("caches" in self) {
    try {
      const cache = await caches.open("sonicdecision-onnx-v2");
      await cache.put(url, new Response(bytes, { headers: { "Content-Type": "application/octet-stream" } }));
    } catch (ce) {
      console.warn("Cache put skipped:", ce);
    }
  }
  return bytes;
}

async function createSessionForTier(source, preferredEp, forceWasm = false) {
  const wantGpu = !forceWasm && HAS_WEBGPU && preferredEp === "webgpu";
  const baseOpts = { graphOptimizationLevel: "basic" };
  if (wantGpu) {
    try {
      const s = await ort.InferenceSession.create(source, { ...baseOpts, executionProviders: ["webgpu"] });
      return { sess: s, ep: "webgpu" };
    } catch (e) {
      console.warn("WebGPU fallback to WASM:", e);
    }
  }
  const s = await ort.InferenceSession.create(source, { ...baseOpts, executionProviders: ["wasm"] });
  return { sess: s, ep: "wasm" };
}

async function encodeOne(text, isQuery = true) {
  let formatted = text;
  if (state.tier === "ultra") {
    formatted = isQuery
      ? `Instruct: Classify the text into the best matching category.\nQuery: ${text}`
      : text;
  } else if (state.tier === "nano") {
    formatted = (text.startsWith("query:") || text.startsWith("passage:")) ? text : `query: ${text}`;
  }
  const enc = await state.tokenizer(formatted, { truncation: true, max_length: 255 });
  const rawIds = enc.input_ids.data;
  const rawMask = enc.attention_mask.data;
  const needEos = state.tier === "ultra" && (rawIds.length === 0 || Number(rawIds[rawIds.length - 1]) !== 151643);
  const n = rawIds.length + (needEos ? 1 : 0);
  const mapped = new BigInt64Array(n);
  const mask = new BigInt64Array(n);
  for (let i = 0; i < rawIds.length; i++) {
    const id = Number(rawIds[i]);
    mapped[i] = BigInt(state.idMap ? (state.idMap[Math.min(id, state.idMap.length - 1)] ?? 3) : id);
    mask[i] = BigInt(Number(rawMask[i]));
  }
  if (needEos) {
    mapped[n - 1] = 151643n;
    mask[n - 1] = 1n;
  }
  const out = await state.bbSess.run({
    input_ids: new ort.Tensor("int64", mapped, [1, n]),
    attention_mask: new ort.Tensor("int64", mask, [1, n]),
  });
  return l2norm(out.embedding.data);
}

async function handleLoad(msg) {
  const { reqId, tier, preferredEp } = msg;
  state.ready = false;
  state.preferredEp = preferredEp;
  if (state.bbSess) { try { await state.bbSess.release(); } catch {} state.bbSess = null; }
  if (state.headsSess) { try { await state.headsSess.release(); } catch {} state.headsSess = null; }

  const isUltra = tier === "ultra";
  const isPro = tier === "pro";
  const repo = isUltra
    ? "agentex-ai/SonicDecision-Ultra"
    : (isPro ? "agentex-ai/SonicDecision-Pro" : "agentex-ai/SonicDecision-Nano");
  const baseUrl = `https://huggingface.co/${repo}/resolve/main`;
  const metaFile = isUltra ? "./web_meta_ultra.json" : (isPro ? "./web_meta_pro.json" : "./web_meta.json");
  const metaUrl = new URL(metaFile, self.location.href).href;

  self.postMessage({ type: "status", reqId, html: `1/4 Loading ${tier.toUpperCase()} metadata...`, ready: false, timed: false });
  const metaResp = await fetch(metaUrl);
  if (!metaResp.ok) throw new Error(`Missing ${metaFile}`);
  const webMeta = await metaResp.json();

  state.tier = tier;
  state.manifest = webMeta.manifest;
  state.protos = webMeta.train_protos;
  state.protoNames = webMeta.proto_names || ["ag_news", "banking77", "massive", "dair", "ragtruth", "fin"];

  if (webMeta.keep_ids) {
    let maxId = 0;
    for (let i = 0; i < webMeta.keep_ids.length; i++) {
      if (webMeta.keep_ids[i] > maxId) maxId = webMeta.keep_ids[i];
    }
    state.idMap = new Int32Array(Math.max(maxId + 1, 250037)).fill(3);
    for (let i = 0; i < webMeta.keep_ids.length; i++) {
      state.idMap[webMeta.keep_ids[i]] = i;
    }
  } else {
    state.idMap = null;
  }

  self.postMessage({ type: "status", reqId, html: `2/4 Loading tokenizer...`, ready: false, timed: false });
  const tokRepo = isUltra
    ? "microsoft/harrier-oss-v1-0.6b"
    : (isPro ? "agentex-ai/SonicDecision-Pro" : "intfloat/multilingual-e5-small");
  state.tokenizer = await AutoTokenizer.from_pretrained(tokRepo);

  self.postMessage({ type: "status", reqId, html: `3/4 Loading <code>onnx/heads.onnx</code>...`, ready: false, timed: false });
  const headsUrl = `${baseUrl}/onnx/heads.onnx`;
  const hRes = await createSessionForTier(headsUrl, preferredEp);
  state.headsSess = hRes.sess;
  state.headsUrl = headsUrl;

  const bbFile = "onnx/backbone_wasm_q4.onnx";
  const bbUrl = `${baseUrl}/${bbFile}`;
  const targetEpLabel = HAS_WEBGPU && preferredEp === "webgpu" ? "WebGPU" : "WASM SIMD";
  let bRes;
  if (!isUltra) {
    const bbBuf = await fetchWithCacheAndProgress(bbUrl, `${tier}/${bbFile}`, reqId);
    state.bbSource = bbBuf;
    self.postMessage({
      type: "status",
      reqId,
      html: `4/4 Initializing <b>${tier.toUpperCase()}</b> <code>${bbFile}</code> on <b>${targetEpLabel}</b> (background worker)...`,
      ready: false,
      timed: true,
    });
    self.postMessage({ type: "progress", reqId, visible: true, pct: 100, indeterminate: true });
    bRes = await createSessionForTier(bbBuf, preferredEp);
  } else {
    state.bbSource = bbUrl;
    self.postMessage({
      type: "status",
      reqId,
      html: `4/4 Streaming <b>ULTRA</b> <code>${bbFile}</code> (299.0 MiB Q4) into <b>${targetEpLabel}</b>...`,
      ready: false,
      timed: true,
    });
    self.postMessage({ type: "progress", reqId, visible: true, pct: 100, indeterminate: true });
    bRes = await createSessionForTier(bbUrl, preferredEp);
  }

  state.bbSess = bRes.sess;
  state.provider = bRes.ep;
  state.labelCache.clear();
  state.ready = true;
  self.postMessage({ type: "progress", reqId, visible: false, pct: 100, indeterminate: false });
  self.postMessage({ type: "loaded", reqId, tier, provider: state.provider, bbFile });
}

async function runInferenceCore(prompt, labels, mode) {
  const t0 = performance.now();
  const z = await encodeOne(prompt, true);
  const labelEmbs = [];
  for (const lb of labels) {
    const ck = `${state.tier}:${lb}`;
    if (state.labelCache.has(ck)) {
      labelEmbs.push(state.labelCache.get(ck));
    } else {
      const emb = await encodeOne(lb, false);
      state.labelCache.set(ck, emb);
      labelEmbs.push(emb);
    }
  }

  const dim = z.length;
  const muRaw = new Float32Array(dim);
  for (const e of labelEmbs) for (let i = 0; i < dim; i++) muRaw[i] += e[i] / labelEmbs.length;
  const mu = l2norm(muRaw);

  let route = "zeroshot", gateSim = 0;
  const gateThr = state.manifest?.gate_thr ?? (state.tier === "nano" ? 0.99 : 0.90);
  if (state.protos && state.protos.length) {
    let bestIdx = 0, bestS = -1;
    state.protos.forEach((p, idx) => {
      let s = 0;
      for (let i = 0; i < dim; i++) s += mu[i] * p[i];
      if (s > bestS) { bestS = s; bestIdx = idx; }
    });
    gateSim = bestS;
    if (gateSim >= gateThr) route = `expert:${state.protoNames[bestIdx] || bestIdx}`;
  }

  let q;
  const inNames = state.headsSess.inputNames || [];
  if (state.tier === "pro") {
    const flatCe = new Float32Array(labelEmbs.length * dim);
    labelEmbs.forEach((e, idx) => flatCe.set(e, idx * dim));
    const feeds = inNames.includes("zx")
      ? { zx: new ort.Tensor("float32", z, [1, dim]), z_menu: new ort.Tensor("float32", flatCe, [labelEmbs.length, dim]) }
      : { sx: new ort.Tensor("float32", z, [1, dim]), mu_c: new ort.Tensor("float32", mu, [1, dim]) };
    const hOut = await state.headsSess.run(feeds);
    const outKey = Object.keys(hOut)[0];
    q = l2norm(hOut[outKey].data);
    if (hOut.gate_sim) gateSim = Number(hOut.gate_sim.data[0]);
    if (hOut.route_idx) {
      const rIdx = Number(hOut.route_idx.data[0]);
      if (gateSim >= gateThr) route = `expert:${state.protoNames[rIdx] || rIdx}`;
    }
  } else {
    const hOut = await state.headsSess.run({
      z: new ort.Tensor("float32", z, [1, dim]),
      menu_proto: new ort.Tensor("float32", mu, [1, dim]),
    });
    q = l2norm(hOut.z_out.data);
  }

  const tau = state.manifest?.effective_tau ?? 0.05465;
  const logits = labelEmbs.map(e => {
    let dot = 0;
    for (let i = 0; i < dim; i++) dot += q[i] * e[i];
    return dot / tau;
  });
  const probs = softmax(logits);
  const elapsed = performance.now() - t0;

  return { probs, labels, mode, route, gateSim, elapsed, tier: state.tier, provider: state.provider };
}

async function handleInfer(msg) {
  const { reqId, prompt, labels, mode } = msg;
  if (!state.ready) throw new Error("Model is not loaded yet.");
  try {
    const res = await runInferenceCore(prompt, labels, mode);
    self.postMessage({ type: "result", reqId, ...res });
  } catch (err) {
    if (state.provider === "webgpu" && state.bbSource && state.headsUrl) {
      self.postMessage({
        type: "status",
        reqId,
        html: `⚠️ WebGPU runtime fallback to WASM SIMD (<code>${err.message || err}</code>)...`,
        ready: false,
        timed: true,
      });
      if (state.bbSess) { try { await state.bbSess.release(); } catch {} }
      if (state.headsSess) { try { await state.headsSess.release(); } catch {} }
      const hRes = await createSessionForTier(state.headsUrl, "wasm", true);
      const bRes = await createSessionForTier(state.bbSource, "wasm", true);
      state.headsSess = hRes.sess;
      state.bbSess = bRes.sess;
      state.provider = "wasm";
      state.labelCache.clear();
      const res = await runInferenceCore(prompt, labels, mode);
      self.postMessage({ type: "provider_switched", reqId, provider: "wasm" });
      self.postMessage({ type: "result", reqId, ...res });
      return;
    }
    throw err;
  }
}

self.onmessage = async (event) => {
  const msg = event.data;
  try {
    if (msg.type === "load") {
      await handleLoad(msg);
    } else if (msg.type === "infer") {
      await handleInfer(msg);
    }
  } catch (err) {
    console.error("Worker error:", err);
    self.postMessage({ type: "progress", reqId: msg.reqId, visible: false, pct: 0, indeterminate: false });
    self.postMessage({ type: "error", reqId: msg.reqId, stage: msg.type, message: String(err?.message || err) });
  }
};
