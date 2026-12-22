"""SonicDecision Interactive Gradio Studio (Multilingual Text + Image + Video + Batch).

Designed for ModelScope Studio (free 2vCPU/8GB) with background lazy-loading so
Gradio binds port 7860 within seconds, bilingual EN/ZH UI & separated presets,
3-tier selector (Nano / Pro / Ultra), and open-vocabulary DINOv2-small Image/Video bridge.
"""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import threading
import time
from typing import Dict, List, Optional, Sequence, Tuple

import gradio as gr
import numpy as np
from PIL import Image

MS_ORG = os.environ.get("SONICDECISION_MS_ORG", "agentex")
HF_ORG = os.environ.get("SONICDECISION_HF_ORG", "agentex-ai")
MS_TOKEN = os.environ.get("MODELSCOPE_API_TOKEN") or os.environ.get("MS_TOKEN") or None
HF_TOKEN = os.environ.get("HF_TOKEN") or None

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)

_DEPS_LOCK = threading.Lock()
_DEPS_READY = False
_ENGINES_LOCK = threading.Lock()
_ENGINES: Dict[str, "SonicDecisionEngine"] = {}
_ENGINE_ERRORS: Dict[str, str] = {}


def _ensure_deps() -> None:
    global _DEPS_READY
    if _DEPS_READY:
        return
    with _DEPS_LOCK:
        if _DEPS_READY:
            return
        for mod, pkg in [
            ("onnxruntime", "onnxruntime>=1.19.0"),
            ("safetensors", "safetensors>=0.4.5"),
            ("imageio", "imageio[ffmpeg]>=2.34.0"),
        ]:
            if importlib.util.find_spec(mod) is None:
                subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])
        try:
            from transformers import AutoTokenizer, Dinov2Config, Dinov2Model  # noqa: F401
        except ImportError:
            subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "huggingface-hub>=1.3.0,<2.0"])
        _DEPS_READY = True


def l2_norm(x: np.ndarray, axis: int = -1, eps: float = 1e-8) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=axis, keepdims=True), eps)


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    x_shift = x - np.max(x, axis=axis, keepdims=True)
    e = np.exp(x_shift)
    return e / np.sum(e, axis=axis, keepdims=True)


def dequant_state_dict(raw: dict, prefix: str) -> dict:
    out = {}
    q_bases = set()
    for k in raw:
        if k.startswith(prefix) and k[len(prefix) :].endswith(".q"):
            q_bases.add(k[len(prefix) : -2])
    for base in q_bases:
        out[base] = raw[prefix + base + ".q"].float() * raw[prefix + base + ".s"].float()
    for k, v in raw.items():
        if not k.startswith(prefix):
            continue
        sub = k[len(prefix) :]
        if sub.endswith(".q") or sub.endswith(".s"):
            continue
        out[sub] = v.float()
    return out


class VisionBridge:
    """Frozen DINOv2-small + 2-layer open-vocabulary projection head."""

    def __init__(self, vision_st_path: str) -> None:
        import torch
        import torch.nn as nn
        from safetensors.torch import load_file as load_safetensors_torch
        from transformers import Dinov2Config, Dinov2Model

        self.torch = torch
        raw = load_safetensors_torch(vision_st_path, device="cpu")
        dino_cfg = Dinov2Config(
            image_size=518,
            patch_size=14,
            hidden_size=384,
            num_hidden_layers=12,
            num_attention_heads=6,
            mlp_ratio=4,
            qkv_bias=True,
            layerscale_value=1.0,
        )
        self.dino = Dinov2Model(dino_cfg)
        dino_sd = dequant_state_dict(raw, "dino.")
        target_keys = set(self.dino.state_dict().keys())
        if any("attention.attention.query" in k for k in target_keys):
            dino_sd = {
                k.replace(".attention.q_proj.", ".attention.attention.query.")
                .replace(".attention.k_proj.", ".attention.attention.key.")
                .replace(".attention.v_proj.", ".attention.attention.value.")
                .replace(".attention.o_proj.", ".attention.output.dense."): v
                for k, v in dino_sd.items()
            }
        self.dino.load_state_dict(dino_sd, strict=True)

        self.proj = nn.Module()
        self.proj.net = nn.Sequential(
            nn.LayerNorm(768),
            nn.Linear(768, 1024),
            nn.GELU(),
            nn.Dropout(0.0),
            nn.LayerNorm(1024),
            nn.Linear(1024, 384),
        )
        self.proj.load_state_dict(dequant_state_dict(raw, "proj."), strict=True)
        self.dino.eval()
        self.proj.eval()

    def encode_images(self, images: Sequence[Image.Image]) -> np.ndarray:
        torch = self.torch
        with torch.inference_mode():
            tensors = []
            for img in images:
                im = img.convert("RGB").resize((224, 224), Image.BICUBIC)
                arr = (np.transpose(np.asarray(im, dtype=np.float32) / 255.0, (2, 0, 1)) - IMAGENET_MEAN) / IMAGENET_STD
                tensors.append(arr)
            pixel_values = torch.from_numpy(np.stack(tensors, axis=0))
            out = self.dino(pixel_values=pixel_values).last_hidden_state
            feat = torch.cat([out[:, 0, :], out[:, 1:, :].mean(dim=1)], dim=-1)
            emb = self.proj.net(feat).numpy().astype(np.float32)
            return l2_norm(emb, axis=-1)


class SonicDecisionEngine:
    """CPU ONNX Runtime inference engine for SonicDecision-Nano / Pro / Ultra."""

    def __init__(self, tier: str = "Nano") -> None:
        _ensure_deps()
        import onnxruntime as ort
        from safetensors import safe_open
        from transformers import AutoTokenizer

        self.tier = tier
        repo_name = f"SonicDecision-{tier}"
        allow_files = [
            "manifest.json",
            "config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "backbone.safetensors",
            "heads.safetensors",
            "vision_bridge.safetensors",
            "onnx/backbone_wasm_q4.onnx",
            "onnx/backbone_fp16.onnx",
            "onnx/backbone.onnx",
            "onnx/heads.onnx",
        ]
        local_override = os.environ.get("SONICDECISION_LOCAL_DIR") if tier == "Nano" else None
        if local_override and os.path.isdir(local_override):
            self.pack_dir = local_override
        else:
            self.pack_dir = self._download_pack(repo_name, allow_files)

        with open(os.path.join(self.pack_dir, "manifest.json"), "r", encoding="utf-8") as f:
            self.manifest = json.load(f)

        default_tau = {"Nano": 0.05465, "Pro": 0.06325, "Ultra": 0.05855}.get(tier, 0.05465)
        default_thr = 0.99 if tier == "Nano" else 0.90
        self.effective_tau = float(self.manifest.get("effective_tau", default_tau))
        self.gate_thr = float(self.manifest.get("gate_thr", default_thr))

        self.tokenizer = AutoTokenizer.from_pretrained(self.pack_dir)
        self.id_map = None
        bb_st = os.path.join(self.pack_dir, "backbone.safetensors")
        if tier == "Nano" and os.path.exists(bb_st):
            with safe_open(bb_st, framework="pt") as sf:
                bb_meta = json.loads((sf.metadata() or {}).get("meta", "{}"))
            keep_ids = bb_meta.get("keep_ids")
            if keep_ids is not None:
                orig_vocab = max(int(max(keep_ids)) + 1, getattr(self.tokenizer, "vocab_size", 250037))
                self.id_map = np.full(orig_vocab, 3 if 3 < len(keep_ids) else 0, dtype=np.int64)
                self.id_map[np.asarray(keep_ids, dtype=np.int64)] = np.arange(len(keep_ids), dtype=np.int64)

        self.train_protos: Optional[np.ndarray] = None
        self.proto_names: List[str] = ["ag_news", "banking77", "massive", "dair", "ragtruth", "fin"]
        heads_st = os.path.join(self.pack_dir, "heads.safetensors")
        if os.path.exists(heads_st):
            with safe_open(heads_st, framework="pt") as sf:
                h_meta = json.loads((sf.metadata() or {}).get("meta", "{}"))
                if isinstance(h_meta.get("slots"), list):
                    self.proto_names = [str(s) for s in h_meta["slots"]]
                elif isinstance(h_meta.get("proto_names"), list):
                    self.proto_names = [str(s) for s in h_meta["proto_names"]]
                if "meta.train_protos" in sf.keys():
                    self.train_protos = l2_norm(sf.get_tensor("meta.train_protos").float().numpy(), axis=-1)

        bb_path = None
        for cand in ["onnx/backbone_wasm_q4.onnx", "onnx/backbone_fp16.onnx", "onnx/backbone.onnx"]:
            p = os.path.join(self.pack_dir, cand)
            if os.path.exists(p):
                bb_path = p
                break
        if bb_path is None:
            raise FileNotFoundError(
                f"{repo_name} ONNX backbone is not yet synced on ModelScope. "
                f"Please use SonicDecision-Nano here or try {tier} on HuggingFace Space."
            )

        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = min(4, os.cpu_count() or 2)
        self.bb_sess = ort.InferenceSession(bb_path, sess_options=sess_opts, providers=["CPUExecutionProvider"])
        self.heads_sess = ort.InferenceSession(
            os.path.join(self.pack_dir, "onnx", "heads.onnx"), sess_options=sess_opts, providers=["CPUExecutionProvider"]
        )
        self.bb_file = os.path.basename(bb_path)

        vis_path = os.path.join(self.pack_dir, "vision_bridge.safetensors")
        self.vision = VisionBridge(vis_path) if (tier == "Nano" and os.path.exists(vis_path)) else None
        self._label_cache: Dict[str, np.ndarray] = {}

    @staticmethod
    def _download_pack(repo_name: str, allow_files: List[str]) -> str:
        try:
            from modelscope.hub.api import HubApi
            from modelscope.hub.snapshot_download import snapshot_download as ms_download

            if MS_TOKEN:
                HubApi().login(MS_TOKEN)
            return ms_download(model_id=f"{MS_ORG}/{repo_name}", allow_patterns=allow_files)
        except Exception as ms_err:
            print(f"[SonicDecision] ModelScope download fallback ({ms_err})")
            from huggingface_hub import snapshot_download as hf_download

            return hf_download(repo_id=f"{HF_ORG}/{repo_name}", token=HF_TOKEN, allow_patterns=allow_files)

    def encode_texts(self, texts: Sequence[str], max_length: int = 256, is_query: bool = True) -> np.ndarray:
        if self.tier == "Ultra":
            formatted = [
                f"Instruct: Classify the text into the best matching category.\nQuery: {t}" if is_query else t
                for t in texts
            ]
        elif self.tier == "Nano":
            formatted = [t if t.startswith(("query:", "passage:")) else f"query: {t}" for t in texts]
        else:
            formatted = list(texts)

        toks = self.tokenizer(formatted, padding=True, truncation=True, max_length=max_length - 1, return_tensors="np")
        input_ids = toks["input_ids"].astype(np.int64)
        attn = toks["attention_mask"].astype(np.int64)

        if self.tier == "Ultra":
            eos_col = np.full((input_ids.shape[0], 1), 151643, dtype=np.int64)
            one_col = np.ones((attn.shape[0], 1), dtype=np.int64)
            input_ids = np.concatenate([input_ids, eos_col], axis=1)
            attn = np.concatenate([attn, one_col], axis=1)
        elif self.id_map is not None:
            input_ids = self.id_map[np.clip(input_ids, 0, len(self.id_map) - 1)]

        emb = self.bb_sess.run(None, {"input_ids": input_ids, "attention_mask": attn})[0]
        return l2_norm(emb.astype(np.float32), axis=-1)

    def encode_labels_cached(self, labels: Sequence[str]) -> np.ndarray:
        missing = [lb for lb in labels if lb not in self._label_cache]
        if missing:
            embs = self.encode_texts(missing, max_length=96, is_query=False)
            for lb, e in zip(missing, embs):
                self._label_cache[lb] = e
        return np.stack([self._label_cache[lb] for lb in labels], axis=0)

    def _score_embeddings(
        self,
        z: np.ndarray,
        labels: Sequence[str],
        *,
        use_heads: bool = True,
        escalation_threshold: float = 0.60,
        tau: Optional[float] = None,
    ) -> Dict[str, object]:
        t_eff = self.effective_tau if tau is None else tau
        ce = self.encode_labels_cached(labels)
        mu = l2_norm(np.mean(ce, axis=0, keepdims=True), axis=-1).astype(np.float32)

        route = "zeroshot"
        gate_sim = 0.0
        if self.train_protos is not None:
            sims = (mu @ self.train_protos.T)[0]
            best_slot = int(np.argmax(sims))
            gate_sim = float(sims[best_slot])
            if use_heads and gate_sim >= self.gate_thr:
                slot_name = self.proto_names[best_slot] if best_slot < len(self.proto_names) else f"slot_{best_slot}"
                route = f"expert:{slot_name}"

        if use_heads:
            in_names = [i.name for i in self.heads_sess.get_inputs()]
            if "zx" in in_names:
                q = self.heads_sess.run(None, {"zx": z.astype(np.float32), "z_menu": ce.astype(np.float32)})[0]
            elif "sx" in in_names:
                q, gsim, ridx = self.heads_sess.run(None, {"sx": z.astype(np.float32), "mu_c": mu})
                gate_sim = float(gsim[0])
                idx = int(ridx[0])
                if gate_sim >= self.gate_thr:
                    route = f"expert:{self.proto_names[idx] if idx < len(self.proto_names) else idx}"
            else:
                q = self.heads_sess.run(None, {"z": z.astype(np.float32), "menu_proto": mu})[0]
            q = l2_norm(q.astype(np.float32), axis=-1)
        else:
            q = z

        probs = softmax((q @ ce.T)[0] / t_eff)
        order = np.argsort(-probs)
        best_idx = int(order[0])
        conf = float(probs[best_idx])
        second = float(probs[order[1]]) if len(order) > 1 else 0.0
        return {
            "tier": self.tier,
            "choice": labels[best_idx],
            "probs": {labels[i]: float(probs[i]) for i in range(len(labels))},
            "confidence": conf,
            "margin": conf - second,
            "route": route,
            "gate_sim": gate_sim,
            "needs_escalation": conf < escalation_threshold,
            "escalation_threshold": escalation_threshold,
        }

    def classify_text(self, prompt: str, labels: Sequence[str], escalation_threshold: float = 0.60) -> Dict[str, object]:
        t0 = time.perf_counter()
        z = self.encode_texts([prompt], max_length=384, is_query=True)
        res = self._score_embeddings(z, labels, use_heads=True, escalation_threshold=escalation_threshold)
        res["latency_ms"] = (time.perf_counter() - t0) * 1000.0
        return res

    def classify_image(self, image: Image.Image, labels: Sequence[str], escalation_threshold: float = 0.60) -> Dict[str, object]:
        t0 = time.perf_counter()
        z = self.vision.encode_images([image])
        res = self._score_embeddings(z, labels, use_heads=False, escalation_threshold=escalation_threshold, tau=0.07)
        res["route"] = "vision:dinov2_open_vocab"
        res["latency_ms"] = (time.perf_counter() - t0) * 1000.0
        return res

    def classify_video(
        self, video_path: str, labels: Sequence[str], escalation_threshold: float = 0.60, num_frames: int = 4
    ) -> Tuple[Dict[str, object], List[Image.Image]]:
        import imageio.v3 as iio

        t0 = time.perf_counter()
        frames_np = iio.imread(video_path)
        if frames_np.ndim == 3:
            frames_np = frames_np[None, ...]
        total = len(frames_np)
        idxs = np.linspace(0, max(total - 1, 0), num=min(num_frames, max(total, 1)), dtype=int)
        pil_frames = [Image.fromarray(frames_np[i]).convert("RGB") for i in idxs]
        z_video = l2_norm(np.mean(self.vision.encode_images(pil_frames), axis=0, keepdims=True), axis=-1)
        res = self._score_embeddings(z_video, labels, use_heads=False, escalation_threshold=escalation_threshold, tau=0.07)
        res["route"] = f"video:{len(pil_frames)}f_temporal_pool"
        res["latency_ms"] = (time.perf_counter() - t0) * 1000.0
        return res, pil_frames


def get_engine(tier: str = "Nano") -> SonicDecisionEngine:
    if tier in _ENGINES:
        return _ENGINES[tier]
    with _ENGINES_LOCK:
        if tier not in _ENGINES:
            _ENGINES[tier] = SonicDecisionEngine(tier=tier)
        return _ENGINES[tier]


def _bg_warmup() -> None:
    try:
        get_engine("Nano")
        print("[SonicDecision Studio] Nano background warmup complete!")
    except Exception as e:
        _ENGINE_ERRORS["Nano"] = str(e)
        print(f"[SonicDecision Studio] Warmup error: {e}")


threading.Thread(target=_bg_warmup, daemon=True).start()


def parse_labels(raw_text: str) -> List[str]:
    return [line.strip() for line in raw_text.splitlines() if line.strip()]


def format_status_md(res: Dict[str, object], lang: str = "中文") -> str:
    esc = bool(res["needs_escalation"])
    is_zh = lang == "中文"
    if is_zh:
        badge = (
            f"### ⚠️ 触发 System-2 级联告警 (`p_max = {res['confidence']:.1%} < {res['escalation_threshold']:.0%}`)"
            if esc
            else f"### ✅ System-1 极速放行 (`{res['choice']}`)"
        )
        decision_val = "⚠️ 交由 System-2（System-1 主动弃权）" if esc else f"`{res['choice']}`"
        return (
            f"{badge}\n\n"
            f"| 指标 | 数值 |\n| :--- | :--- |\n"
            f"| **当前模型** | `SonicDecision-{res['tier']}` |\n"
            f"| **最终决策** | {decision_val} |\n"
            f"| **校准置信度 (`p_max`)** | **{res['confidence']:.2%}** |\n"
            f"| **Top-1 / Top-2 边际** | `{res['margin']:.2%}` |\n"
            f"| **路由 / 门控相似度** | `{res['route']}` (`sim={res['gate_sim']:.4f}`) |\n"
            f"| **CPU 端到端耗时** | **`{res['latency_ms']:.1f} ms`** |\n"
        )
    badge = (
        f"### ⚠️ Escalate to System-2 LLM (`p_max = {res['confidence']:.1%} < {res['escalation_threshold']:.0%}`)"
        if esc
        else f"### ✅ System-1 Fast Path (`{res['choice']}`)"
    )
    decision_val = "⚠️ Deferred to System-2 (Abstained)" if esc else f"`{res['choice']}`"
    return (
        f"{badge}\n\n"
        f"| Metric | Value |\n| :--- | :--- |\n"
        f"| **Active Model** | `SonicDecision-{res['tier']}` |\n"
        f"| **Decision** | {decision_val} |\n"
        f"| **Calibrated Confidence (`p_max`)** | **{res['confidence']:.2%}** |\n"
        f"| **Top-1 vs Top-2 Margin** | `{res['margin']:.2%}` |\n"
        f"| **Route / Gate Similarity** | `{res['route']}` (`sim={res['gate_sim']:.4f}`) |\n"
        f"| **End-to-End CPU Latency** | **`{res['latency_ms']:.1f} ms`** |\n"
    )


def run_text_demo(tier: str, lang: str, mode: str, prompt: str, labels_text: str, esc_thr: float):
    if not prompt or not prompt.strip():
        return {}, "请输入文本 / Please enter a prompt."
    try:
        eng = get_engine(tier)
    except Exception as e:
        return {}, f"### ℹ️ Model `{tier}` unavailable on this Studio\n\n`{e}`"

    if mode.startswith("Noul"):
        labels = (
            ["True — 是 / 事实一致 / 无幻觉", "False — 否 / 矛盾 / 存在幻觉"]
            if lang == "中文"
            else ["True — Yes / Supported / Grounded", "False — No / Contradicted / Hallucinated"]
        )
    elif mode.startswith("Score"):
        labels = (
            ["1 - 极差", "2 - 较差", "3 - 中性", "4 - 良好", "5 - 极佳"]
            if lang == "中文"
            else ["1 - Very Poor", "2 - Poor", "3 - Neutral", "4 - Good", "5 - Excellent"]
        )
    else:
        labels = parse_labels(labels_text)
        if len(labels) < 2:
            return {}, "请至少输入 2 个候选标签 / Please provide at least 2 candidate options."

    res = eng.classify_text(prompt.strip(), labels, escalation_threshold=float(esc_thr))
    md = format_status_md(res, lang=lang)
    if mode.startswith("Score"):
        exp_score = sum((i + 1) * res["probs"][lb] for i, lb in enumerate(labels))
        md += f"\n**Expected Ordinal Score / 期望分值**: **`{exp_score:.2f} / 5.00`**"
    return res["probs"], md


def run_image_demo(lang: str, image: Optional[Image.Image], labels_text: str, esc_thr: float):
    if image is None:
        return {}, "请上传图片或点击下方预制案例 / Please upload an image or click a preset below."
    labels = parse_labels(labels_text)
    if len(labels) < 2:
        return {}, "请至少提供 2 个候选标签 / Please provide at least 2 labels."
    eng = get_engine("Nano")
    res = eng.classify_image(image, labels, escalation_threshold=float(esc_thr))
    return res["probs"], format_status_md(res, lang=lang)


def run_video_demo(lang: str, video_path: Optional[str], labels_text: str, esc_thr: float):
    if not video_path:
        return {}, [], "请上传短视频或点击下方预制案例 / Please upload a video or click a preset below."
    labels = parse_labels(labels_text)
    if len(labels) < 2:
        return {}, [], "请至少提供 2 个候选标签 / Please provide at least 2 labels."
    eng = get_engine("Nano")
    res, frames = eng.classify_video(video_path, labels, escalation_threshold=float(esc_thr), num_frames=4)
    return res["probs"], frames, format_status_md(res, lang=lang)


def run_batch_demo(tier: str, lang: str, context: str, esc_thr: float):
    is_zh = lang == "中文"
    if not context or not context.strip():
        return "请输入共享上下文。" if is_zh else "Please enter a shared context."
    try:
        eng = get_engine(tier)
    except Exception as e:
        return f"### ℹ️ `{tier}` 暂不可用: `{e}`" if is_zh else f"### ℹ️ `{tier}` unavailable: `{e}`"
    t0 = time.perf_counter()
    z = eng.encode_texts([context.strip()], max_length=384, is_query=True)
    questions = (
        [
            ("主题路由 (Choice)", ["国际时政", "体育赛事", "商业财经", "前沿科技"]),
            ("金融情感 (Choice)", ["利好 / 积极", "中性 / 持平", "利空 / 消极"]),
            ("紧急故障拦截 (Noul)", ["是，紧急线上故障或事故", "否，常规信息公告"]),
        ]
        if is_zh
        else [
            ("Topic Routing (Choice)", ["World News", "Sports", "Business & Finance", "Science & Technology"]),
            ("Financial Sentiment (Choice)", ["Positive financial outlook", "Neutral report", "Negative financial risk"]),
            ("Urgent Incident? (Noul)", ["Yes, urgent incident or outage", "No, routine informational update"]),
        ]
    )
    rows = []
    for title, labels in questions:
        r = eng._score_embeddings(z, labels, use_heads=True, escalation_threshold=float(esc_thr))
        flag = "⚠️ S2" if r["needs_escalation"] else "✅ S1"
        rows.append(f"| **{title}** | `{r['choice']}` | `{r['confidence']:.1%}` | `{r['margin']:.1%}` | {flag} |")
    total_ms = (time.perf_counter() - t0) * 1000.0
    if is_zh:
        return (
            f"### ⚡ 单次编码（`{tier}`）→ 3 项并行决策，总耗时 **`{total_ms:.1f} ms`**\n\n"
            f"| 问题 | 决策结果 | 置信度 | 边际 | 路由 |\n| :--- | :--- | :---: | :---: | :---: |\n"
            + "\n".join(rows)
        )
    return (
        f"### ⚡ Single Context Encode (`{tier}`) → 3 Parallel Decisions in **`{total_ms:.1f} ms`**\n\n"
        f"| Question | Decision | Confidence | Margin | Route |\n| :--- | :--- | :---: | :---: | :---: |\n"
        + "\n".join(rows)
    )


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
IMG_DIR = os.path.join(BASE_DIR, "examples", "images")
VID_DIR = os.path.join(BASE_DIR, "examples", "videos")

ZH_TEXT_EXAMPLES = [
    ["Nano", "中文", "Choice", "帮我定一个明天早上七点半的闹钟，并提醒我带雨伞。", "播放音乐 (play_music)\n查询天气 (weather_query)\n设置闹钟 (alarm_set)\n发送邮件 (email_send)\n日程安排 (calendar_set)", 0.60],
    ["Nano", "中文", "Choice", "国产开源大模型在端侧推理框架上实现 4-bit 量化突破，单卡吞吐提升至每秒 3500 次查询。", "国际时政\n体育赛事\n商业财经\n前沿科技", 0.60],
    ["Nano", "中文", "Choice", "我刚才在超市刷储蓄卡两次都被拒付了，但是卡里余额明明是够的。", "刷卡消费未识别\n银行卡支付被拒\n挂失或盗刷卡片\n查询外币汇率\n申请交易退款", 0.60],
    ["Nano", "中文", "Choice", "公司第三季度云服务营收同比增长 34.2%，毛利率创历史新高，经营性现金流大幅转正。", "利好 / 积极\n中性 / 持平\n利空 / 消极", 0.60],
    ["Nano", "中文", "Noul", "参考资料：埃菲尔铁塔位于法国巴黎战神广场，于 1889 年为世界博览会建成。\n待核验陈述：埃菲尔铁塔于 1925 年在英国伦敦建成。", "True\nFalse", 0.60],
    ["Nano", "中文", "Choice", "奖杯放不进手提箱里，因为它太大了。请问这里的“它”指的是什么？", "奖杯\n手提箱", 0.60],
]

EN_TEXT_EXAMPLES = [
    ["Nano", "English", "Choice", "NVIDIA unveiled its next-generation Blackwell Ultra GPU architecture with 288 GB of HBM3e memory for AI inference clusters.", "World\nSports\nBusiness\nSci/Tech", 0.60],
    ["Nano", "English", "Choice", "My contactless debit card was declined twice at the supermarket even though my checking balance is sufficient.", "card_payment_not_recognised\ndeclined_card_payment\nlost_or_stolen_card\nexchange_rate\nrequest_refund", 0.60],
    ["Nano", "English", "Choice", "Set an alarm for 7:30 AM tomorrow and remind me to bring an umbrella.", "play_music\nweather_query\nalarm_set\nemail_send\ncalendar_set", 0.60],
    ["Nano", "English", "Choice", "Operating profit rose 18.4% year-over-year to EUR 42.6 million as cloud subscription margins expanded.", "Positive\nNeutral\nNegative", 0.60],
    ["Nano", "English", "Noul", "Context: The Eiffel Tower in Paris was completed in 1889.\nClaim: The Eiffel Tower was built in 1925 in London.", "True\nFalse", 0.60],
    ["Nano", "English", "Choice", "The trophy doesn't fit into the brown suitcase because it is too large. What does 'it' refer to?", "The trophy\nThe brown suitcase", 0.60],
]

ZH_IMAGE_EXAMPLES = [
    ["中文", os.path.join(IMG_DIR, "cat.jpg"), "一只可爱的橘猫\n一辆红色跑车\n一碗日式拉面\n雪山与冰川湖\n一只金毛犬", 0.60],
    ["中文", os.path.join(IMG_DIR, "sports_car.jpg"), "一辆红色跑车\n一只橘猫\n一碗拉面\n雪山与湖泊\n一架民航客机", 0.60],
    ["中文", os.path.join(IMG_DIR, "ramen.jpg"), "一碗日式豚骨拉面\n一份意式披萨\n一盘寿司\n一杯冰咖啡\n一只橘猫", 0.60],
    ["中文", os.path.join(IMG_DIR, "mountain.jpg"), "雪山与冰川湖风景\n阳光热带海滩\n繁华城市夜景\n公路红色跑车\n一碗热拉面", 0.60],
]

EN_IMAGE_EXAMPLES = [
    ["English", os.path.join(IMG_DIR, "cat.jpg"), "a photo of a cute orange cat\na photo of a red sports car\na bowl of Japanese ramen noodles\na snow-capped alpine mountain and lake\na photo of a golden retriever dog", 0.60],
    ["English", os.path.join(IMG_DIR, "sports_car.jpg"), "a photo of a red sports car\na photo of a cute orange cat\na bowl of Japanese ramen\na snow mountain and lake\na commercial airplane", 0.60],
    ["English", os.path.join(IMG_DIR, "ramen.jpg"), "a bowl of Japanese ramen soup\na pepperoni pizza\na plate of sushi\na cup of iced coffee\na cute orange cat", 0.60],
    ["English", os.path.join(IMG_DIR, "mountain.jpg"), "snow-capped mountain and turquoise glacial lake\nsunny tropical beach with palm trees\nbusy downtown city skyline at night\nred sports car on a highway\na bowl of hot ramen", 0.60],
]

ZH_VIDEO_EXAMPLES = [
    ["中文", os.path.join(VID_DIR, "alpine_lake_drone.mp4"), "雪山与冰川湖航拍风景\n热气腾腾的日式拉面特写\n一只坐在窗边的橘猫\n海滨公路上的红色跑车", 0.60],
    ["中文", os.path.join(VID_DIR, "orange_cat_window.mp4"), "一只坐在窗边的橘猫\n雪山冰川湖航拍\n热气腾腾的日式拉面\n城市街道交通", 0.60],
    ["中文", os.path.join(VID_DIR, "ramen_closeup.mp4"), "热气腾腾的日式豚骨拉面特写\n一只可爱的橘猫肖像\n雪山倒映在冰川湖中\n日落海滨的红色跑车", 0.60],
]

EN_VIDEO_EXAMPLES = [
    ["English", os.path.join(VID_DIR, "alpine_lake_drone.mp4"), "aerial drone view of a snow mountain and glacial lake\nclose-up of cooking hot ramen noodles\na cute cat sitting near a sunlit window\na red sports car driving on a coastal road", 0.60],
    ["English", os.path.join(VID_DIR, "orange_cat_window.mp4"), "a cute orange cat sitting near a sunlit window\naerial drone view of a snow mountain lake\nsteaming bowl of Japanese ramen noodles\nbusy city street traffic", 0.60],
    ["English", os.path.join(VID_DIR, "ramen_closeup.mp4"), "steaming bowl of Japanese tonkotsu ramen food closeup\na cute orange tabby cat portrait\nsnow-capped mountain reflection in lake\na sleek red sports car at sunset", 0.60],
]

HEADER_ZH = """
# ⚡ SonicDecision — 纯 JEPA 多语言 System-1 决策路由模型
**零自回归解码** · `63.5 – 327.3 MiB` · **开放词表 `DINOv2-small` 视觉桥（96.6% CIFAR-10 / 99.0% 4 帧视频）** · **温度校准 System-2 级联**

[![在线文档](https://img.shields.io/badge/📚_在线文档-中文-6366f1)](https://sonicdecision-docs.vercel.app/zh/)
[![Nano](https://img.shields.io/badge/🤗_Nano-63.5_MiB-blue)](https://huggingface.co/agentex-ai/SonicDecision-Nano)
[![Pro](https://img.shields.io/badge/🤗_Pro-200.2_MiB_·_256K-indigo)](https://huggingface.co/agentex-ai/SonicDecision-Pro)
[![Ultra](https://img.shields.io/badge/🤗_Ultra-327.3_MiB_·_85.95%25-purple)](https://huggingface.co/agentex-ai/SonicDecision-Ultra)
[![GitHub](https://img.shields.io/badge/GitHub-五语言_SDK-black)](https://github.com/agentex-ai/SonicDecision)
"""

HEADER_EN = """
# ⚡ SonicDecision — Pure-JEPA Multilingual System-1 Decision Router
**Zero Autoregressive Decoding** · `63.5 – 327.3 MiB` · **Open-Vocab `DINOv2-small` Vision Bridge (96.6% CIFAR-10 / 99.0% Video)** · **Calibrated System-2 Cascade**

[![Docs](https://img.shields.io/badge/📚_Docs-English-6366f1)](https://sonicdecision-docs.vercel.app)
[![Nano](https://img.shields.io/badge/🤗_Nano-63.5_MiB-blue)](https://huggingface.co/agentex-ai/SonicDecision-Nano)
[![Pro](https://img.shields.io/badge/🤗_Pro-200.2_MiB_·_256K-indigo)](https://huggingface.co/agentex-ai/SonicDecision-Pro)
[![Ultra](https://img.shields.io/badge/🤗_Ultra-327.3_MiB_·_85.95%25-purple)](https://huggingface.co/agentex-ai/SonicDecision-Ultra)
[![GitHub](https://img.shields.io/badge/GitHub-5--Language_SDKs-black)](https://github.com/agentex-ai/SonicDecision)
"""

LINEUP_ZH = """
---
### SonicDecision 纯 JEPA 多语言三档矩阵（24,245 全量基准 + 600 零泄露 OOD）

| 档位 | 核心体积 | 24,245 全量 | 600 OOD | 图像 (C10 / C100) | 视频 (4 帧) | 上下文 | 校准 (`ECE-15`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **[SonicDecision-Nano](https://modelscope.cn/models/agentex/SonicDecision-Nano)** | `63.5 MiB` (`+23.1` 视觉) | `82.11%` | `70.33%` | `96.5%` / `87.5%` | `97.0%` | `512` (`64K` 分块) | `0.0712` |
| **[SonicDecision-Pro](https://modelscope.cn/models/agentex/SonicDecision-Pro)** ★ | `200.2 MiB` (原生多模态) | `83.75%` | `74.33%` | `91.0%` / `71.5%` | `91.0%` | **`256K` 原生** | `0.0616` |
| **[SonicDecision-Ultra](https://modelscope.cn/models/agentex/SonicDecision-Ultra)** 🔥 | `327.3 MiB` (`+23.7` 视觉) | **`85.95%`** | **`87.67%`** | **`96.6%` / `88.2%`** | **`99.0%`** | **`32K` 原生** (`256K`) | **`0.0599`** |
"""

LINEUP_EN = """
---
### SonicDecision Pure-JEPA Multilingual 3-Tier Lineup (24,245 Full Jev + 600 Unseen OOD)

| Tier | Footprint | Full Jev | Unseen OOD | Image (C10 / C100) | Video (4-Frame) | Context | Calibration (`ECE-15`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **[SonicDecision-Nano](https://huggingface.co/agentex-ai/SonicDecision-Nano)** | `63.5 MiB` (`+23.1` vis) | `82.11%` | `70.33%` | `96.5%` / `87.5%` | `97.0%` | `512` (`64K` chunk) | `0.0712` |
| **[SonicDecision-Pro](https://huggingface.co/agentex-ai/SonicDecision-Pro)** ★ | `200.2 MiB` (native MM) | `83.75%` | `74.33%` | `91.0%` / `71.5%` | `91.0%` | **`256K` native** | `0.0616` |
| **[SonicDecision-Ultra](https://huggingface.co/agentex-ai/SonicDecision-Ultra)** 🔥 | `327.3 MiB` (`+23.7` vis) | **`85.95%`** | **`87.67%`** | **`96.6%` / `88.2%`** | **`99.0%`** | **`32K` native** (`256K`) | **`0.0599`** |
"""

_THEME = gr.themes.Soft(primary_hue="indigo", secondary_hue="cyan")
_GRADIO_MAJOR = int(gr.__version__.split(".")[0])
_BLOCKS_KW = {"title": "SonicDecision Demo"} if _GRADIO_MAJOR >= 6 else {"theme": _THEME, "title": "SonicDecision Demo"}

with gr.Blocks(**_BLOCKS_KW) as demo:
    header_md = gr.Markdown(HEADER_ZH)

    with gr.Row():
        lang_sel = gr.Radio(["中文", "English"], value="中文", label="语言 / Language")
        tier_sel = gr.Dropdown(["Nano", "Pro", "Ultra"], value="Nano", label="模型档位（文本与批量推理）")

    with gr.Tabs():
        with gr.Tab("📝 文本决策") as tab_text:
            with gr.Row():
                with gr.Column(scale=3):
                    t_mode = gr.Radio(["Choice", "Noul", "Score"], value="Choice", label="决策原语（Choice 多选 / Noul 布尔 / Score 评分）")
                    t_prompt = gr.Textbox(lines=3, label="输入文本（支持多语言）", value=ZH_TEXT_EXAMPLES[0][3])
                    t_labels = gr.Textbox(lines=5, label="候选标签菜单（每行一个，Choice 模式生效）", value=ZH_TEXT_EXAMPLES[0][4])
                    t_esc = gr.Slider(0.30, 0.95, value=0.60, step=0.05, label="System-2 级联阈值 (p_max)")
                    t_btn = gr.Button("⚡ 运行决策", variant="primary")
                with gr.Column(scale=2):
                    t_label_out = gr.Label(num_top_classes=6, label="校准概率分布")
                    t_md_out = gr.Markdown()

            with gr.Group(visible=True) as zh_ex_group:
                gr.Examples(examples=ZH_TEXT_EXAMPLES, inputs=[tier_sel, lang_sel, t_mode, t_prompt, t_labels, t_esc], outputs=[t_label_out, t_md_out], fn=run_text_demo, cache_examples=False, label="🇨🇳 中文预制案例")
            with gr.Group(visible=False) as en_ex_group:
                gr.Examples(examples=EN_TEXT_EXAMPLES, inputs=[tier_sel, lang_sel, t_mode, t_prompt, t_labels, t_esc], outputs=[t_label_out, t_md_out], fn=run_text_demo, cache_examples=False, label="🌐 English Presets")
            t_btn.click(run_text_demo, [tier_sel, lang_sel, t_mode, t_prompt, t_labels, t_esc], [t_label_out, t_md_out])

        with gr.Tab("🖼️ 图像零样本") as tab_img:
            with gr.Row():
                with gr.Column(scale=3):
                    i_img = gr.Image(type="pil", label="上传图片或点击下方预制案例", height=320)
                    i_labels = gr.Textbox(lines=5, label="零样本候选标签（每行一个）", value=ZH_IMAGE_EXAMPLES[0][2])
                    i_esc = gr.Slider(0.30, 0.95, value=0.60, step=0.05, label="System-2 级联阈值 (p_max)")
                    i_btn = gr.Button("🖼️ 图像分类", variant="primary")
                with gr.Column(scale=2):
                    i_label_out = gr.Label(num_top_classes=6, label="零样本概率分布")
                    i_md_out = gr.Markdown()

            with gr.Group(visible=True) as zh_img_group:
                gr.Examples(examples=[ex for ex in ZH_IMAGE_EXAMPLES if os.path.exists(ex[1])], inputs=[lang_sel, i_img, i_labels, i_esc], outputs=[i_label_out, i_md_out], fn=run_image_demo, cache_examples=False, label="🇨🇳 内置高清图案例（橘猫 · 跑车 · 拉面 · 雪山）")
            with gr.Group(visible=False) as en_img_group:
                gr.Examples(examples=[ex for ex in EN_IMAGE_EXAMPLES if os.path.exists(ex[1])], inputs=[lang_sel, i_img, i_labels, i_esc], outputs=[i_label_out, i_md_out], fn=run_image_demo, cache_examples=False, label="🌐 Image Presets (Cat · Sports Car · Ramen · Mountain)")
            i_btn.click(run_image_demo, [lang_sel, i_img, i_labels, i_esc], [i_label_out, i_md_out])

        with gr.Tab("🎬 视频 4 帧分类") as tab_vid:
            with gr.Row():
                with gr.Column(scale=3):
                    v_vid = gr.Video(label="上传短视频 (.mp4 / .webm) 或点击下方预制案例", height=300)
                    v_labels = gr.Textbox(lines=5, label="视频场景候选标签（每行一个）", value=ZH_VIDEO_EXAMPLES[0][2])
                    v_esc = gr.Slider(0.30, 0.95, value=0.60, step=0.05, label="System-2 级联阈值 (p_max)")
                    v_btn = gr.Button("🎬 4 帧视频分类", variant="primary")
                with gr.Column(scale=2):
                    v_label_out = gr.Label(num_top_classes=6, label="视频零样本概率分布")
                    v_gallery = gr.Gallery(label="抽取的 4 帧关键帧", columns=4, height=140)
                    v_md_out = gr.Markdown()

            with gr.Group(visible=True) as zh_vid_group:
                gr.Examples(examples=[ex for ex in ZH_VIDEO_EXAMPLES if os.path.exists(ex[1])], inputs=[lang_sel, v_vid, v_labels, v_esc], outputs=[v_label_out, v_gallery, v_md_out], fn=run_video_demo, cache_examples=False, label="🇨🇳 内置短视频案例")
            with gr.Group(visible=False) as en_vid_group:
                gr.Examples(examples=[ex for ex in EN_VIDEO_EXAMPLES if os.path.exists(ex[1])], inputs=[lang_sel, v_vid, v_labels, v_esc], outputs=[v_label_out, v_gallery, v_md_out], fn=run_video_demo, cache_examples=False, label="🌐 Video Presets")
            v_btn.click(run_video_demo, [lang_sel, v_vid, v_labels, v_esc], [v_label_out, v_gallery, v_md_out])

        with gr.Tab("⚡ 批量并行 & 三档对比") as tab_batch:
            with gr.Row():
                with gr.Column(scale=2):
                    b_ctx = gr.Textbox(lines=4, label="共享上下文（只编码一次 → 并行评估 3 个独立问题）", value="公司第三季度云服务营收同比增长 34.2%，毛利率创历史新高，但欧洲零售板块保持平稳。")
                    b_esc = gr.Slider(0.30, 0.95, value=0.60, step=0.05, label="System-2 级联阈值 (p_max)")
                    b_btn = gr.Button("⚡ 运行并行批量推理", variant="primary")
                with gr.Column(scale=3):
                    b_out = gr.Markdown()
            b_btn.click(run_batch_demo, [tier_sel, lang_sel, b_ctx, b_esc], [b_out])
            lineup_md = gr.Markdown(LINEUP_ZH)

    def switch_language(lang: str):
        if lang == "English":
            return (
                gr.update(value=HEADER_EN),
                gr.update(label="Model Tier (Text & Batch)"),
                gr.Tab(label="📝 Text Decision"),
                gr.Tab(label="🖼️ Image Zero-Shot"),
                gr.Tab(label="🎬 Video 4-Frame"),
                gr.Tab(label="⚡ Batch & 3-Tier Lineup"),
                gr.update(label="Decision Primitive (Choice / Noul / Score)"),
                gr.update(label="Input Prompt (Multilingual)", value=EN_TEXT_EXAMPLES[0][3]),
                gr.update(label="Candidate Menu (one per line, Choice mode)", value=EN_TEXT_EXAMPLES[0][4]),
                gr.update(label="System-2 Escalation Threshold (p_max)"),
                gr.update(value="⚡ Run Decision"),
                gr.update(label="Calibrated Probabilities"),
                gr.update(visible=False),
                gr.update(visible=True),
                gr.update(label="Upload Image or Click a Preset Below"),
                gr.update(label="Zero-Shot Labels (one per line)", value=EN_IMAGE_EXAMPLES[0][2]),
                gr.update(label="System-2 Escalation Threshold (p_max)"),
                gr.update(value="🖼️ Classify Image"),
                gr.update(label="Zero-Shot Probabilities"),
                gr.update(visible=False),
                gr.update(visible=True),
                gr.update(label="Upload Short Video (.mp4 / .webm) or Click a Preset"),
                gr.update(label="Video Scene Labels (one per line)", value=EN_VIDEO_EXAMPLES[0][2]),
                gr.update(label="System-2 Escalation Threshold (p_max)"),
                gr.update(value="🎬 Classify Video (4-Frame)"),
                gr.update(label="Video Probabilities"),
                gr.update(label="4 Extracted Keyframes"),
                gr.update(visible=False),
                gr.update(visible=True),
                gr.update(label="Shared Context (Encoded Once → 3 Parallel Decisions)", value="Q3 earnings beat Wall Street estimates by 14% after strong AI cloud demand, though European retail revenue remained flat."),
                gr.update(label="System-2 Escalation Threshold (p_max)"),
                gr.update(value="⚡ Run Parallel Batch"),
                gr.update(value=LINEUP_EN),
            )
        return (
            gr.update(value=HEADER_ZH),
            gr.update(label="模型档位（文本与批量推理）"),
            gr.Tab(label="📝 文本决策"),
            gr.Tab(label="🖼️ 图像零样本"),
            gr.Tab(label="🎬 视频 4 帧分类"),
            gr.Tab(label="⚡ 批量并行 & 三档对比"),
            gr.update(label="决策原语（Choice 多选 / Noul 布尔 / Score 评分）"),
            gr.update(label="输入文本（支持多语言）", value=ZH_TEXT_EXAMPLES[0][3]),
            gr.update(label="候选标签菜单（每行一个，Choice 模式生效）", value=ZH_TEXT_EXAMPLES[0][4]),
            gr.update(label="System-2 级联阈值 (p_max)"),
            gr.update(value="⚡ 运行决策"),
            gr.update(label="校准概率分布"),
            gr.update(visible=True),
            gr.update(visible=False),
            gr.update(label="上传图片或点击下方预制案例"),
            gr.update(label="零样本候选标签（每行一个）", value=ZH_IMAGE_EXAMPLES[0][2]),
            gr.update(label="System-2 级联阈值 (p_max)"),
            gr.update(value="🖼️ 图像分类"),
            gr.update(label="零样本概率分布"),
            gr.update(visible=True),
            gr.update(visible=False),
            gr.update(label="上传短视频 (.mp4 / .webm) 或点击下方预制案例"),
            gr.update(label="视频场景候选标签（每行一个）", value=ZH_VIDEO_EXAMPLES[0][2]),
            gr.update(label="System-2 级联阈值 (p_max)"),
            gr.update(value="🎬 4 帧视频分类"),
            gr.update(label="视频零样本概率分布"),
            gr.update(label="抽取的 4 帧关键帧"),
            gr.update(visible=True),
            gr.update(visible=False),
            gr.update(label="共享上下文（只编码一次 → 并行评估 3 个独立问题）", value="公司第三季度云服务营收同比增长 34.2%，毛利率创历史新高，但欧洲零售板块保持平稳。"),
            gr.update(label="System-2 级联阈值 (p_max)"),
            gr.update(value="⚡ 运行并行批量推理"),
            gr.update(value=LINEUP_ZH),
        )

    lang_sel.change(
        fn=switch_language,
        inputs=[lang_sel],
        outputs=[
            header_md, tier_sel, tab_text, tab_img, tab_vid, tab_batch,
            t_mode, t_prompt, t_labels, t_esc, t_btn, t_label_out, zh_ex_group, en_ex_group,
            i_img, i_labels, i_esc, i_btn, i_label_out, zh_img_group, en_img_group,
            v_vid, v_labels, v_esc, v_btn, v_label_out, v_gallery, zh_vid_group, en_vid_group,
            b_ctx, b_esc, b_btn, lineup_md,
        ],
    )

if __name__ == "__main__":
    if _GRADIO_MAJOR >= 6:
        demo.launch(theme=_THEME)
    else:
        demo.launch()
