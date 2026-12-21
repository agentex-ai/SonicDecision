"""SonicDecision-Nano Interactive Gradio Space (Text + Image + Video + Batch).

Runs 100% live on HuggingFace Free CPU Spaces using `agentex-ai/SonicDecision-Nano`
(`sonicdecision-pack/v1`: `onnx/backbone.onnx` + `onnx/heads.onnx` + `vision_bridge.safetensors`).
"""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import time
from typing import Dict, List, Optional, Sequence, Tuple

for _mod, _pkg in [("onnxruntime", "onnxruntime>=1.19.0"), ("safetensors", "safetensors>=0.4.5"), ("imageio", "imageio[ffmpeg]>=2.34.0")]:
    if importlib.util.find_spec(_mod) is None:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", _pkg])

import gradio as gr
import imageio.v3 as iio
import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn
from PIL import Image
from safetensors import safe_open
from safetensors.torch import load_file as load_safetensors_torch
from transformers import AutoTokenizer, Dinov2Config, Dinov2Model

MS_REPO = os.environ.get("SONICDECISION_MS_REPO", "agentex/SonicDecision-Nano")
HF_REPO = os.environ.get("SONICDECISION_HF_REPO", "agentex-ai/SonicDecision-Nano")
MS_TOKEN = os.environ.get("MODELSCOPE_API_TOKEN") or os.environ.get("MS_TOKEN") or None
HF_TOKEN = os.environ.get("HF_TOKEN") or None

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)


def l2_norm(x: np.ndarray, axis: int = -1, eps: float = 1e-8) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=axis, keepdims=True), eps)


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    x_shift = x - np.max(x, axis=axis, keepdims=True)
    e = np.exp(x_shift)
    return e / np.sum(e, axis=axis, keepdims=True)


def dequant_state_dict(raw: Dict[str, torch.Tensor], prefix: str) -> Dict[str, torch.Tensor]:
    """Dequantize Q8_0 (`<k>.weight.q` int8 + `<k>.weight.s` fp16) tensors under `prefix`."""
    out: Dict[str, torch.Tensor] = {}
    q_bases = set()
    for k in raw:
        if not k.startswith(prefix):
            continue
        sub = k[len(prefix) :]
        if sub.endswith(".q"):
            q_bases.add(sub[:-2])

    for base in q_bases:
        q = raw[prefix + base + ".q"].float()
        s = raw[prefix + base + ".s"].float()
        out[base] = q * s

    for k, v in raw.items():
        if not k.startswith(prefix):
            continue
        sub = k[len(prefix) :]
        if sub.endswith(".q") or sub.endswith(".s"):
            continue
        out[sub] = v.float()
    return out


class VisionBridge(nn.Module):
    """Frozen DINOv2-small + 2-layer projection head mapping images into Nano's 384-d space."""

    def __init__(self, vision_st_path: str) -> None:
        super().__init__()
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
            remapped = {}
            for k, v in dino_sd.items():
                nk = (
                    k.replace(".attention.q_proj.", ".attention.attention.query.")
                    .replace(".attention.k_proj.", ".attention.attention.key.")
                    .replace(".attention.v_proj.", ".attention.attention.value.")
                    .replace(".attention.o_proj.", ".attention.output.dense.")
                )
                remapped[nk] = v
            dino_sd = remapped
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
        proj_sd = dequant_state_dict(raw, "proj.")
        self.proj.load_state_dict(proj_sd, strict=True)
        self.eval()

    @torch.inference_mode()
    def encode_images(self, images: Sequence[Image.Image]) -> np.ndarray:
        tensors = []
        for img in images:
            im = img.convert("RGB").resize((224, 224), Image.BICUBIC)
            arr = np.asarray(im, dtype=np.float32) / 255.0
            arr = np.transpose(arr, (2, 0, 1))
            arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
            tensors.append(arr)
        pixel_values = torch.from_numpy(np.stack(tensors, axis=0))
        out = self.dino(pixel_values=pixel_values).last_hidden_state  # [B, 1+P, 384]
        cls_tok = out[:, 0, :]
        patch_mean = out[:, 1:, :].mean(dim=1)
        feat = torch.cat([cls_tok, patch_mean], dim=-1)  # [B, 768]
        emb = self.proj.net(feat).numpy().astype(np.float32)
        return l2_norm(emb, axis=-1)


class SonicDecisionNanoEngine:
    """Self-contained CPU inference engine for `SonicDecision-Nano` (`sonicdecision-pack/v1`)."""

    def __init__(self) -> None:
        allow_files = [
            "manifest.json",
            "config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "backbone.safetensors",
            "heads.safetensors",
            "vision_bridge.safetensors",
            "onnx/backbone.onnx",
            "onnx/heads.onnx",
        ]
        local_override = os.environ.get("SONICDECISION_LOCAL_DIR")
        if local_override and os.path.isdir(local_override):
            self.pack_dir = local_override
        else:
            self.pack_dir = self._download_pack(allow_files)

        with open(os.path.join(self.pack_dir, "manifest.json"), "r", encoding="utf-8") as f:
            self.manifest = json.load(f)

        self.effective_tau = float(self.manifest.get("effective_tau", 0.05465))
        self.gate_thr = float(self.manifest.get("gate_thr", 0.99))
        self.default_esc_thr = float(self.manifest.get("escalation_threshold", 0.60))

        # Load tokenizer + vocab-pruned keep_ids remap table
        self.tokenizer = AutoTokenizer.from_pretrained(self.pack_dir)
        with safe_open(os.path.join(self.pack_dir, "backbone.safetensors"), framework="pt") as sf:
            bb_meta = json.loads((sf.metadata() or {}).get("meta", "{}"))
        keep_ids = bb_meta.get("keep_ids")
        if keep_ids is not None:
            orig_vocab = max(int(max(keep_ids)) + 1, getattr(self.tokenizer, "vocab_size", 250037))
            unk_new = 3 if 3 < len(keep_ids) else 0
            self.id_map = np.full(orig_vocab, unk_new, dtype=np.int64)
            self.id_map[np.asarray(keep_ids, dtype=np.int64)] = np.arange(len(keep_ids), dtype=np.int64)
        else:
            self.id_map = None

        # Load proto metadata for transparent route badges
        self.train_protos: Optional[np.ndarray] = None
        self.proto_names: List[str] = ["ag_news", "banking77", "massive", "dair", "ragtruth", "fin"]
        with safe_open(os.path.join(self.pack_dir, "heads.safetensors"), framework="pt") as sf:
            h_meta = json.loads((sf.metadata() or {}).get("meta", "{}"))
            if "slots" in h_meta and isinstance(h_meta["slots"], list):
                self.proto_names = [str(s) for s in h_meta["slots"]]
            elif "proto_names" in h_meta and isinstance(h_meta["proto_names"], list):
                self.proto_names = [str(s) for s in h_meta["proto_names"]]
            if "meta.train_protos" in sf.keys():
                self.train_protos = l2_norm(sf.get_tensor("meta.train_protos").float().numpy(), axis=-1)

        # ONNX Runtime CPU sessions
        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = min(4, os.cpu_count() or 2)
        self.bb_sess = ort.InferenceSession(
            os.path.join(self.pack_dir, "onnx", "backbone.onnx"),
            sess_options=sess_opts,
            providers=["CPUExecutionProvider"],
        )
        self.heads_sess = ort.InferenceSession(
            os.path.join(self.pack_dir, "onnx", "heads.onnx"),
            sess_options=sess_opts,
            providers=["CPUExecutionProvider"],
        )

        # Optional DINOv2-small vision bridge
        self.vision = VisionBridge(os.path.join(self.pack_dir, "vision_bridge.safetensors"))
        self._label_cache: Dict[str, np.ndarray] = {}

    @staticmethod
    def _download_pack(allow_files: List[str]) -> str:
        # Prefer ModelScope on ModelScope Studio; fallback to HuggingFace Hub
        try:
            from modelscope.hub.api import HubApi
            from modelscope.hub.snapshot_download import snapshot_download as ms_download

            if MS_TOKEN:
                HubApi().login(MS_TOKEN)
            print(f"[SonicDecision] Downloading from ModelScope: {MS_REPO}")
            return ms_download(model_id=MS_REPO, allow_patterns=allow_files)
        except Exception as ms_err:
            print(f"[SonicDecision] ModelScope download skipped ({ms_err}), trying HuggingFace: {HF_REPO}")
            from huggingface_hub import snapshot_download as hf_download

            return hf_download(repo_id=HF_REPO, token=HF_TOKEN, allow_patterns=allow_files)

    def encode_texts(self, texts: Sequence[str], max_length: int = 256, prefix: str = "query: ") -> np.ndarray:
        prefixed = [t if t.startswith(("query:", "passage:")) else f"{prefix}{t}" for t in texts]
        toks = self.tokenizer(
            prefixed,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="np",
        )
        input_ids = toks["input_ids"].astype(np.int64)
        if self.id_map is not None:
            input_ids = np.clip(input_ids, 0, len(self.id_map) - 1)
            input_ids = self.id_map[input_ids]
        attn = toks["attention_mask"].astype(np.int64)
        emb = self.bb_sess.run(None, {"input_ids": input_ids, "attention_mask": attn})[0]
        return l2_norm(emb.astype(np.float32), axis=-1)

    def encode_labels_cached(self, labels: Sequence[str], prefix: str = "passage: ") -> np.ndarray:
        missing = [lb for lb in labels if f"{prefix}{lb}" not in self._label_cache]
        if missing:
            embs = self.encode_texts(missing, max_length=96, prefix=prefix)
            for lb, e in zip(missing, embs):
                self._label_cache[f"{prefix}{lb}"] = e
        return np.stack([self._label_cache[f"{prefix}{lb}"] for lb in labels], axis=0)

    def _score_embeddings(
        self,
        z: np.ndarray,
        labels: Sequence[str],
        *,
        use_heads: bool = True,
        escalation_threshold: float = 0.60,
        tau: Optional[float] = None,
        label_prefix: str = "query: ",
    ) -> Dict[str, object]:
        t_eff = self.effective_tau if tau is None else tau
        ce = self.encode_labels_cached(labels, prefix=label_prefix)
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
            q = self.heads_sess.run(None, {"z": z.astype(np.float32), "menu_proto": mu})[0]
            q = l2_norm(q.astype(np.float32), axis=-1)
        else:
            q = z

        logits = (q @ ce.T)[0] / t_eff
        probs = softmax(logits)
        order = np.argsort(-probs)
        best_idx = int(order[0])
        conf = float(probs[best_idx])
        second = float(probs[order[1]]) if len(order) > 1 else 0.0
        margin = conf - second
        needs_esc = conf < escalation_threshold

        return {
            "choice": labels[best_idx],
            "probs": {labels[i]: float(probs[i]) for i in range(len(labels))},
            "confidence": conf,
            "margin": margin,
            "route": route,
            "gate_sim": gate_sim,
            "needs_escalation": needs_esc,
            "escalation_threshold": escalation_threshold,
        }

    def classify_text(self, prompt: str, labels: Sequence[str], escalation_threshold: float = 0.60) -> Dict[str, object]:
        t0 = time.perf_counter()
        z = self.encode_texts([prompt], max_length=384, prefix="query: ")
        res = self._score_embeddings(z, labels, use_heads=True, escalation_threshold=escalation_threshold)
        res["latency_ms"] = (time.perf_counter() - t0) * 1000.0
        return res

    def classify_image(self, image: Image.Image, labels: Sequence[str], escalation_threshold: float = 0.60) -> Dict[str, object]:
        t0 = time.perf_counter()
        z = self.vision.encode_images([image])
        res = self._score_embeddings(
            z,
            labels,
            use_heads=False,
            escalation_threshold=escalation_threshold,
            tau=0.07,
        )
        res["route"] = "vision:dinov2_bridge"
        res["latency_ms"] = (time.perf_counter() - t0) * 1000.0
        return res

    def classify_video(
        self, video_path: str, labels: Sequence[str], escalation_threshold: float = 0.60, num_frames: int = 4
    ) -> Tuple[Dict[str, object], List[Image.Image]]:
        t0 = time.perf_counter()
        frames_np = iio.imread(video_path)
        if frames_np.ndim == 3:
            frames_np = frames_np[None, ...]
        total = len(frames_np)
        idxs = np.linspace(0, max(total - 1, 0), num=min(num_frames, max(total, 1)), dtype=int)
        pil_frames = [Image.fromarray(frames_np[i]).convert("RGB") for i in idxs]
        z_frames = self.vision.encode_images(pil_frames)
        z_video = l2_norm(np.mean(z_frames, axis=0, keepdims=True), axis=-1)
        res = self._score_embeddings(
            z_video,
            labels,
            use_heads=False,
            escalation_threshold=escalation_threshold,
            tau=0.07,
        )
        res["route"] = f"video:{len(pil_frames)}f_temporal_pool"
        res["latency_ms"] = (time.perf_counter() - t0) * 1000.0
        return res, pil_frames


print(f"[SonicDecision Space] Loading SonicDecision-Nano...")
ENGINE = SonicDecisionNanoEngine()
print("[SonicDecision Space] Engine ready!")


def parse_labels(raw_text: str) -> List[str]:
    return [line.strip() for line in raw_text.splitlines() if line.strip()]


def format_status_md(res: Dict[str, object]) -> str:
    esc = bool(res["needs_escalation"])
    badge = (
        f"### ⚠️ Escalate to System-2 LLM (`p_max = {res['confidence']:.1%} < {res['escalation_threshold']:.0%}`)"
        if esc
        else f"### ✅ System-1 Fast Path (`{res['choice']}`)"
    )
    return (
        f"{badge}\n\n"
        f"| Metric | Value |\n"
        f"| :--- | :--- |\n"
        f"| **Top Decision** | `{res['choice']}` |\n"
        f"| **Calibrated Confidence (`p_max`)** | **{res['confidence']:.2%}** |\n"
        f"| **Top-1 vs Top-2 Margin** | `{res['margin']:.2%}` |\n"
        f"| **Route / Gate Similarity** | `{res['route']}` (`sim={res['gate_sim']:.4f}`) |\n"
        f"| **End-to-End CPU Latency** | **`{res['latency_ms']:.1f} ms`** |\n"
    )


def run_text_demo(mode: str, prompt: str, labels_text: str, esc_thr: float):
    if not prompt or not prompt.strip():
        return {}, "Please enter a prompt."
    if mode == "Noul (True / False)":
        labels = ["True — Yes / Supported / Grounded", "False — No / Contradicted / Hallucinated"]
    elif mode == "Score (1–5 Ordinal)":
        labels = [
            "1 - Very Poor / Strongly Negative",
            "2 - Poor / Somewhat Negative",
            "3 - Neutral / Average",
            "4 - Good / Positive",
            "5 - Excellent / Strongly Positive",
        ]
    else:
        labels = parse_labels(labels_text)
        if len(labels) < 2:
            return {}, "Please provide at least 2 candidate options (one per line)."

    res = ENGINE.classify_text(prompt.strip(), labels, escalation_threshold=float(esc_thr))
    if mode == "Score (1–5 Ordinal)":
        probs_arr = [res["probs"][lb] for lb in labels]
        exp_score = sum((i + 1) * p for i, p in enumerate(probs_arr))
        md = format_status_md(res) + f"\n**Expected Ordinal Score**: **`{exp_score:.2f} / 5.00`**"
    else:
        md = format_status_md(res)
    return res["probs"], md


def run_image_demo(image: Optional[Image.Image], labels_text: str, esc_thr: float):
    if image is None:
        return {}, "Please upload an image or click one of the preset examples below."
    labels = parse_labels(labels_text)
    if len(labels) < 2:
        return {}, "Please provide at least 2 candidate labels (one per line)."
    res = ENGINE.classify_image(image, labels, escalation_threshold=float(esc_thr))
    return res["probs"], format_status_md(res)


def run_video_demo(video_path: Optional[str], labels_text: str, esc_thr: float):
    if not video_path:
        return {}, [], "Please upload a short video (.mp4 / .gif) or click a preset example below."
    labels = parse_labels(labels_text)
    if len(labels) < 2:
        return {}, [], "Please provide at least 2 candidate labels (one per line)."
    res, frames = ENGINE.classify_video(video_path, labels, escalation_threshold=float(esc_thr), num_frames=4)
    return res["probs"], frames, format_status_md(res)


def run_batch_demo(context: str, esc_thr: float):
    if not context or not context.strip():
        return "Please enter a shared context."
    t0 = time.perf_counter()
    z = ENGINE.encode_texts([context.strip()], max_length=384, prefix="query: ")
    questions = [
        ("Topic Routing (Choice)", ["World News", "Sports", "Business & Finance", "Science & Technology"]),
        ("Financial Sentiment (Choice)", ["Positive financial outlook", "Neutral report", "Negative financial risk"]),
        ("Urgent Escalation Needed? (Noul)", ["Yes, urgent incident or outage", "No, routine informational update"]),
    ]
    rows = []
    for title, labels in questions:
        r = ENGINE._score_embeddings(z, labels, use_heads=True, escalation_threshold=float(esc_thr))
        flag = "⚠️ S2" if r["needs_escalation"] else "✅ S1"
        rows.append(f"| **{title}** | `{r['choice']}` | `{r['confidence']:.1%}` | `{r['margin']:.1%}` | {flag} |")
    total_ms = (time.perf_counter() - t0) * 1000.0
    table = (
        f"### ⚡ Single Context Encode → 3 Parallel Decisions in **`{total_ms:.1f} ms`**\n\n"
        f"| Question | Decision | Confidence | Margin | Route |\n"
        f"| :--- | :--- | :---: | :---: | :---: |\n"
        + "\n".join(rows)
    )
    return table


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
IMG_DIR = os.path.join(BASE_DIR, "examples", "images")
VID_DIR = os.path.join(BASE_DIR, "examples", "videos")

TEXT_EXAMPLES = [
    [
        "Choice (Custom Menu)",
        "NVIDIA unveiled its next-generation Blackwell Ultra GPU architecture with 288 GB of HBM3e memory for AI inference clusters.",
        "World\nSports\nBusiness\nSci/Tech",
        0.60,
    ],
    [
        "Choice (Custom Menu)",
        "My contactless debit card was declined twice at the supermarket even though my checking balance is sufficient.",
        "card_payment_not_recognised\ndeclined_card_payment\nlost_or_stolen_card\nexchange_rate\nrequest_refund",
        0.60,
    ],
    [
        "Choice (Custom Menu)",
        "帮我定一个明天早上七点半的闹钟，并提醒我带雨伞。",
        "播放音乐 (play_music)\n查询天气 (weather_query)\n设置闹钟 (alarm_set)\n发送邮件 (email_send)\n日程安排 (calendar_set)",
        0.60,
    ],
    [
        "Choice (Custom Menu)",
        "Operating profit rose 18.4% year-over-year to EUR 42.6 million as cloud subscription margins expanded.",
        "Positive\nNeutral\nNegative",
        0.60,
    ],
    [
        "Noul (True / False)",
        "Context: The Eiffel Tower in Paris was completed in 1889 for the World's Fair.\nClaim: The Eiffel Tower was built in 1925 as a radio station in London.",
        "True\nFalse",
        0.60,
    ],
    [
        "Choice (Custom Menu)",
        "The trophy doesn't fit into the brown suitcase because it is too large. What does 'it' refer to?",
        "The trophy\nThe brown suitcase",
        0.60,
    ],
]

IMAGE_EXAMPLES = [
    [
        os.path.join(IMG_DIR, "cat.jpg"),
        "a photo of a cute orange cat\na photo of a red sports car\na bowl of Japanese ramen noodles\na snow-capped alpine mountain and lake\na photo of a golden retriever dog",
        0.60,
    ],
    [
        os.path.join(IMG_DIR, "sports_car.jpg"),
        "一辆红色跑车 (a red sports car)\n一只橘猫 (an orange cat)\n一碗拉面 (a bowl of ramen)\n雪山与湖泊 (snow mountain and lake)\n一架民航客机 (an airplane)",
        0.60,
    ],
    [
        os.path.join(IMG_DIR, "ramen.jpg"),
        "a bowl of Japanese ramen soup\na pepperoni pizza\na plate of sushi\na cup of iced coffee\na cute orange cat",
        0.60,
    ],
    [
        os.path.join(IMG_DIR, "mountain.jpg"),
        "snow-capped mountain and turquoise glacial lake\nsunny tropical beach with palm trees\nbusy downtown city skyline at night\nred sports car on a highway\na bowl of hot ramen",
        0.60,
    ],
]

VIDEO_EXAMPLES = [
    [
        os.path.join(VID_DIR, "alpine_lake_drone.mp4"),
        "aerial drone view of a snow mountain and glacial lake\nclose-up of cooking hot ramen noodles\na cute cat sitting near a sunlit window\na red sports car driving on a coastal road",
        0.60,
    ],
    [
        os.path.join(VID_DIR, "orange_cat_window.mp4"),
        "一只坐在窗边的橘猫 (an orange cat sitting by a window)\n雪山冰川湖航拍 (alpine mountain lake drone shot)\n热气腾腾的日式拉面 (steaming Japanese ramen bowl)\n城市街道交通 (city street traffic)",
        0.60,
    ],
    [
        os.path.join(VID_DIR, "ramen_closeup.mp4"),
        "steaming bowl of Japanese tonkotsu ramen food closeup\na cute orange tabby cat portrait\nsnow-capped mountain reflection in lake\na sleek red sports car at sunset",
        0.60,
    ],
]

_THEME = gr.themes.Soft(primary_hue="indigo", secondary_hue="cyan")
_GRADIO_MAJOR = int(gr.__version__.split(".")[0])
_BLOCKS_KW = {"title": "SonicDecision Demo"} if _GRADIO_MAJOR >= 6 else {"theme": _THEME, "title": "SonicDecision Demo"}

with gr.Blocks(**_BLOCKS_KW) as demo:
    gr.Markdown(
        """
# ⚡ SonicDecision — Ultra-Compact Bilingual System-1 Decision Router
**Live CPU Demo (`agentex-ai/SonicDecision-Nano`)** · `63.5 MiB` Text + `23.1 MiB` `DINOv2-small` Vision Bridge · **Calibrated Confidence & System-2 Escalation**

[![Nano](https://img.shields.io/badge/🤗_Nano-63.5_MiB-blue)](https://huggingface.co/agentex-ai/SonicDecision-Nano)
[![Pro](https://img.shields.io/badge/🤗_Pro-200.2_MiB_·_256K-indigo)](https://huggingface.co/agentex-ai/SonicDecision-Pro)
[![Ultra](https://img.shields.io/badge/🤗_Ultra-327.3_MiB_·_85.95%25-purple)](https://huggingface.co/agentex-ai/SonicDecision-Ultra)
[![GitHub SDK](https://img.shields.io/badge/GitHub-5--Language_SDKs-black)](https://github.com/agentex-ai/SonicDecision)
        """
    )

    with gr.Tabs():
        with gr.Tab("📝 Text Decision (EN + ZH)"):
            with gr.Row():
                with gr.Column(scale=3):
                    t_mode = gr.Radio(
                        ["Choice (Custom Menu)", "Noul (True / False)", "Score (1–5 Ordinal)"],
                        value="Choice (Custom Menu)",
                        label="Decision Primitive",
                    )
                    t_prompt = gr.Textbox(
                        lines=3,
                        label="Input Text / Context (EN or 中文)",
                        value=TEXT_EXAMPLES[0][1],
                    )
                    t_labels = gr.Textbox(
                        lines=5,
                        label="Candidate Menu (one option per line, used in Choice mode)",
                        value=TEXT_EXAMPLES[0][2],
                    )
                    t_esc = gr.Slider(0.30, 0.95, value=0.60, step=0.05, label="System-2 Escalation Threshold (p_max)")
                    t_btn = gr.Button("⚡ Run System-1 Decision", variant="primary")
                with gr.Column(scale=2):
                    t_label_out = gr.Label(num_top_classes=6, label="Calibrated Probabilities")
                    t_md_out = gr.Markdown()

            gr.Examples(
                examples=TEXT_EXAMPLES,
                inputs=[t_mode, t_prompt, t_labels, t_esc],
                outputs=[t_label_out, t_md_out],
                fn=run_text_demo,
                cache_examples=False,
                label="Built-in Text Presets (News · Banking · 中文助手 · Finance · RAG Guard · System-2 Escalation)",
            )
            t_btn.click(run_text_demo, [t_mode, t_prompt, t_labels, t_esc], [t_label_out, t_md_out])

        with gr.Tab("🖼️ Image Zero-Shot (DINOv2 Bridge)"):
            with gr.Row():
                with gr.Column(scale=3):
                    i_img = gr.Image(type="pil", label="Upload Image or Click a Preset Below", height=320)
                    i_labels = gr.Textbox(
                        lines=5,
                        label="Zero-Shot Text Labels (EN or 中文, one per line)",
                        value=IMAGE_EXAMPLES[0][1],
                    )
                    i_esc = gr.Slider(0.30, 0.95, value=0.60, step=0.05, label="System-2 Escalation Threshold")
                    i_btn = gr.Button("🖼️ Classify Image", variant="primary")
                with gr.Column(scale=2):
                    i_label_out = gr.Label(num_top_classes=6, label="Zero-Shot Probabilities")
                    i_md_out = gr.Markdown()

            gr.Examples(
                examples=[ex for ex in IMAGE_EXAMPLES if os.path.exists(ex[0])],
                inputs=[i_img, i_labels, i_esc],
                outputs=[i_label_out, i_md_out],
                fn=run_image_demo,
                cache_examples=False,
                label="Built-in Image Presets (Cat · Sports Car · Ramen · Alpine Mountain)",
            )
            i_btn.click(run_image_demo, [i_img, i_labels, i_esc], [i_label_out, i_md_out])

        with gr.Tab("🎬 Video 4-Frame Classification"):
            with gr.Row():
                with gr.Column(scale=3):
                    v_vid = gr.Video(label="Upload Short Video (.mp4 / .webm) or Click a Preset Below", height=300)
                    v_labels = gr.Textbox(
                        lines=5,
                        label="Zero-Shot Video Scene / Action Labels (EN or 中文, one per line)",
                        value=VIDEO_EXAMPLES[0][1],
                    )
                    v_esc = gr.Slider(0.30, 0.95, value=0.60, step=0.05, label="System-2 Escalation Threshold")
                    v_btn = gr.Button("🎬 Classify Video (4-Frame Pooling)", variant="primary")
                with gr.Column(scale=2):
                    v_label_out = gr.Label(num_top_classes=6, label="Video Zero-Shot Probabilities")
                    v_gallery = gr.Gallery(label="4 Extracted Keyframes", columns=4, height=140)
                    v_md_out = gr.Markdown()

            gr.Examples(
                examples=[ex for ex in VIDEO_EXAMPLES if os.path.exists(ex[0])],
                inputs=[v_vid, v_labels, v_esc],
                outputs=[v_label_out, v_gallery, v_md_out],
                fn=run_video_demo,
                cache_examples=False,
                label="Built-in Video Presets (Alpine Drone · Cat by Window · Ramen Close-up)",
            )
            v_btn.click(run_video_demo, [v_vid, v_labels, v_esc], [v_label_out, v_gallery, v_md_out])

        with gr.Tab("⚡ Batch & 3-Tier Lineup"):
            with gr.Row():
                with gr.Column(scale=2):
                    b_ctx = gr.Textbox(
                        lines=4,
                        label="Shared Context (Encoded Once → Evaluated Against 3 Independent Questions)",
                        value="Q3 earnings beat Wall Street estimates by 14% after strong AI cloud demand, though European retail revenue remained flat.",
                    )
                    b_esc = gr.Slider(0.30, 0.95, value=0.60, step=0.05, label="System-2 Escalation Threshold")
                    b_btn = gr.Button("⚡ Run Parallel Batch", variant="primary")
                with gr.Column(scale=3):
                    b_out = gr.Markdown()
            b_btn.click(run_batch_demo, [b_ctx, b_esc], [b_out])

            gr.Markdown(
                """
---
### SonicDecision 3-Tier Production Lineup (24,245-item Full Jev Suite + 600 Strictly-Unseen OOD)

| Tier | Footprint | Full Jev Acc | Strictly-Unseen OOD | Image (CIFAR-100) | Video (4-Frame) | Context | Calibration (`ECE-15`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **[SonicDecision-Nano](https://huggingface.co/agentex-ai/SonicDecision-Nano)** *(live in this Space)* | `63.5 MiB` (`+23.1` vis) | `82.11%` | `70.33%` | `86.70%` | `97.0%` | `512` (`64K` chunk) | `0.0712` (`T=1.093`) |
| **[SonicDecision-Pro](https://huggingface.co/agentex-ai/SonicDecision-Pro)** ★ | `200.2 MiB` (native MM) | `83.75%` | `74.33%` | `71.5%` | `91.0%` | **`256K` native** | `0.0616` (`T=1.265`) |
| **[SonicDecision-Ultra](https://huggingface.co/agentex-ai/SonicDecision-Ultra)** 🔥 | `327.3 MiB` (`+23.8` vis) | **`85.95%`** | **`87.67%`** | **`86.71%`** | **`99.0%`** | **`32K` native** (`256K` chunk) | **`0.0599`** (`T=1.171`) |
                """
            )

if __name__ == "__main__":
    if _GRADIO_MAJOR >= 6:
        demo.launch(theme=_THEME)
    else:
        demo.launch()
