"""SonicDecision Python SDK (sonicdecision-pack/v1).

Supports all 4 core decision primitives across pluggable backends
(native safetensors, PyTorch, ONNX Runtime, GGUF / llama.cpp, cybertron HTTP sidecar):
  - noul   : True/False boolean gating with calibrated probability & confidence
  - choice : 2-255 candidates returning full probability distribution & best index
  - score  : 2-10 ordinal levels returning expected score & per-level probabilities
  - batch  : Parallel evaluation of multiple independent questions sharing one context
"""

from __future__ import annotations

import json
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np


def _l2_normalize(x: np.ndarray, axis: int = -1, eps: float = 1e-8) -> np.ndarray:
    norm = np.linalg.norm(x, axis=axis, keepdims=True)
    return x / np.maximum(norm, eps)


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    x_max = np.max(x, axis=axis, keepdims=True)
    e = np.exp(x - x_max)
    return e / np.sum(e, axis=axis, keepdims=True)


def _chunk_text(text: str, chunk_size: int = 1200, stride: int = 800, max_chunks: int = 12) -> List[str]:
    if len(text) <= chunk_size:
        return [text]
    chunks: List[str] = []
    start = 0
    while start < len(text) and len(chunks) < max_chunks:
        chunks.append(text[start : start + chunk_size])
        if start + chunk_size >= len(text):
            break
        start += stride
    return chunks


@dataclass
class ChoiceResult:
    choice: str
    best_index: int
    probs: Dict[str, float]
    probs_list: List[float]
    confidence: float
    margin: float
    route: str  # "expert:<slot>" | "wino_pair" | "symbolic" | "zeroshot"
    gate_sim: float
    needs_escalation: bool
    escalation_reason: Optional[str] = None
    metadata: Dict[str, object] = field(default_factory=dict)


@dataclass
class NoulResult:
    value: bool
    prob_true: float
    prob_false: float
    confidence: float
    margin: float
    route: str
    gate_sim: float
    needs_escalation: bool
    escalation_reason: Optional[str] = None


@dataclass
class ScoreResult:
    expected_score: float
    best_level: Union[int, float]
    best_index: int
    probs: List[float]
    level_probs: Dict[str, float]
    confidence: float
    margin: float
    route: str
    gate_sim: float
    needs_escalation: bool
    escalation_reason: Optional[str] = None


@dataclass
class BatchQuestion:
    kind: str  # "noul" | "choice" | "score"
    id: str
    question: str = ""
    candidates: Optional[Sequence[Tuple[str, str]]] = None
    levels: Optional[Sequence[Tuple[Union[int, float], str]]] = None
    self_center: bool = False


class EmbedderBackend:
    """Abstract embedding backend contract."""

    def encode(self, texts: Sequence[str], max_length: int = 512) -> np.ndarray:
        raise NotImplementedError


class SonicDecisionClient:
    """Universal decision router loading a `sonicdecision-pack/v1` directory."""

    def __init__(
        self,
        pack_dir: str,
        embedder: EmbedderBackend,
        *,
        use_onnx_heads: bool = True,
        escalation_threshold: float = 0.60,
        symbolic_fn: Optional[Callable[[str, List[str], List[str]], Optional[str]]] = None,
    ) -> None:
        self.pack_dir = pack_dir
        self.embedder = embedder
        self.escalation_threshold = escalation_threshold
        self.symbolic_fn = symbolic_fn

        with open(os.path.join(pack_dir, "manifest.json"), "r", encoding="utf-8") as f:
            self.manifest = json.load(f)

        routing = self.manifest["routing"]
        calib = self.manifest["calibration"]
        lc = self.manifest["long_context"]

        self.gate_thr: float = float(routing.get("gate_thr", 0.90))
        self.proto_names: List[str] = list(routing.get("proto_slots") or routing["proto_names"])
        self.effective_tau: float = float(calib.get("effective_tau", 0.06325))
        self.single_pass_max_tokens: int = int(lc.get("single_pass_max_tokens", 512))
        self.single_pass_max_chars: int = int(lc.get("single_pass_max_chars", 2400))
        self.chunk_size_chars: int = int(lc.get("chunk_size_chars", 1600))
        self.chunk_stride_chars: int = int(lc.get("chunk_stride_chars", 1200))
        self.max_chunks: int = int(lc.get("max_chunks", 64))

        self._label_cache: Dict[str, np.ndarray] = {}
        self._load_protos()
        self._onnx_sessions: Dict[str, object] = {}
        if use_onnx_heads:
            self._load_onnx_heads()

    def _load_protos(self) -> None:
        from safetensors.numpy import load_file

        st_path = os.path.join(self.pack_dir, "heads.safetensors")
        tensors = load_file(st_path)
        self.train_protos = tensors["meta.train_protos"].astype(np.float32)
        self.wino_proto = tensors["meta.wino_proto"].astype(np.float32)

    def _load_onnx_heads(self) -> None:
        import onnxruntime as ort

        onnx_info = self.manifest["files"].get("onnx_heads", {})
        for name, info in onnx_info.items():
            full_path = os.path.join(self.pack_dir, info["file"])
            if os.path.exists(full_path):
                self._onnx_sessions[name] = ort.InferenceSession(
                    full_path, providers=["CPUExecutionProvider"]
                )

    def _encode_labels(self, label_texts: Sequence[str]) -> np.ndarray:
        missing = [t for t in label_texts if t not in self._label_cache]
        if missing:
            embs = self.embedder.encode(missing, max_length=128).astype(np.float32)
            embs = _l2_normalize(embs, axis=-1)
            for t, e in zip(missing, embs):
                self._label_cache[t] = e
        return np.stack([self._label_cache[t] for t in label_texts], axis=0)

    def _encode_query(self, prompt: str, ce: Optional[np.ndarray] = None) -> Tuple[np.ndarray, int]:
        """Encode short prompts in one pass (up to native ctx) or long prompts via Menu-Aware Chunk Attention."""
        if len(prompt) <= self.single_pass_max_chars:
            e = _l2_normalize(
                self.embedder.encode([prompt], max_length=self.single_pass_max_tokens).astype(np.float32),
                axis=-1,
            )
            return e, 1
        chunks = _chunk_text(
            prompt,
            chunk_size=self.chunk_size_chars,
            stride=self.chunk_stride_chars,
            max_chunks=self.max_chunks,
        )
        z_ch = _l2_normalize(
            self.embedder.encode(chunks, max_length=self.single_pass_max_tokens).astype(np.float32),
            axis=-1,
        )
        if ce is not None and len(z_ch) > 1:
            # Menu-Aware Attention Pooling: focus weight on chunks most salient to the candidate menu
            salience = np.max(z_ch @ ce.T, axis=-1)  # [M]
            w = _softmax(salience / 0.05)[:, None]
            return _l2_normalize(np.sum(w * z_ch, axis=0, keepdims=True), axis=-1), len(chunks)
        return _l2_normalize(np.mean(z_ch, axis=0, keepdims=True), axis=-1), len(chunks)

    def _route_and_score(
        self,
        sx: np.ndarray,
        ce: np.ndarray,
        *,
        effective_tau: Optional[float] = None,
        self_center: bool = False,
    ) -> Tuple[np.ndarray, str, float]:
        tau = float(self.effective_tau if effective_tau is None else effective_tau)
        mu = _l2_normalize(np.mean(ce, axis=0, keepdims=True), axis=-1)

        heads_key = "heads" if "heads" in self._onnx_sessions else ("pilot_heads" if "pilot_heads" in self._onnx_sessions else None)
        if heads_key is not None:
            sess = self._onnx_sessions[heads_key]
            q, gsim, ridx = sess.run(None, {"sx": sx.astype(np.float32), "mu_c": mu.astype(np.float32)})
            msim = float(gsim[0])
            idx = int(ridx[0])
            route = f"expert:{self.proto_names[idx]}" if msim >= self.gate_thr else "zeroshot"
        else:
            sims = (mu @ self.train_protos.T)[0]
            midx = int(np.argmax(sims))
            msim = float(sims[midx])
            q = sx
            route = "zeroshot"

        logits = (q @ ce.T)[0]
        if self_center:
            logits = logits - float(np.mean(logits))
        probs = _softmax(logits / max(tau, 1e-6))
        return probs, route, msim

    def choice(
        self,
        prompt: str,
        candidates: Sequence[Tuple[str, str]],
        *,
        effective_tau: Optional[float] = None,
        self_center: bool = False,
        escalation: str = "auto",
        _precomputed_sx: Optional[Tuple[np.ndarray, int]] = None,
    ) -> ChoiceResult:
        """Multi-choice routing over 2-255 candidates."""
        if not (2 <= len(candidates) <= 255):
            raise ValueError(f"choice requires 2-255 candidates, got {len(candidates)}")
        keys = [str(k) for k, _ in candidates]
        texts = [str(t) for _, t in candidates]

        if self.symbolic_fn is not None:
            sym_ans = self.symbolic_fn(prompt, keys, texts)
            if sym_ans is not None and sym_ans in keys:
                idx = keys.index(sym_ans)
                pl = [1.0 if i == idx else 0.0 for i in range(len(keys))]
                return ChoiceResult(
                    choice=sym_ans,
                    best_index=idx,
                    probs=dict(zip(keys, pl)),
                    probs_list=pl,
                    confidence=1.0,
                    margin=1.0,
                    route="symbolic",
                    gate_sim=1.0,
                    needs_escalation=False,
                )

        # Pair-scoring fast-path for fill-in-the-blank style 2-choice menus
        if len(keys) == 2 and " | " in prompt and "pair_scorer" in self._onnx_sessions:
            instr, body = prompt.split(" | ", 1)
            ins_emb = _l2_normalize(self.embedder.encode([instr.strip()], max_length=64).astype(np.float32), axis=-1)
            w_sim = float(np.max(ins_emb @ self.wino_proto.T))
            if w_sim >= self.gate_thr:
                pair = _l2_normalize(
                    self.embedder.encode([body.replace("_", texts[0]), body.replace("_", texts[1])], max_length=96).astype(np.float32),
                    axis=-1,
                )
                logits = self._onnx_sessions["pair_scorer"].run(None, {"z1": pair[0:1], "z2": pair[1:2]})[0][0]
                p = _softmax(logits)
                idx = int(np.argmax(p))
                conf = float(p[idx])
                needs_esc = (escalation != "off") and (conf < self.escalation_threshold)
                pl = [float(v) for v in p]
                return ChoiceResult(
                    choice=keys[idx],
                    best_index=idx,
                    probs=dict(zip(keys, pl)),
                    probs_list=pl,
                    confidence=conf,
                    margin=float(abs(pl[0] - pl[1])),
                    route="wino_pair",
                    gate_sim=w_sim,
                    needs_escalation=needs_esc,
                    escalation_reason=("low_confidence" if needs_esc else None),
                )

        ce = self._encode_labels(texts)
        sx, n_chunks = _precomputed_sx if _precomputed_sx is not None else self._encode_query(prompt, ce=ce)
        p, route, msim = self._route_and_score(sx, ce, effective_tau=effective_tau, self_center=self_center)
        idx = int(np.argmax(p))
        conf = float(p[idx])
        sorted_p = np.sort(p)
        margin = float(sorted_p[-1] - sorted_p[-2]) if len(sorted_p) >= 2 else conf
        reason = None
        if escalation != "off":
            if conf < self.escalation_threshold:
                reason = "low_confidence"
            elif margin < 0.08:
                reason = "low_margin"
        pl = [float(v) for v in p]
        return ChoiceResult(
            choice=keys[idx],
            best_index=idx,
            probs=dict(zip(keys, pl)),
            probs_list=pl,
            confidence=conf,
            margin=margin,
            route=route,
            gate_sim=msim,
            needs_escalation=(reason is not None),
            escalation_reason=reason,
            metadata={"n_chunks": n_chunks, "margin": round(margin, 4)},
        )

    def decide(self, prompt: str, candidates: Sequence[Tuple[str, str]], **kwargs) -> ChoiceResult:
        """Alias for `choice`."""
        return self.choice(prompt, candidates, **kwargs)

    def noul(
        self,
        context: str,
        question: str,
        *,
        true_desc: str = "True / Yes / Valid",
        false_desc: str = "False / No / Invalid",
        effective_tau: Optional[float] = None,
        escalation: str = "auto",
        _precomputed_sx: Optional[Tuple[np.ndarray, int]] = None,
    ) -> NoulResult:
        """Boolean gating (True/False) with calibrated probability & confidence."""
        prompt = f"{question} | {context}" if question else context
        res = self.choice(
            prompt,
            [("True", true_desc), ("False", false_desc)],
            effective_tau=effective_tau,
            escalation=escalation,
            _precomputed_sx=_precomputed_sx,
        )
        p_t = res.probs["True"]
        p_f = res.probs["False"]
        return NoulResult(
            value=(p_t >= p_f),
            prob_true=p_t,
            prob_false=p_f,
            confidence=max(p_t, p_f),
            margin=abs(p_t - p_f),
            route=res.route,
            gate_sim=res.gate_sim,
            needs_escalation=res.needs_escalation,
            escalation_reason=res.escalation_reason,
        )

    def score(
        self,
        prompt: str,
        levels: Sequence[Tuple[Union[int, float], str]],
        *,
        effective_tau: Optional[float] = None,
        self_center: bool = False,
        escalation: str = "auto",
        _precomputed_sx: Optional[Tuple[np.ndarray, int]] = None,
    ) -> ScoreResult:
        """Ordinal scoring over 2-10 discrete levels returning expected score & level probs."""
        if not (2 <= len(levels) <= 10):
            raise ValueError(f"score requires 2-10 levels, got {len(levels)}")
        vals = [lvl for lvl, _ in levels]
        cands = [(str(lvl), desc) for lvl, desc in levels]
        res = self.choice(
            prompt,
            cands,
            effective_tau=effective_tau,
            self_center=self_center,
            escalation=escalation,
            _precomputed_sx=_precomputed_sx,
        )
        exp_score = float(sum(float(v) * p for v, p in zip(vals, res.probs_list)))
        return ScoreResult(
            expected_score=exp_score,
            best_level=vals[res.best_index],
            best_index=res.best_index,
            probs=res.probs_list,
            level_probs=res.probs,
            confidence=res.confidence,
            margin=res.margin,
            route=res.route,
            gate_sim=res.gate_sim,
            needs_escalation=res.needs_escalation,
            escalation_reason=res.escalation_reason,
        )

    def batch(
        self,
        context: str,
        questions: Sequence[BatchQuestion],
        *,
        max_workers: int = 4,
        effective_tau: Optional[float] = None,
        escalation: str = "auto",
    ) -> Dict[str, Union[NoulResult, ChoiceResult, ScoreResult]]:
        """Parallel batch evaluation of independent questions over one shared context.

        Encodes `context` ONCE and reuses the embedding across all questions.
        """
        shared_sx = self._encode_query(context)

        def _run_one(q: BatchQuestion):
            if q.kind == "noul":
                return q.id, self.noul(
                    context,
                    q.question,
                    effective_tau=effective_tau,
                    escalation=escalation,
                    _precomputed_sx=shared_sx,
                )
            if q.kind == "choice":
                assert q.candidates is not None
                prompt = f"{q.question} | {context}" if q.question else context
                return q.id, self.choice(
                    prompt,
                    q.candidates,
                    effective_tau=effective_tau,
                    self_center=q.self_center,
                    escalation=escalation,
                    _precomputed_sx=shared_sx,
                )
            if q.kind == "score":
                assert q.levels is not None
                prompt = f"{q.question} | {context}" if q.question else context
                return q.id, self.score(
                    prompt,
                    q.levels,
                    effective_tau=effective_tau,
                    self_center=q.self_center,
                    escalation=escalation,
                    _precomputed_sx=shared_sx,
                )
            raise ValueError(f"Unknown batch question kind: {q.kind}")

        results: Dict[str, Union[NoulResult, ChoiceResult, ScoreResult]] = {}
        with ThreadPoolExecutor(max_workers=max(1, min(max_workers, len(questions)))) as ex:
            for qid, res in ex.map(_run_one, questions):
                results[qid] = res
        return results
