"""Canonical Qwen3-VL-Reranker-2B multimodal cross-encoder (image, video, audio-proxy, text)."""

from __future__ import annotations

import hashlib
import math
import threading
import time
from dataclasses import dataclass
from typing import Any

from .reranker_types import (
    DEFAULT_RERANK_INSTRUCTION,
    DEFAULT_VL_RERANKER_MODEL_ID,
    DEFAULT_VL_RERANKER_REVISION,
    VL_FRAME_MAX_PIXELS,
    VL_IMAGE_FACTOR,
    VL_MAX_PIXELS,
    VL_MIN_PIXELS,
    RerankerCandidate,
    RerankScoreCache,
    format_candidate_document,
)

_VL_SYSTEM_TEXT = (
    "Judge whether the Document meets the requirements based on the Query and the Instruct provided. "
    'Note that the answer can only be "yes" or "no".'
)


@dataclass(frozen=True, slots=True)
class VLRerankerConfig:
    """Validated runtime configuration for Qwen3-VL-Reranker-2B (FP16+SDPA on T4)."""

    model_id: str = DEFAULT_VL_RERANKER_MODEL_ID
    model_revision: str = DEFAULT_VL_RERANKER_REVISION
    device: str = "cuda"
    precision: str = "auto"  # auto -> float16 on T4, bfloat16 on >=SM80
    max_length: int = 4096
    min_pixels: int = VL_MIN_PIXELS
    max_pixels: int = VL_MAX_PIXELS
    frame_max_pixels: int = VL_FRAME_MAX_PIXELS
    max_frames: int = 4
    batch_size: int = 1
    candidate_pool_size: int = 10
    rerank_weight: float = 0.75
    base_weight: float = 0.25
    timeout_s: float = 20.0
    cache_size: int = 1024
    fallback_on_error: bool = False

    def validate(self) -> None:
        if not self.model_id or not self.model_revision:
            raise ValueError("VL reranker model_id and model_revision are required")
        if self.min_pixels <= 0 or self.max_pixels < self.min_pixels:
            raise ValueError("VL reranker pixel bounds are invalid")
        if self.max_frames < 1 or self.batch_size < 1 or self.candidate_pool_size < 1:
            raise ValueError("VL reranker max_frames, batch_size, and candidate_pool_size must be positive")
        if self.precision not in {"auto", "float16", "bfloat16", "float32"}:
            raise ValueError(f"Unsupported VL reranker precision={self.precision!r}")


def _smart_resize_pil(pil_img: Any, *, min_pixels: int, max_pixels: int, factor: int = VL_IMAGE_FACTOR) -> Any:
    """Resize PIL image to 32px grid multiples within [min_pixels, max_pixels] preserving aspect ratio."""
    w, h = pil_img.size
    if w <= 0 or h <= 0:
        return pil_img
    area = w * h
    scale = 1.0
    if area > max_pixels:
        scale = math.sqrt(max_pixels / area)
    elif area < min_pixels:
        scale = math.sqrt(min_pixels / area)
    nw = max(factor, int(round((w * scale) / factor)) * factor)
    nh = max(factor, int(round((h * scale) / factor)) * factor)
    if (nw, nh) == (w, h):
        return pil_img
    return pil_img.resize((nw, nh))


def _sample_ordered_frames(frames: tuple[Any, ...], max_frames: int) -> list[Any]:
    if len(frames) <= max_frames:
        return list(frames)
    step = (len(frames) - 1) / max(1, max_frames - 1)
    return [frames[int(round(i * step))] for i in range(max_frames)]


def build_vl_rerank_messages(
    query: str,
    cand: RerankerCandidate,
    *,
    instruction: str | None = None,
    min_pixels: int = VL_MIN_PIXELS,
    max_pixels: int = VL_MAX_PIXELS,
    frame_max_pixels: int = VL_FRAME_MAX_PIXELS,
    max_frames: int = 4,
) -> tuple[list[dict[str, Any]], list[Any], list[list[Any]]]:
    """Build official Qwen3-VL-Reranker chat messages, resized images, and ordered video frames."""
    inst = (instruction or DEFAULT_RERANK_INSTRUCTION).strip()
    doc_content: list[dict[str, Any]] = [{"type": "text", "text": "\n<Document>:"}]
    images: list[Any] = []
    videos: list[list[Any]] = []
    if cand.video_frames:
        sampled = _sample_ordered_frames(cand.video_frames, max_frames)
        resized = [_smart_resize_pil(f, min_pixels=min_pixels, max_pixels=frame_max_pixels) for f in sampled]
        doc_content.append({"type": "video", "video": resized})
        videos.append(resized)
    elif cand.image is not None:
        resized_img = _smart_resize_pil(cand.image, min_pixels=min_pixels, max_pixels=max_pixels)
        doc_content.append({"type": "image", "image": resized_img})
        images.append(resized_img)
    doc_text = format_candidate_document(cand)
    if cand.frame_timestamps_ms:
        ts_list = ", ".join(f"{int(t)}ms" for t in cand.frame_timestamps_ms[:max_frames])
        doc_text = f"{doc_text}\nFrameTimestamps: {ts_list}"
    doc_content.append({"type": "text", "text": doc_text})
    user_content = [
        {"type": "text", "text": f"<Instruct>: {inst}"},
        {"type": "text", "text": "<Query>:"},
        {"type": "text", "text": query.strip()},
        *doc_content,
    ]
    messages = [
        {"role": "system", "content": [{"type": "text", "text": _VL_SYSTEM_TEXT}]},
        {"role": "user", "content": user_content},
    ]
    return messages, images, videos


def _hash_pil_bytes(img: Any) -> str:
    if img is None:
        return "none"
    if not hasattr(img, "tobytes"):
        return hashlib.sha256(repr(img).encode("utf-8")).hexdigest()[:16]
    rgb = img.convert("RGB") if hasattr(img, "convert") and img.mode != "RGB" else img
    h = hashlib.blake2b(f"{rgb.size[0]}x{rgb.size[1]}:".encode("ascii"), digest_size=16)
    h.update(rgb.tobytes())
    return h.hexdigest()


def _candidate_cache_key(revision: str, inst: str, query: str, cand: RerankerCandidate) -> str:
    doc = format_candidate_document(cand)
    if cand.video_frames:
        frame_sig = ",".join(_hash_pil_bytes(f) for f in cand.video_frames)
        vis_sig = f"vid:{cand.asset_id}:{cand.frame_timestamps_ms}:{frame_sig}"
    elif cand.image is not None:
        vis_sig = f"img:{cand.asset_id}:{cand.bbox}:{_hash_pil_bytes(cand.image)}"
    else:
        vis_sig = f"txt:{cand.asset_id}"
    raw = f"{revision}\x1f{inst}\x1f{query.strip()}\x1f{cand.evidence_id}\x1f{vis_sig}\x1f{doc}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _select_vl_dtype(torch_mod: Any, device: str, precision: str) -> Any:
    if precision == "float16":
        return torch_mod.float16
    if precision == "bfloat16":
        return torch_mod.bfloat16
    if precision == "float32" or not str(device).startswith("cuda") or not torch_mod.cuda.is_available():
        return torch_mod.float32
    major, _minor = torch_mod.cuda.get_device_capability(0)
    return torch_mod.bfloat16 if major >= 8 else torch_mod.float16


def _extract_binary_linear(torch_mod: Any, lm: Any, yes_id: int, no_id: int, dtype: Any) -> Any:
    lm_w = lm.lm_head.weight.data
    diff_w = lm_w[yes_id] - lm_w[no_id]
    linear = torch_mod.nn.Linear(diff_w.shape[0], 1, bias=False)
    with torch_mod.no_grad():
        linear.weight[0] = diff_w
    return linear.to(dtype=dtype).eval()


class Qwen3VLRerankerAdapter:
    """Lazy inference-only Qwen3-VL-Reranker-2B adapter matching official binary-head scoring."""

    def __init__(self, config: VLRerankerConfig | None = None) -> None:
        self.config = config or VLRerankerConfig()
        self.config.validate()
        self._model: Any = None
        self._score_linear: Any = None
        self._processor: Any = None
        self._cache, self._lock = RerankScoreCache(self.config.cache_size), threading.Lock()
        self.loaded_revision: str | None = None
        self.loaded_dtype: str | None = None
        self.yes_id = self.no_id = -1

    @property
    def is_loaded(self) -> bool:
        return self._model is not None and self._score_linear is not None and self._processor is not None

    def load(self) -> None:
        import torch
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

        with self._lock:
            if self.is_loaded:
                return
            dtype = _select_vl_dtype(torch, self.config.device, self.config.precision)
            target_dev = (
                self.config.device
                if str(self.config.device).startswith("cuda") and torch.cuda.is_available()
                else "cpu"
            )
            proc = AutoProcessor.from_pretrained(
                self.config.model_id, revision=self.config.model_revision, padding_side="left"
            )
            lm = Qwen3VLForConditionalGeneration.from_pretrained(
                self.config.model_id,
                revision=self.config.model_revision,
                dtype=dtype,
                attn_implementation="sdpa",
                device_map={"": target_dev} if str(target_dev).startswith("cuda") else None,
            )
            vocab = proc.tokenizer.get_vocab()
            self.yes_id, self.no_id = int(vocab["yes"]), int(vocab["no"])
            self._score_linear = _extract_binary_linear(torch, lm, self.yes_id, self.no_id, dtype).to(target_dev)
            self._model = lm.model.eval() if str(target_dev).startswith("cuda") else lm.model.to(target_dev).eval()
            del lm
            self._processor = proc
            self.loaded_revision = self.config.model_revision
            self.loaded_dtype = str(dtype)

    def unload(self) -> None:
        import gc

        with self._lock:
            self._model = self._score_linear = self._processor = None
            gc.collect()
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass

    def _score_single_candidate(self, query: str, cand: RerankerCandidate, inst: str) -> float:
        import torch

        min_px, max_px = self.config.min_pixels, self.config.max_pixels
        msgs, images, videos = build_vl_rerank_messages(
            query,
            cand,
            instruction=inst,
            min_pixels=min_px,
            max_pixels=max_px,
            frame_max_pixels=self.config.frame_max_pixels,
            max_frames=self.config.max_frames,
        )
        text = self._processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        proc_kw: dict[str, Any] = {"text": [text], "padding": True, "return_tensors": "pt", "do_resize": False}
        if images:
            proc_kw["images"] = images
        if videos:
            proc_kw["videos"] = videos
            proc_kw["do_sample_frames"] = False
            proc_kw["cap_pixels_per_frame"] = True
        inputs = self._processor(**proc_kw)
        dev = next(self._model.parameters()).device
        inputs = {k: v.to(dev) for k, v in inputs.items()}
        with torch.inference_mode():
            hidden = self._model(**inputs).last_hidden_state[:, -1]
            logit = self._score_linear(hidden)
            return round(float(torch.sigmoid(logit).squeeze().item()), 6)

    def score_candidates(
        self,
        query: str,
        candidates: list[RerankerCandidate],
        *,
        instruction: str | None = None,
        timeout_s: float | None = None,
    ) -> tuple[list[float], dict[str, Any]]:
        """Score multimodal candidates (image, video frames, audio-proxy, text) in [0, 1]."""
        if not candidates:
            return [], {"cache_hits": 0, "scored_count": 0, "latency_ms": 0.0}
        if not self.is_loaded:
            self.load()
        t0, inst = time.perf_counter(), (instruction or DEFAULT_RERANK_INSTRUCTION).strip()
        deadline = time.monotonic() + float(timeout_s or self.config.timeout_s)
        scores: list[float] = []
        hits = scored = 0
        for cand in candidates:
            if time.monotonic() > deadline:
                raise TimeoutError("vl_reranker_timeout_exceeded")
            ck = _candidate_cache_key(self.config.model_revision, inst, query, cand)
            cached = self._cache.get(ck)
            if cached is not None:
                scores.append(cached)
                hits += 1
                continue
            sc = self._score_single_candidate(query, cand, inst)
            self._cache.put(ck, sc)
            scores.append(sc)
            scored += 1
        ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return scores, {"cache_hits": hits, "scored_count": scored, "latency_ms": ms}
