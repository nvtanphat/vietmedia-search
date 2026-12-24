"""Canonical SigLIP/SigLIP-2 retrieval encoder consuming RetrievalConfig."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np

from src.vietmedia.config import RetrievalConfig

from .engine import (
    normalize_query_vi,
    sample_uniform_frames,
    unwrap_feature_tensor,
    validate_and_normalize_embeddings,
)


class RetrievalAdapterError(RuntimeError):
    """Raised when a locked retrieval LoRA adapter is missing, incompatible, or fails checksum."""


class SiglipRetrievalEncoder:
    """Single shared dual-encoder runner used by smoke, dev, frozen eval, and production."""

    def __init__(self, config: RetrievalConfig, device: str = "cuda") -> None:
        config.validate(verify_adapter_files=False)
        self.config = config
        self.device = device
        self.model: Any = None
        self.processor: Any = None
        self.load_time_s: float = 0.0
        self.loaded_adapter_sha256: str | None = None
        self.adapter_active: bool = False

    def _validate_adapter_if_configured(self, base_dir: Path | None = None) -> Path | None:
        if self.config.adapter is None:
            return None
        if self.config.adapter.base_model_id != self.config.model_id:
            raise RetrievalAdapterError(
                f"Adapter base_model_id={self.config.adapter.base_model_id!r} != {self.config.model_id!r}"
            )
        try:
            return self.config.adapter.verify_on_disk(base_dir)
        except (FileNotFoundError, ValueError) as exc:
            raise RetrievalAdapterError(str(exc)) from exc

    def load(self, base_dir: Path | None = None) -> None:
        self.config.validate(verify_adapter_files=False)
        adapter_path = self._validate_adapter_if_configured(base_dir)
        import torch
        from transformers import AutoModel, AutoProcessor

        dtype = torch.float16 if self.config.precision == "float16" else torch.float32
        t0 = time.perf_counter()
        self.processor = AutoProcessor.from_pretrained(self.config.model_id, revision=self.config.processor_revision)
        base_model = AutoModel.from_pretrained(
            self.config.model_id, revision=self.config.model_revision, dtype=dtype
        ).to(self.device)
        if adapter_path is not None:
            from peft import PeftModel

            self.model = PeftModel.from_pretrained(base_model, str(adapter_path.parent))
            if not getattr(self.model, "peft_config", None):
                raise RetrievalAdapterError(f"PEFT adapter failed to attach from {adapter_path.parent}")
            self.loaded_adapter_sha256 = self.config.adapter.sha256 if self.config.adapter else None
            self.adapter_active = True
        else:
            self.model = base_model
            self.loaded_adapter_sha256 = None
            self.adapter_active = False
        self.model.eval()
        self.load_time_s = time.perf_counter() - t0

    def unload(self) -> None:
        """Explicitly release model references to free GPU memory."""
        self.model = None
        self.processor = None
        self.loaded_adapter_sha256 = None
        self.adapter_active = False

    def encode_pil_images(self, images: list[Any], batch_size: int | None = None) -> np.ndarray:
        """Encode in-memory PIL images using the locked processor and normalization contract."""
        if self.model is None or self.processor is None:
            raise RuntimeError("Call load() before encode_pil_images()")
        if not images:
            out: np.ndarray = np.zeros((0, self.config.embedding_dim), dtype=np.float32)
            return out
        import torch

        bs = batch_size or self.config.batch_size
        chunks = []
        for i in range(0, len(images), bs):
            batch = [im.convert("RGB") for im in images[i : i + bs]]
            with torch.inference_mode():
                inp = self.processor(images=batch, return_tensors="pt").to(self.device)
                feat = unwrap_feature_tensor(self.model.get_image_features(**inp)).float()
                chunks.append(feat.cpu().numpy())
        return validate_and_normalize_embeddings(np.concatenate(chunks, axis=0), expected_dim=self.config.embedding_dim)

    def encode_images(self, image_paths: list[Path], batch_size: int | None = None) -> np.ndarray:
        if self.model is None or self.processor is None:
            raise RuntimeError("Call load() before encode_images()")
        from PIL import Image, ImageFile

        ImageFile.LOAD_TRUNCATED_IMAGES = True
        imgs = [Image.open(p).convert("RGB") for p in image_paths]
        return self.encode_pil_images(imgs, batch_size=batch_size)

    def _build_text_kwargs(self, padding: str | bool | None, max_length: int | None) -> dict[str, Any]:
        pad = self.config.padding if padding is None else padding
        ml = self.config.max_length if max_length is None else max_length
        kwargs: dict[str, Any] = {"padding": pad, "truncation": True, "return_tensors": "pt"}
        if pad == "max_length":
            kwargs["max_length"] = ml
        return kwargs

    def encode_texts(
        self,
        texts: list[str],
        padding: str | bool | None = None,
        max_length: int | None = None,
        lowercase: bool | None = None,
        batch_size: int | None = None,
    ) -> np.ndarray:
        if self.model is None or self.processor is None:
            raise RuntimeError("Call load() before encode_texts()")
        import torch

        lc = self.config.lowercase if lowercase is None else lowercase
        bs = (batch_size or self.config.batch_size) * 2
        proc_texts = [normalize_query_vi(t, lowercase=lc) for t in texts]
        kwargs = self._build_text_kwargs(padding, max_length)
        chunks = []
        for i in range(0, len(proc_texts), bs):
            with torch.inference_mode():
                inp = self.processor(text=proc_texts[i : i + bs], **kwargs).to(self.device)
                feat = unwrap_feature_tensor(self.model.get_text_features(**inp)).float()
                chunks.append(feat.cpu().numpy())
        return validate_and_normalize_embeddings(np.concatenate(chunks, axis=0), expected_dim=self.config.embedding_dim)

    def encode_videos(self, video_paths: list[Path], num_frames: int | None = None) -> np.ndarray:
        """Return frame-level normalized embeddings (N, F, D)."""
        if self.model is None or self.processor is None:
            raise RuntimeError("Call load() before encode_videos()")
        import torch

        nf = num_frames or self.config.num_video_frames
        flat_frames = [im for vp in video_paths for im in sample_uniform_frames(vp, nf)]
        bs = self.config.batch_size
        chunks = []
        for i in range(0, len(flat_frames), bs):
            with torch.inference_mode():
                inp = self.processor(images=flat_frames[i : i + bs], return_tensors="pt").to(self.device)
                feat = unwrap_feature_tensor(self.model.get_image_features(**inp)).float()
                chunks.append(feat.cpu().numpy())
        normed = validate_and_normalize_embeddings(
            np.concatenate(chunks, axis=0), expected_dim=self.config.embedding_dim
        )
        return normed.reshape(len(video_paths), nf, -1)
