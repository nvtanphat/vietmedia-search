"""Canonical SigLIP/SigLIP-2 retrieval encoder consuming RetrievalConfig."""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np

from src.vietmedia.configuration.schemas import RetrievalConfig

from .engine import (
    normalize_query_vi,
    sample_uniform_frames,
    unwrap_feature_tensor,
    validate_and_normalize_embeddings,
)


class SiglipRetrievalEncoder:
    """Single shared dual-encoder runner used by smoke, dev, frozen eval, and future Docker."""

    def __init__(self, config: RetrievalConfig, device: str = "cuda") -> None:
        config.validate()
        self.config = config
        self.device = device
        self.model: Any = None
        self.processor: Any = None
        self.load_time_s: float = 0.0

    def load(self) -> None:
        import torch
        from transformers import AutoModel, AutoProcessor

        dtype = torch.float16 if self.config.precision == "float16" else torch.float32
        t0 = time.perf_counter()
        self.processor = AutoProcessor.from_pretrained(
            self.config.model_id, revision=self.config.processor_revision
        )
        self.model = AutoModel.from_pretrained(
            self.config.model_id, revision=self.config.model_revision, dtype=dtype
        ).to(self.device)
        self.model.eval()
        self.load_time_s = time.perf_counter() - t0

    def encode_images(self, image_paths: list[Path], batch_size: int | None = None) -> np.ndarray:
        if self.model is None or self.processor is None:
            raise RuntimeError("Call load() before encode_images()")
        import torch
        from PIL import Image, ImageFile

        ImageFile.LOAD_TRUNCATED_IMAGES = True
        bs = batch_size or self.config.batch_size
        chunks = []
        for i in range(0, len(image_paths), bs):
            imgs = [Image.open(p).convert("RGB") for p in image_paths[i : i + bs]]
            with torch.inference_mode():
                inp = self.processor(images=imgs, return_tensors="pt").to(self.device)
                feat = unwrap_feature_tensor(self.model.get_image_features(**inp)).float()
                chunks.append(feat.cpu().numpy())
        return validate_and_normalize_embeddings(np.concatenate(chunks, axis=0), expected_dim=self.config.embedding_dim)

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

        pad = self.config.padding if padding is None else padding
        ml = self.config.max_length if max_length is None else max_length
        lc = self.config.lowercase if lowercase is None else lowercase
        bs = (batch_size or self.config.batch_size) * 2
        proc_texts = [normalize_query_vi(t, lowercase=lc) for t in texts]

        kwargs: dict[str, Any] = {"padding": pad, "truncation": True, "return_tensors": "pt"}
        if pad == "max_length":
            kwargs["max_length"] = ml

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
