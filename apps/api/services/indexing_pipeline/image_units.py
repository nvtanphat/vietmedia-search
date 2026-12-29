"""Image region unit builder sharing bounded batched encoding with video indexing."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from apps.api.db import AssetVersion
from apps.api.services.indexing_batch import PreparedSegmentUnit
from apps.api.services.indexing_pipeline.unit_builders import encode_images_batched
from apps.api.storage import QdrantStore
from src.vietmedia.perception import generate_multiscale_regions


def build_region_image_units(runtime: Any, version: AssetVersion, raw_path: Path) -> list[PreparedSegmentUnit]:
    """Batch-encode whole image plus overlapping multi-scale regions."""
    from PIL import Image

    pil_img = Image.open(raw_path).convert("RGB")
    regions = generate_multiscale_regions(pil_img)
    vecs = encode_images_batched(runtime, [pil_img, *[r.image for r in regions]])
    root = PreparedSegmentUnit(
        unit_key="global",
        kind="image",
        thumbnail_key=version.blob_key,
        vectors={QdrantStore.VECTOR_NAME_VISUAL: np.asarray(vecs[0], dtype=np.float32)},
        ocr_source_path=raw_path,
    )
    children = [
        PreparedSegmentUnit(
            unit_key=r.unit_key,
            kind="image_region",
            bbox=list(r.bbox_norm),
            parent_unit_key="global",
            thumbnail_key=version.blob_key,
            metadata={"scale_label": r.scale_label},
            vectors={QdrantStore.VECTOR_NAME_VISUAL: np.asarray(vecs[i], dtype=np.float32)},
        )
        for i, r in enumerate(regions, start=1)
    ]
    return [root, *children]
