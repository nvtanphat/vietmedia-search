"""Shared retrieval engine: normalization, embedding validation, frame sampling, exact search."""
from __future__ import annotations

import random
import re
import unicodedata
from pathlib import Path
from typing import Any

import numpy as np

_WS_RE = re.compile(r"\s+")


def normalize_query_vi(text: str, lowercase: bool = True) -> str:
    """Canonical Vietnamese query normalization (NFC, whitespace collapse, optional lowercase)."""
    out = _WS_RE.sub(" ", unicodedata.normalize("NFC", text)).strip()
    return out.lower() if lowercase else out


def extract_unique_captions(captions: list[str], limit: int = 5) -> list[str]:
    """Split multiline captions, collapse whitespace, and deduplicate case-insensitively."""
    seen: set[str] = set()
    out: list[str] = []
    for raw in captions:
        for line in str(raw).splitlines():
            txt = " ".join(line.strip().split())
            if txt and txt.lower() not in seen:
                seen.add(txt.lower())
                out.append(txt)
                if len(out) >= limit:
                    return out
    return out


def split_msvd_by_url_group(
    rows: list[dict[str, Any]],
    *,
    seed: int = 42,
    dev_ratio: float = 0.15,
    test_ratio: float = 0.15,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Canonical source-URL-grouped deterministic split matching G2/G3/G4 locked MSVD-Vi protocol."""
    urls = sorted({str(r.get("url") or r["video"]) for r in rows})
    rng = random.Random(seed)
    rng.shuffle(urls)
    n_dev = int(dev_ratio * len(urls))
    n_test = int(test_ratio * len(urls))
    dev_urls = set(urls[:n_dev])
    test_urls = set(urls[n_dev : n_dev + n_test])
    dev_rows = [r for r in rows if str(r.get("url") or r["video"]) in dev_urls]
    test_rows = [r for r in rows if str(r.get("url") or r["video"]) in test_urls]
    train_rows = [r for r in rows if str(r.get("url") or r["video"]) not in dev_urls and str(r.get("url") or r["video"]) not in test_urls]
    return train_rows, dev_rows, test_rows


def l2_normalize(vectors: np.ndarray) -> np.ndarray:
    """L2-normalize rows of a float array safely without dividing by zero."""
    arr = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    norms = np.where(norms == 0.0, 1.0, norms)
    return arr / norms


def aggregate_frame_embeddings(
    frame_embeddings: np.ndarray,
    method: str = "mean",
    top_m: int = 2,
    query_embedding: np.ndarray | None = None,
) -> np.ndarray:
    """Aggregate frame-level L2-normalized embeddings (F x D) into a single clip vector (D,)."""
    frames = l2_normalize(frame_embeddings)
    if frames.ndim != 2 or frames.shape[0] == 0:
        raise ValueError("frame_embeddings must be a non-empty 2D array")
    if method == "mean":
        return l2_normalize(frames.mean(axis=0, keepdims=True))[0]
    if method == "max":
        return l2_normalize(frames.max(axis=0, keepdims=True))[0]
    if method == "top_m":
        if query_embedding is None:
            centroid = l2_normalize(frames.mean(axis=0, keepdims=True))[0]
            scores = frames @ centroid
        else:
            q = l2_normalize(query_embedding.reshape(1, -1))[0]
            scores = frames @ q
        m = max(1, min(top_m, frames.shape[0]))
        idx = np.argsort(-scores)[:m]
        return l2_normalize(frames[idx].mean(axis=0, keepdims=True))[0]
    raise ValueError(f"Unsupported aggregation method: {method!r}")


def validate_and_normalize_embeddings(vectors: np.ndarray, expected_dim: int | None = None) -> np.ndarray:
    """Validate finiteness, shape, and non-zero norms, then L2-normalize to float32."""
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] == 0:
        raise ValueError(f"Expected non-empty 2D embedding array, got shape={arr.shape}")
    if expected_dim is not None and arr.shape[1] != expected_dim:
        raise ValueError(f"Embedding dim mismatch: expected {expected_dim}, got {arr.shape[1]}")
    if not np.isfinite(arr).all():
        raise ValueError("Embeddings contain NaN or Inf values")
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    if (norms == 0.0).any():
        bad = int((norms == 0.0).sum())
        raise ValueError(f"Found {bad} zero-norm embedding vector(s); cannot safely normalize")
    return arr / norms


def validate_unique_ids(ids: list[str], label: str = "ids") -> None:
    """Reject empty or duplicate media/query identifiers."""
    seen: set[str] = set()
    dups: list[str] = []
    for item in ids:
        if not item:
            raise ValueError(f"Empty identifier in {label}")
        if item in seen:
            dups.append(item)
        seen.add(item)
    if dups:
        raise ValueError(f"Duplicate {label} detected ({len(dups)}): {dups[:5]}")


def chunked_exact_topk(
    queries: np.ndarray,
    docs: np.ndarray,
    doc_ids: list[str],
    top_k: int = 10,
    query_chunk_size: int = 256,
) -> tuple[list[list[str]], list[list[float]]]:
    """Memory-bounded exact cosine top-K search with deterministic tie-breaking."""
    validate_unique_ids(doc_ids, label="doc_ids")
    q = validate_and_normalize_embeddings(queries)
    d = validate_and_normalize_embeddings(docs, expected_dim=q.shape[1])
    if d.shape[0] != len(doc_ids):
        raise ValueError("docs row count does not match doc_ids length")
    k = max(1, min(top_k, len(doc_ids)))
    all_ids: list[list[str]] = []
    all_scores: list[list[float]] = []

    for start in range(0, q.shape[0], query_chunk_size):
        sim_chunk = q[start : start + query_chunk_size] @ d.T
        for row in sim_chunk:
            order = np.argsort(-row, kind="mergesort")[:k]
            all_ids.append([doc_ids[i] for i in order])
            all_scores.append([round(float(row[i]), 6) for i in order])
    return all_ids, all_scores


def sample_uniform_frames_with_timestamps(
    video_path: Path, num_frames: int = 4
) -> tuple[list[Any], list[int]]:
    """Deterministic uniform frame sampler returning (PIL frames, decoded PTS timestamps in ms)."""
    import cv2
    from PIL import Image

    if not video_path.is_file():
        raise FileNotFoundError(f"Video file not found: {video_path}")
    cap = cv2.VideoCapture(str(video_path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    idxs = [min(max(total - 1, 0), int((i + 0.5) * max(total, 1) / num_frames)) for i in range(num_frames)]
    out: list[Any] = []
    timestamps_ms: list[int] = []
    for idx in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, bgr = cap.read()
        if ok:
            pos_ms = float(cap.get(cv2.CAP_PROP_POS_MSEC) or 0.0)
            if pos_ms <= 0.0 and idx > 0 and fps > 0.0:
                pos_ms = (idx / fps) * 1000.0
            out.append(Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
            timestamps_ms.append(int(round(pos_ms)))
    cap.release()
    if not out:
        raise RuntimeError(f"No readable frames decoded from {video_path}")
    while len(out) < num_frames:
        out.append(out[-1])
        timestamps_ms.append(timestamps_ms[-1])
    return out[:num_frames], timestamps_ms[:num_frames]


def sample_uniform_frames(video_path: Path, num_frames: int = 4) -> list[Any]:
    """Deterministic uniform frame sampler using OpenCV (shared across NB03/NB05/NB06/prod)."""
    frames, _ = sample_uniform_frames_with_timestamps(video_path, num_frames=num_frames)
    return frames


def unwrap_feature_tensor(model_output: Any) -> Any:
    """Unwrap Transformers v5 BaseModelOutputWithPooling into a raw feature Tensor."""
    if hasattr(model_output, "pooler_output") and model_output.pooler_output is not None:
        return model_output.pooler_output
    if hasattr(model_output, "last_hidden_state") and model_output.last_hidden_state is not None:
        return model_output.last_hidden_state[:, 0]
    return model_output
