"""Dataset loading, SHA-256 image deduplication, and multi-positive anchor grouping for infographic retrieval."""
from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from offline.evaluation import extract_unique_captions, split_msvd_by_url_group
from src.vietmedia.retrieval.engine import normalize_query_vi

MSVD_REPO = "NTQAI/MSVD-Video-Captioning-Vi"
MSVD_REV = "aebe0f58168ce426ead23bb41c87dee3e6e1dd37"
VIINFO_REPO = "duytranus/ViInfographicVQA"
VIINFO_REV = "db06072eb8a65c0fd1ab37e8f1c7a30307baa9c2"
DEFAULT_SEED = 42


@dataclass(frozen=True)
class InfographicAnchor:
    """Unique normalized training question mapped to its union of canonical positive image IDs."""

    anchor_id: str
    question: str
    normalized_question: str
    positive_image_ids: tuple[str, ...]
    kind: str  # "single" | "multi"


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def build_image_sha_canonical_map(
    image_rels: list[str],
    image_root: Path,
) -> tuple[dict[str, str], dict[str, str], list[list[str]]]:
    """Hash images and map every path to a canonical representative (handles exact duplicates).

    Returns (rel_to_canonical, rel_to_sha256, duplicate_groups).
    """
    by_sha: dict[str, list[str]] = defaultdict(list)
    rel_to_sha: dict[str, str] = {}
    for rel in sorted(set(image_rels)):
        p = image_root / rel
        if not p.is_file():
            raise FileNotFoundError(f"Missing image for SHA-256 audit: {p}")
        with p.open("rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
        rel_to_sha[rel] = digest
        by_sha[digest].append(rel)

    rel_to_canonical: dict[str, str] = {}
    dup_groups: list[list[str]] = []
    for _digest, group in sorted(by_sha.items()):
        ordered = sorted(group)
        canon = ordered[0]
        for rel in ordered:
            rel_to_canonical[rel] = canon
        if len(ordered) > 1:
            dup_groups.append(ordered)
    return rel_to_canonical, rel_to_sha, dup_groups


def build_infographic_anchors(
    records: list[dict[str, Any]],
    *,
    rel_to_canonical: dict[str, str] | None = None,
    max_positives_per_anchor: int = 4,
    excluded_image_ids: set[str] | None = None,
) -> tuple[list[InfographicAnchor], dict[str, Any]]:
    """Group QA rows by normalized question into unique multi-positive retrieval anchors.

    Excludes:
    - Any record touching `excluded_image_ids` (fails closed on split leakage!).
    - Underspecified generic questions mapping to > `max_positives_per_anchor` distinct
      canonical images.
    """
    excl = excluded_image_ids or set()
    q_to_raw: dict[str, str] = {}
    q_to_pos: dict[str, set[str]] = defaultdict(set)
    q_to_kinds: dict[str, set[str]] = defaultdict(set)
    leaked = 0

    for rec in records:
        q_raw = str(rec.get("question", "")).strip()
        imgs = list(rec.get("image_paths") or [])
        if not q_raw or not imgs:
            continue
        if any(im in excl for im in imgs):
            leaked += 1
            continue
        q_norm = normalize_query_vi(q_raw, lowercase=True)
        q_to_raw.setdefault(q_norm, q_raw)
        q_to_kinds[q_norm].add(str(rec.get("kind", "single")))
        for im in imgs:
            canon = rel_to_canonical.get(im, im) if rel_to_canonical else im
            q_to_pos[q_norm].add(canon)

    if leaked > 0:
        raise ValueError(f"Split leakage detected: {leaked} training records touch excluded val/dev/test images")

    anchors: list[InfographicAnchor] = []
    skipped_generic: list[dict[str, Any]] = []
    for q_norm in sorted(q_to_pos.keys()):
        pos = tuple(sorted(q_to_pos[q_norm]))
        if len(pos) > max_positives_per_anchor:
            skipped_generic.append({"normalized_question": q_norm, "num_positives": len(pos)})
            continue
        aid = hashlib.sha256(q_norm.encode("utf-8")).hexdigest()[:16]
        kind = "multi" if len(pos) > 1 or "multi" in q_to_kinds[q_norm] else "single"
        anchors.append(
            InfographicAnchor(
                anchor_id=aid,
                question=q_to_raw[q_norm],
                normalized_question=q_norm,
                positive_image_ids=pos,
                kind=kind,
            )
        )

    audit = {
        "input_records": len(records),
        "unique_questions": len(q_to_pos),
        "kept_anchors": len(anchors),
        "kept_single": sum(1 for a in anchors if a.kind == "single"),
        "kept_multi": sum(1 for a in anchors if a.kind == "multi"),
        "skipped_generic_count": len(skipped_generic),
        "skipped_generic_samples": skipped_generic[:15],
        "max_positives_per_anchor": max_positives_per_anchor,
    }
    return anchors, audit


def build_msvd_replay_pairs(ms_train_rows: list[dict[str, Any]], allowed_video_ids: set[str], limit: int = 4) -> list[tuple[str, str]]:
    """Build normalized (video_id, caption) replay pairs restricted to embedded MSVD train clips."""
    return [
        (str(r["video"]), normalize_query_vi(txt, lowercase=True))
        for r in ms_train_rows
        if str(r["video"]) in allowed_video_ids
        for txt in extract_unique_captions(r.get("captions", []), limit=limit)
    ]


def load_ocr_cache_map(input_root: Path = Path("/kaggle/input")) -> dict[str, str]:
    """Load merged EasyOCR cache JSON(s) mounted via Kaggle dataset inputs."""
    merged: dict[str, str] = {}
    for p in sorted(input_root.rglob("ocr_cache*.json")):
        try:
            payload = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(payload.get("texts"), dict):
                merged.update({str(k): str(v) for k, v in payload["texts"].items()})
        except Exception:
            continue
    return merged


def load_infographic_splits_and_roots(splits_dir: Path, *, seed: int = DEFAULT_SEED) -> dict[str, Any]:
    """Download pinned ViInfographicVQA + MSVD-Vi datasets and load leak-isolated local split manifests."""
    import pandas as pd
    from huggingface_hub import snapshot_download

    vi_root = Path(snapshot_download(repo_id=VIINFO_REPO, repo_type="dataset", revision=VIINFO_REV))
    ms_root = Path(snapshot_download(repo_id=MSVD_REPO, repo_type="dataset", revision=MSVD_REV))
    df = pd.read_parquet(ms_root / "data" / "train.parquet")
    ms_all = [
        {"video": str(r["video"]), "captions": [str(x) for x in r["captions"]], "url": str(r.get("url") or r["video"])}
        for r in df.to_dict(orient="records")
    ]
    ms_train, ms_dev, _ = split_msvd_by_url_group(ms_all, seed=seed, dev_ratio=0.15, test_ratio=0.15)
    elig = load_jsonl(splits_dir / "eligible_full.jsonl")
    val300 = load_jsonl(splits_dir / "val_300.jsonl")
    dev60 = load_jsonl(splits_dir / "dev_60.jsonl")
    s_test = json.loads((vi_root / "data" / "single_test.json").read_text(encoding="utf-8"))
    m_test = json.loads((vi_root / "data" / "multi_test.json").read_text(encoding="utf-8"))
    test_imgs = {str(r["image_path"]).replace("\\", "/") for r in s_test}
    for r in m_test:
        test_imgs.update(str(p).replace("\\", "/") for p in r.get("image_paths", []))
    val_imgs = {p for r in val300 for p in r["image_paths"]}
    dev_imgs = {p for r in dev60 for p in r["image_paths"]}
    return {
        "splits_dir": splits_dir,
        "vi_root": vi_root,
        "ms_root": ms_root,
        "ms_train": ms_train,
        "ms_dev": ms_dev,
        "eligible_full": elig,
        "val_300": val300,
        "dev_60": dev60,
        "excluded_imgs": val_imgs | dev_imgs | test_imgs,
    }
