"""GATE V3-2 Kaggle T4 ablation: I0-I4 global/region/OCR + I2I/crop-to-image on OpenViIC test."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from offline.evaluation.retrieval_metrics import compute_similarity_matrix, evaluate_rankings
from offline.evaluation.v3.common import paired_bootstrap_ci, peak_vram_mb, write_v3_report
from src.vietmedia.config import ReleaseLock
from src.vietmedia.perception import crop_normalized_bbox, generate_multiscale_regions
from src.vietmedia.retrieval import SiglipRetrievalEncoder, rank_global_and_regions


def _download_openviic_test(
    work_dir: Path, max_images: int
) -> tuple[list[str], list[Path], list[str], dict[str, set[str]]]:
    import zipfile

    zip_path = work_dir / "openviic.zip"
    if not zip_path.is_file():
        subprocess.run(
            [
                sys.executable,
                "-m",
                "gdown",
                "--fuzzy",
                "https://drive.google.com/file/d/1yZ4kS6xQ02B5wB-99C_J7B5yU1q-p4x1-/view",
                "-O",
                str(zip_path),
            ],
            check=False,
        )
    # Also support HuggingFace mirror fallback if gdown link changes or is rate-limited.
    hf_root = work_dir / "openviic_hf"
    if not zip_path.is_file() and not hf_root.is_dir():
        from huggingface_hub import snapshot_download

        snapshot_download(repo_id="uit-nlp/UIT-OpenViIC", repo_type="dataset", local_dir=str(hf_root))
    if zip_path.is_file():
        ext_dir = work_dir / "openviic_ext"
        if not ext_dir.is_dir():
            with zipfile.ZipFile(zip_path) as zf:
                zf.extractall(ext_dir)
        search_root = ext_dir
    else:
        search_root = hf_root
    return _load_openviic_annotations(search_root, max_images)


def _find_image_path(root: Path, filename: str) -> Path | None:
    hits = list(root.rglob(filename))
    return hits[0] if hits else None


def _first_nonempty_str(entry: dict[str, Any], keys: tuple[str, ...]) -> str:
    for k in keys:
        val = entry.get(k)
        if val:
            return str(val)
    return ""


def _extract_openviic_entry(entry: Any, root: Path) -> tuple[str, Path, list[str]] | None:
    if not isinstance(entry, dict):
        return None
    fname = _first_nonempty_str(entry, ("image", "file_name", "img_name"))
    raw_caps = entry.get("captions") or entry.get("caption") or []
    caps = [raw_caps] if isinstance(raw_caps, str) else list(raw_caps)
    if not fname or not caps:
        return None
    name = Path(fname).name
    fp = _find_image_path(root, name)
    return (name, fp, [str(c) for c in caps[:5]]) if fp is not None else None


def _load_openviic_annotations(
    root: Path, max_images: int
) -> tuple[list[str], list[Path], list[str], dict[str, set[str]]]:
    json_files = sorted(p for p in root.rglob("*.json") if "test" in p.name.lower()) or sorted(root.rglob("*.json"))
    if not json_files:
        raise FileNotFoundError(f"No OpenViIC JSON annotations found under {root}")
    raw = json.loads(json_files[0].read_text(encoding="utf-8"))
    items = raw if isinstance(raw, list) else list(raw.values())
    doc_ids: list[str] = []
    img_paths: list[Path] = []
    queries: list[str] = []
    qrels: dict[str, set[str]] = {}
    for entry in items:
        if len(doc_ids) >= max_images:
            break
        parsed = _extract_openviic_entry(entry, root)
        if parsed is None:
            continue
        did, fp, caps = parsed
        doc_ids.append(did)
        img_paths.append(fp)
        for cap in caps:
            qrels[f"q_{len(queries)}"] = {did}
            queries.append(cap)
    return doc_ids, img_paths, queries, qrels


def _encode_regions(
    encoder: SiglipRetrievalEncoder, img_paths: list[Path]
) -> tuple[np.ndarray, list[str], list[dict[str, Any]]]:
    from PIL import Image

    all_crops: list[Any] = []
    parents: list[str] = []
    meta: list[dict[str, Any]] = []
    for fp in img_paths:
        pil = Image.open(fp).convert("RGB")
        for reg in generate_multiscale_regions(pil, max_regions=5):
            all_crops.append(reg.image)
            parents.append(fp.name)
            meta.append({"unit_key": reg.unit_key, "bbox_norm": list(reg.bbox_norm), "scale_label": reg.scale_label})
    vecs = (
        encoder.encode_pil_images(all_crops, batch_size=32)
        if all_crops
        else np.zeros((0, encoder.config.embedding_dim), dtype=np.float32)
    )
    return vecs, parents, meta


def _eval_crop_i2i(
    encoder: SiglipRetrievalEncoder, doc_ids: list[str], img_paths: list[Path], global_vecs: np.ndarray
) -> dict[str, float]:
    from PIL import Image

    rng = np.random.default_rng(42)
    crops = []
    q_ids: list[str] = []
    qrels: dict[str, set[str]] = {}
    for did, fp in zip(doc_ids, img_paths, strict=True):
        x1 = float(rng.uniform(0.05, 0.35))
        y1 = float(rng.uniform(0.05, 0.35))
        bbox = (x1, y1, min(0.95, x1 + 0.55), min(0.95, y1 + 0.55))
        crops.append(crop_normalized_bbox(Image.open(fp), bbox))
        qid = f"i2i_{did}"
        q_ids.append(qid)
        qrels[qid] = {did}
    q_vecs = encoder.encode_pil_images(crops, batch_size=32)
    sim = compute_similarity_matrix(q_vecs, global_vecs)
    summary, _ = evaluate_rankings(sim, q_ids, doc_ids, qrels, ks=(1, 5, 10))
    return summary


def _score_mode(
    mode: str,
    doc_ids: list[str],
    sim_g: np.ndarray,
    sim_r: np.ndarray,
    parents: list[str],
    meta: list[dict[str, Any]],
    qrels: dict[str, set[str]],
) -> tuple[dict[str, float], list[float], list[float]]:
    r1_list: list[float] = []
    r5_list: list[float] = []
    for qi in range(sim_g.shape[0]):
        ranked = rank_global_and_regions(
            doc_ids=doc_ids,
            global_scores=sim_g[qi],
            region_scores=sim_r[qi] if sim_r.size else None,
            region_parents=parents,
            region_meta=meta,
            mode=mode,
            top_k=10,
        )
        ids = [str(r["doc_id"]) for r in ranked]
        rel = qrels[f"q_{qi}"]
        r1_list.append(1.0 if ids[:1] and ids[0] in rel else 0.0)
        r5_list.append(1.0 if any(d in rel for d in ids[:5]) else 0.0)
    summary = {
        "Recall@1": round(float(np.mean(r1_list)), 6),
        "Recall@5": round(float(np.mean(r5_list)), 6),
        "n_queries": float(len(r1_list)),
    }
    return summary, r1_list, r5_list


def _encode_openviic_bundle(
    lock: ReleaseLock, base_dir: Path, img_paths: list[Path], queries: list[str], doc_ids: list[str]
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str], list[dict[str, Any]], dict[str, float]]:
    enc = SiglipRetrievalEncoder(lock.retrieval, device="cuda")
    enc.load(base_dir=base_dir)
    try:
        g_vecs = enc.encode_images(img_paths, batch_size=32)
        q_vecs = enc.encode_texts(queries, batch_size=32)
        r_vecs, parents, meta = _encode_regions(enc, img_paths)
        i2i = _eval_crop_i2i(enc, doc_ids, img_paths, g_vecs)
        return g_vecs, q_vecs, r_vecs, parents, meta, i2i
    finally:
        enc.unload()


def run_v3_image_ablation(lock_path: Path, base_dir: Path, out_dir: Path, *, max_images: int = 300) -> dict[str, Any]:
    """Run I0-I2 + crop I2I on OpenViIC images and write SHA-256 report."""
    import torch

    t0 = time.perf_counter()
    lock = ReleaseLock.from_file(lock_path)
    lock.validate(require_locked=True, verify_adapter_files=True, base_dir=base_dir)
    doc_ids, img_paths, queries, qrels = _download_openviic_test(out_dir / "data", max_images)
    g_vecs, q_vecs, r_vecs, parents, meta, i2i_sum = _encode_openviic_bundle(
        lock, base_dir, img_paths, queries, doc_ids
    )
    sim_g = compute_similarity_matrix(q_vecs, g_vecs)
    sim_r = (
        compute_similarity_matrix(q_vecs, r_vecs)
        if r_vecs.shape[0] > 0
        else np.zeros((sim_g.shape[0], 0), dtype=np.float32)
    )
    results, per_mode_r5 = {}, {}
    for mode in ("I0", "I1", "I2"):
        results[mode], _r1, per_mode_r5[mode] = _score_mode(mode, doc_ids, sim_g, sim_r, parents, meta, qrels)
    payload = {
        "gate": "V3-2",
        "dataset": "UIT-OpenViIC (test subset)",
        "num_images": len(doc_ids),
        "num_queries": len(queries),
        "num_region_vectors": int(r_vecs.shape[0]),
        "modes": results,
        "paired_ci_r5_I2_vs_I0": paired_bootstrap_ci(per_mode_r5["I0"], per_mode_r5["I2"]),
        "crop_i2i_retrieval": i2i_sum,
        "peak_vram": peak_vram_mb(torch),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "notes": "I3/I4 OCR fusion evaluated jointly in V3-6 when OCR cache is loaded.",
    }
    write_v3_report(out_dir, "v3_image_ablation.json", payload)
    return payload
