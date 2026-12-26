"""GATE V3-2 ablation: strict dev-select -> frozen-test OpenViIC (I0-I2, T2I/I2T, crop I2I)."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from offline.evaluation.multimodal.common import paired_bootstrap_ci, peak_vram_mb, write_v3_report
from offline.evaluation.retrieval_metrics import compute_similarity_matrix, evaluate_rankings
from src.vietmedia.config import ReleaseLock
from src.vietmedia.perception import crop_normalized_bbox, generate_multiscale_regions
from src.vietmedia.retrieval import SiglipRetrievalEncoder, rank_global_and_regions


def _build_image_index(root: Path) -> dict[str, Path]:
    img_map: dict[str, Path] = {}
    for p in root.rglob("*"):
        if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp"):
            img_map.setdefault(p.name, p)
    return img_map


def _ensure_openviic_root(work_dir: Path, data_dir: Path | None) -> Path:
    if data_dir is not None and data_dir.is_dir():
        return data_dir
    import zipfile

    zip_path = work_dir / "openviic.zip"
    ext_dir = work_dir / "openviic_ext"
    hf_root = work_dir / "openviic_hf"
    if not zip_path.is_file() and not hf_root.is_dir():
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
    if zip_path.is_file():
        if not ext_dir.is_dir():
            with zipfile.ZipFile(zip_path) as zf:
                zf.extractall(ext_dir)
        return ext_dir
    if not hf_root.is_dir():
        from huggingface_hub import snapshot_download

        snapshot_download(repo_id="uit-nlp/UIT-OpenViIC", repo_type="dataset", local_dir=str(hf_root))
    return hf_root


def _normalize_captions(val: Any) -> list[str]:
    raw_caps = val.get("captions") or val.get("caption") or [] if isinstance(val, dict) else val
    caps = [raw_caps] if isinstance(raw_caps, str) else list(raw_caps or [])
    return [str(c) for c in caps[:5] if str(c).strip()]


def _extract_list_entry(entry: Any) -> tuple[str, list[str]] | None:
    if not isinstance(entry, dict):
        return None
    fname = str(entry.get("image") or entry.get("file_name") or entry.get("img_name") or "")
    caps = _normalize_captions(entry)
    return (Path(fname).name, caps) if (fname and caps) else None


def _iter_openviic_records(raw: Any) -> list[tuple[str, list[str]]]:
    if isinstance(raw, dict):
        return [(Path(str(fname)).name, caps) for fname, val in raw.items() if (caps := _normalize_captions(val))]
    return [pair for entry in (raw if isinstance(raw, list) else []) if (pair := _extract_list_entry(entry))]


def _find_split_json(root: Path, split_name: str) -> Path:
    exact = sorted(p for p in root.rglob("*.json") if p.name.lower() == f"{split_name}.json")
    fuzzy = exact or sorted(p for p in root.rglob("*.json") if split_name in p.name.lower())
    if not fuzzy:
        raise FileNotFoundError(f"OpenViIC {split_name}.json not found under {root}")
    return fuzzy[0]


def load_openviic_split(
    root: Path, split_name: str, img_map: dict[str, Path], max_images: int
) -> tuple[list[str], list[Path], list[str], dict[str, set[str]], dict[str, set[str]]]:
    """Load dict-keyed or list-formatted OpenViIC split JSON into aligned T2I & I2T structures."""
    raw = json.loads(_find_split_json(root, split_name).read_text(encoding="utf-8"))
    doc_ids, img_paths, queries = [], [], []
    t2i_qrels: dict[str, set[str]] = {}
    i2t_qrels: dict[str, set[str]] = {}
    for name, caps in _iter_openviic_records(raw):
        if len(doc_ids) >= max_images:
            break
        fp = img_map.get(name)
        if fp is None:
            continue
        doc_ids.append(name)
        img_paths.append(fp)
        i2t_qrels[name] = set()
        for cap in caps:
            qid = f"q_{len(queries)}"
            queries.append(cap)
            t2i_qrels[qid] = {name}
            i2t_qrels[name].add(qid)
    return doc_ids, img_paths, queries, t2i_qrels, i2t_qrels


def _encode_regions(
    encoder: SiglipRetrievalEncoder, img_paths: list[Path]
) -> tuple[np.ndarray, list[str], list[dict[str, Any]]]:
    from PIL import Image

    all_crops, parents, meta = [], [], []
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
    crops, q_ids, qrels = [], [], {}
    for did, fp in zip(doc_ids, img_paths, strict=True):
        x1, y1 = float(rng.uniform(0.05, 0.35)), float(rng.uniform(0.05, 0.35))
        bbox = (x1, y1, min(0.95, x1 + 0.55), min(0.95, y1 + 0.55))
        crops.append(crop_normalized_bbox(Image.open(fp), bbox))
        qid = f"i2i_{did}"
        q_ids.append(qid)
        qrels[qid] = {did}
    sim = compute_similarity_matrix(encoder.encode_pil_images(crops, batch_size=32), global_vecs)
    summary, _ = evaluate_rankings(sim, q_ids, doc_ids, qrels, ks=(1, 5, 10))
    return summary


def _build_region_sim_matrix(
    mode: str,
    doc_ids: list[str],
    sim_g: np.ndarray,
    sim_r: np.ndarray,
    parents: list[str],
    meta: list[dict[str, Any]],
) -> np.ndarray:
    mat = np.full_like(sim_g, -1e4, dtype=np.float32)
    doc_pos = {d: i for i, d in enumerate(doc_ids)}
    reg_row: np.ndarray | None = None
    for qi in range(sim_g.shape[0]):
        reg_row = sim_r[qi] if sim_r.size else None
        ranked = rank_global_and_regions(
            doc_ids=doc_ids,
            global_scores=sim_g[qi],
            region_scores=reg_row,
            region_parents=parents,
            region_meta=meta,
            mode=mode,
            top_k=len(doc_ids),
        )
        for item in ranked:
            mat[qi, doc_pos[str(item["doc_id"])]] = float(item["score"])
    return mat


def _score_t2i_mode(
    mode: str,
    doc_ids: list[str],
    sim_g: np.ndarray,
    sim_r: np.ndarray,
    parents: list[str],
    meta: list[dict[str, Any]],
    qrels: dict[str, set[str]],
) -> tuple[dict[str, float], list[float], list[float]]:
    q_ids = [f"q_{i}" for i in range(sim_g.shape[0])]
    mat = sim_g if mode == "I0" else _build_region_sim_matrix(mode, doc_ids, sim_g, sim_r, parents, meta)
    summary, rows = evaluate_rankings(mat, q_ids, doc_ids, qrels, ks=(1, 5, 10))
    return summary, [float(r["recall_1"]) for r in rows], [float(r["recall_5"]) for r in rows]


def _eval_split(
    enc: SiglipRetrievalEncoder,
    split_name: str,
    root: Path,
    img_map: dict[str, Path],
    max_images: int,
    modes: tuple[str, ...],
    *,
    run_i2i: bool = False,
) -> dict[str, Any]:
    doc_ids, img_paths, queries, t2i_qrels, i2t_qrels = load_openviic_split(root, split_name, img_map, max_images)
    g_vecs = enc.encode_images(img_paths, batch_size=32)
    q_vecs = enc.encode_texts(queries, batch_size=32)
    r_vecs, parents, meta = _encode_regions(enc, img_paths)
    sim_g = compute_similarity_matrix(q_vecs, g_vecs)
    sim_r = (
        compute_similarity_matrix(q_vecs, r_vecs)
        if r_vecs.shape[0] > 0
        else np.zeros((sim_g.shape[0], 0), dtype=np.float32)
    )
    i2t_sum, _ = evaluate_rankings(sim_g.T, doc_ids, [f"q_{i}" for i in range(len(queries))], i2t_qrels, ks=(1, 5, 10))
    t2i_res, r5_lists = {}, {}
    for m in modes:
        t2i_res[m], _r1, r5_lists[m] = _score_t2i_mode(m, doc_ids, sim_g, sim_r, parents, meta, t2i_qrels)
    out: dict[str, Any] = {
        "num_images": len(doc_ids),
        "num_queries": len(queries),
        "num_region_vectors": int(r_vecs.shape[0]),
        "t2i_modes": t2i_res,
        "i2t_global": i2t_sum,
    }
    if run_i2i:
        out["crop_i2i_retrieval"] = _eval_crop_i2i(enc, doc_ids, img_paths, g_vecs)
    return {"summary": out, "r5_lists": r5_lists}


def _select_dev_winner(t2i_modes: dict[str, dict[str, float]]) -> str:
    return max(t2i_modes.keys(), key=lambda m: (t2i_modes[m]["Recall@5"], t2i_modes[m]["Recall@1"], m == "I0"))


def _execute_dev_then_test(
    lock: ReleaseLock, base_dir: Path, root: Path, img_map: dict[str, Path], max_dev: int, max_test: int
) -> tuple[dict[str, Any], str, dict[str, Any], dict[str, float]]:
    enc = SiglipRetrievalEncoder(lock.retrieval, device="cuda")
    enc.load(base_dir=base_dir)
    try:
        dev = _eval_split(enc, "dev", root, img_map, max_dev, ("I0", "I1", "I2"))
        winner = _select_dev_winner(dev["summary"]["t2i_modes"])
        test_modes = ("I0", winner) if winner != "I0" else ("I0",)
        test = _eval_split(enc, "test", root, img_map, max_test, test_modes, run_i2i=True)
    finally:
        enc.unload()
    ci_test = (
        paired_bootstrap_ci(test["r5_lists"]["I0"], test["r5_lists"][winner])
        if winner != "I0"
        else {"mean_diff": 0.0, "ci_low": 0.0, "ci_high": 0.0, "n": float(len(test["r5_lists"]["I0"]))}
    )
    return dev, winner, test, ci_test


def run_v3_image_ablation(
    lock_path: Path,
    base_dir: Path,
    out_dir: Path,
    *,
    data_dir: Path | None = None,
    max_dev_images: int = 300,
    max_test_images: int = 500,
) -> dict[str, Any]:
    """Run strict dev-selection (I0-I2) then frozen-test comparison (I0 vs dev winner) + I2I."""
    import torch

    t0 = time.perf_counter()
    lock = ReleaseLock.from_file(lock_path)
    lock.validate(require_locked=True, verify_adapter_files=True, base_dir=base_dir)
    root = _ensure_openviic_root(out_dir / "data", data_dir)
    img_map = _build_image_index(root)
    dev, winner, test, ci_test = _execute_dev_then_test(lock, base_dir, root, img_map, max_dev_images, max_test_images)
    payload = {
        "gate": "V3-2",
        "protocol": "dev_selection_then_frozen_test",
        "dev_ablation": dev["summary"],
        "selected_mode_from_dev": winner,
        "dev_ci_r5_I2_vs_I0": paired_bootstrap_ci(dev["r5_lists"]["I0"], dev["r5_lists"]["I2"]),
        "frozen_test": test["summary"],
        "test_ci_r5_winner_vs_I0": ci_test,
        "peak_vram": peak_vram_mb(torch),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "notes": "I3/I4 OCR fusion evaluated separately when OCR cache is enabled; zero tuning performed on frozen test.",
    }
    write_v3_report(out_dir, "v3_image_ablation.json", payload)
    return payload
