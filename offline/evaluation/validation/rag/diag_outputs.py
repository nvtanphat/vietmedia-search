"""Output writers for QA resolution and OCR diagnostic ablation."""

from __future__ import annotations

import os
import platform
from pathlib import Path
from typing import Any

from offline.evaluation import sha256_file, write_json


def _write_diag_csv(cp: Path, results: dict[str, Any]) -> None:
    lines = [
        "mode,subset,count,ANLS,Token_F1,Exact_Match,schema_valid_rate,citation_ref_valid_rate,avg_latency_ms,p50_latency_ms,p95_latency_ms"
    ]
    for k, v in results.items():
        for sub in ("overall", "single", "multi"):
            m = v[sub]
            lines.append(
                f"{k},{sub},{m['count']},{m['ANLS']},{m['Token_F1']},{m['Exact_Match']},"
                f"{m['schema_valid_rate']},{m['citation_ref_valid_rate']},{m['avg_latency_ms']},{m['p50_latency_ms']},{m['p95_latency_ms']}"
            )
    cp.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _build_diag_report(
    meta: tuple[str, str, str],
    base_rev: str,
    shas: tuple[str, str, str],
    ocr_time_s: float,
    vram_e2: dict[str, Any],
    results: dict[str, Any],
    torch_mod: Any,
) -> dict[str, Any]:
    run_id, stage, _ = meta
    e1_sha, e2_sha, ocr_sha = shas
    return {
        "schema_version": 1,
        "kind": "g3_diagnostic_2x2_and_ocr",
        "stage": stage,
        "run_id": run_id,
        "core_sha256": os.environ.get("VMS_CORE_SHA256"),
        "base_model_revision": base_rev,
        "e1_adapter_sha256": e1_sha,
        "e2_adapter_sha256": e2_sha,
        "ocr_cache_sha256": ocr_sha,
        "ocr_time_s": ocr_time_s,
        "python": platform.python_version(),
        "torch": torch_mod.__version__,
        "per_device_vram_e2": vram_e2,
        "summary": {
            k: {"overall": v["overall"], "single": v["single"], "multi": v["multi"]} for k, v in results.items()
        },
    }


def write_diagnostic_outputs(
    out: Path,
    meta: tuple[str, str, str],
    base_rev: str,
    shas: tuple[str, str, str],
    ocr_time_s: float,
    vram_e2: dict[str, Any],
    results: dict[str, Any],
    torch_mod: Any,
) -> None:
    """Write diagnostic JSON, CSV, and manifest outputs."""
    run_id, stage, source_sha = meta
    rp, pp, cp = out / "diagnostic_report.json", out / "diagnostic_predictions.json", out / "diagnostic_summary.csv"
    write_json(rp, _build_diag_report(meta, base_rev, shas, ocr_time_s, vram_e2, results, torch_mod))
    write_json(pp, results)
    _write_diag_csv(cp, results)
    files = {
        "diagnostic_report.json": sha256_file(rp),
        "diagnostic_predictions.json": sha256_file(pp),
        "diagnostic_summary.csv": sha256_file(cp),
        "ocr_dev60_cache.json": shas[2],
    }
    manifest = {
        "schema_version": 1,
        "kind": "g3_diagnostic_2x2_and_ocr",
        "stage": stage,
        "run_id": run_id,
        "source_sha256": source_sha,
        "files": files,
    }
    write_json(out / "manifest.json", manifest)
    (out / "SUCCESS").write_text(run_id + "\n", encoding="utf-8")


def eval_bm25_downstream(texts: dict[str, str], eval_items: list[dict[str, Any]]) -> dict[str, Any]:
    """Evaluate cached OCR text quality via downstream OCR-BM25 retrieval and answer containment."""
    import unicodedata

    from src.vietmedia.qa import build_ocr_bm25_index

    bm25 = build_ocr_bm25_index(texts)
    r1 = r5 = all_req5 = mrr10 = 0.0
    ans_in_ocr = 0
    for it in eval_items:
        gt = set(it["image_paths"])
        denom = max(len(gt), 1)
        hits = [doc_id for doc_id, _ in bm25.search(it["question"], top_k=10)]
        r1 += sum(d in gt for d in hits[:1]) / denom
        r5 += sum(d in gt for d in hits[:5]) / denom
        all_req5 += float(gt.issubset(hits[:5]))
        first = next((rk for rk, d in enumerate(hits[:10], start=1) if d in gt), None)
        mrr10 += (1.0 / first) if first is not None else 0.0
        ans = unicodedata.normalize("NFC", str(it.get("answer", ""))).lower().strip()
        joined = " ".join(unicodedata.normalize("NFC", texts.get(p, "")).lower() for p in it["image_paths"])
        ans_in_ocr += int(bool(ans and ans in joined))
    nq = max(len(eval_items), 1)
    return {
        "downstream_bm25_queries": len(eval_items),
        "downstream_bm25_r1": round(r1 / nq, 4),
        "downstream_bm25_r5": round(r5 / nq, 4),
        "downstream_bm25_all_req5": round(all_req5 / nq, 4),
        "downstream_bm25_mrr10": round(mrr10 / nq, 4),
        "answer_verbatim_in_gt_ocr_rate": round(ans_in_ocr / nq, 4),
    }
