#!/usr/bin/env python3
"""Dataset engineering and integrity audit orchestrator for VietMedia Search."""

from __future__ import annotations

import argparse
import os
import random
from pathlib import Path
from typing import Any

from .audit_io import (
    download_file,
    inspect_image_header,
    is_probably_html,
    load_json,
    normalize_vi_text,
    probe_media_ffprobe,
    sha256_file,
    split_and_dedup_captions,
    write_dataset_card,
    write_json,
    write_license_register,
    write_manifest_table,
    write_qrels,
)
from .audit_splits import (
    PINNED_DATASETS,
    audit_msvd_vi,
    audit_openviic,
    audit_viinfographicvqa,
    detect_cross_split_leakage,
)

SEED = 42
SCHEMA_VERSION = 1

__all__ = [
    "PINNED_DATASETS",
    "SCHEMA_VERSION",
    "SEED",
    "audit_msvd_vi",
    "audit_openviic",
    "audit_viinfographicvqa",
    "detect_cross_split_leakage",
    "download_file",
    "inspect_image_header",
    "is_probably_html",
    "main",
    "normalize_vi_text",
    "probe_media_ffprobe",
    "run_audit",
    "sha256_file",
    "split_and_dedup_captions",
]


def _load_plan(dataset_plan_path: Path | None) -> dict[str, dict[str, Any]]:
    plan = {k: dict(v) for k, v in PINNED_DATASETS.items()}
    if dataset_plan_path and dataset_plan_path.is_file():
        loaded = load_json(dataset_plan_path)
        for item in loaded.get("datasets", []):
            ds_id = item.get("id")
            if ds_id in plan:
                plan[ds_id].update(
                    rights_status=item.get("rights_status", plan[ds_id]["rights_status"]),
                    external_api_rights=item.get("external_api_rights", plan[ds_id]["external_api_rights"]),
                )
    return plan


def _summarize_results(
    results: dict[str, dict[str, Any]], plan: dict[str, dict[str, Any]], raw_root: Path
) -> tuple[dict[str, Any], list[str]]:
    blockers: list[str] = []
    summary: dict[str, Any] = {}
    for ds_id, res in results.items():
        item_count = len(res["manifest"])
        error_rate = (res["missing_count"] + res["decode_failed_count"]) / item_count if item_count else 1.0
        rights, ext_rights = plan[ds_id]["rights_status"], plan[ds_id]["external_api_rights"]
        summary[ds_id] = {
            "present": res["present"],
            "item_count": item_count,
            "qrel_count": len(res["qrels"]),
            "missing_count": res["missing_count"],
            "decode_failed_count": res["decode_failed_count"],
            "error_rate": round(error_rate, 6),
            "rights_status": rights,
            "external_api_rights": ext_rights,
        }
        if not res["present"]:
            blockers.append(f"{ds_id}: dataset not present in {raw_root / ds_id}")
        elif error_rate > 0.01:
            blockers.append(f"{ds_id}: error rate {error_rate:.2%} exceeds 1% threshold")
        if rights == "unreviewed":
            blockers.append(f"{ds_id}: rights_status is unreviewed")
        if ds_id == "viinfographicvqa" and ext_rights == "unreviewed":
            blockers.append(f"{ds_id}: external_api_rights is unreviewed")
    return summary, blockers


def _collect_audit_outputs(
    results: dict[str, dict[str, Any]],
) -> tuple[
    list[dict[str, Any]],
    list[dict[str, str]],
    dict[str, dict[str, list[str]]],
    list[dict[str, Any]],
    dict[str, list[dict[str, Any]]],
]:
    all_manifest: list[dict[str, Any]] = []
    all_qrels: list[dict[str, str]] = []
    all_splits: dict[str, dict[str, list[str]]] = {}
    caption_pool: list[dict[str, Any]] = []
    qa_pool: dict[str, list[dict[str, Any]]] = {"single": [], "multi": []}
    for ds_id, res in results.items():
        all_manifest.extend(res["manifest"])
        all_qrels.extend(res["qrels"])
        all_splits[ds_id] = res["splits"]
        caption_pool.extend(res.get("caption_samples", []))
        for k in ("single", "multi"):
            qa_pool[k].extend(res.get("qa_samples", {}).get(k, []))
    return all_manifest, all_qrels, all_splits, caption_pool, qa_pool


def _write_audit_artifacts(
    out_dir: Path,
    report: dict[str, Any],
    manifest_file: str,
    all_splits: dict[str, Any],
    all_qrels: list[dict[str, str]],
    plan: dict[str, Any],
) -> None:
    write_json(out_dir / "split_manifest.json", {"schema_version": SCHEMA_VERSION, "splits": all_splits})
    write_qrels(out_dir / "qrels.tsv", all_qrels)
    write_license_register(out_dir / "license_register.csv", plan)
    write_json(out_dir / "reports" / "data_audit.json", report)
    write_dataset_card(out_dir / "dataset_card.md", report, seed=SEED)
    artifact_rels = [
        "reports/data_audit.json",
        manifest_file,
        "split_manifest.json",
        "qrels.tsv",
        "license_register.csv",
        "dataset_card.md",
    ]
    hashes = {rel: sha256_file(out_dir / rel) for rel in artifact_rels}
    (out_dir / "SHA256SUMS").write_text("".join(f"{d}  {r}\n" for r, d in sorted(hashes.items())), encoding="utf-8")
    if os.environ.get("VMS_RUN_ID") and os.environ.get("VMS_SOURCE_SHA256"):
        hashes["SHA256SUMS"] = sha256_file(out_dir / "SHA256SUMS")
        write_json(
            out_dir / "manifest.json",
            {
                "schema_version": SCHEMA_VERSION,
                "kind": "g0_data_audit",
                "stage": os.environ.get("VMS_STAGE", "data-audit"),
                "run_id": os.environ["VMS_RUN_ID"],
                "source_sha256": os.environ["VMS_SOURCE_SHA256"],
                "gate_status": report["gate_status"],
                "files": hashes,
            },
        )
        (out_dir / "SUCCESS").write_text(os.environ["VMS_RUN_ID"] + "\n", encoding="utf-8")


def run_audit(raw_root: Path, out_dir: Path, dataset_plan_path: Path | None = None) -> dict[str, Any]:
    """Run full dataset integrity, rights, and leakage audit and write artifacts."""
    out_dir.mkdir(parents=True, exist_ok=True)
    plan = _load_plan(dataset_plan_path)
    results = {
        "openviic": audit_openviic(raw_root / "openviic", plan["openviic"]["rights_status"]),
        "msvd_vi": audit_msvd_vi(raw_root / "msvd_vi", plan["msvd_vi"]["rights_status"]),
        "viinfographicvqa": audit_viinfographicvqa(
            raw_root / "viinfographicvqa", plan["viinfographicvqa"]["rights_status"]
        ),
    }
    all_manifest, all_qrels, all_splits, caption_pool, qa_pool = _collect_audit_outputs(results)
    dataset_summary, blockers = _summarize_results(results, plan, raw_root)
    leakage = detect_cross_split_leakage(all_manifest)
    if leakage["exact_sha256_cross_split_count"] > 0:
        blockers.append(f"cross-split exact SHA-256 leakage detected: {leakage['exact_sha256_cross_split_count']}")
    if leakage["source_group_cross_split_count"] > 0:
        blockers.append(f"cross-split source_group leakage detected: {leakage['source_group_cross_split_count']}")
    rng = random.Random(SEED)
    review_samples = {
        "caption_pairs": rng.sample(caption_pool, min(20, len(caption_pool))),
        "qa_single": rng.sample(qa_pool["single"], min(10, len(qa_pool["single"]))),
        "qa_multi": rng.sample(qa_pool["multi"], min(10, len(qa_pool["multi"]))),
    }
    manifest_file = write_manifest_table(out_dir, all_manifest)
    report = {
        "schema_version": SCHEMA_VERSION,
        "gate": "G0",
        "gate_status": "PASS" if not blockers else "BLOCKED",
        "seed": SEED,
        "manifest_file": manifest_file,
        "datasets": dataset_summary,
        "leakage": leakage,
        "blockers": blockers,
        "review_samples": review_samples,
    }
    _write_audit_artifacts(out_dir, report, manifest_file, all_splits, all_qrels, plan)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, default=Path(os.environ.get("VMS_RAW_DATA_DIR", "data/raw")))
    parser.add_argument("--output-dir", type=Path, default=Path(os.environ.get("VMS_OUTPUT_DIR", "runs/g0_audit")))
    parser.add_argument("--dataset-plan", type=Path, default=Path("configs/datasets.plan.json"))
    args = parser.parse_args(argv)
    report = run_audit(args.raw_root, args.output_dir, args.dataset_plan)
    print(f"G0 data audit finished: gate_status={report['gate_status']} blockers={len(report['blockers'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
