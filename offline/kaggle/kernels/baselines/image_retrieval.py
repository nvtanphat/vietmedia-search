"""G2 — Thin Kaggle orchestrator for UIT-OpenViIC image retrieval baseline (uses offline.evaluation)."""

from __future__ import annotations

import csv
import os
import subprocess
import sys
from pathlib import Path

from offline.evaluation import evaluate_image_retrieval, load_openviic_split, write_eval_manifest
from src.vietmedia.config import RetrievalConfig
from src.vietmedia.retrieval import SiglipRetrievalEncoder

MODEL_REVISIONS = {
    "google/siglip2-so400m-patch14-384": "e8e487298228002f3d8a82e0cd5c8ea9c567f57f",
    "google/siglip-so400m-patch14-384": "main",
}


def _find_dataset_root() -> Path:
    explicit = os.environ.get("VMS_OPENVIIC_ROOT")
    if explicit:
        return Path(explicit)
    for cand in Path("/kaggle/input").rglob("dev.json"):
        if (cand.parent / "images").is_dir():
            return cand.parent
    raise FileNotFoundError("Set VMS_OPENVIIC_ROOT or mount OpenViIC dev dataset")


def main() -> None:
    run_id = os.environ["VMS_RUN_ID"]
    stage = os.environ.get("VMS_STAGE", "image-baseline")
    source_sha = os.environ["VMS_SOURCE_SHA256"]
    out = Path(os.environ["VMS_OUTPUT_DIR"])
    out.mkdir(parents=True, exist_ok=True)

    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "transformers>=4.49.0", "accelerate", "sentencepiece", "pillow"],
        check=True,
    )
    data_root = _find_dataset_root()
    image_ids, img_paths, qids, qtexts, t2i_qrels, i2t_qrels = load_openviic_split(
        data_root / "dev.json", data_root / "images"
    )

    rows = []
    for model_id, rev in MODEL_REVISIONS.items():
        cfg = RetrievalConfig(model_id=model_id, model_revision=rev, processor_revision=rev)
        enc = SiglipRetrievalEncoder(cfg, device="cuda")
        enc.load()
        res = evaluate_image_retrieval(enc, image_ids, img_paths, qids, qtexts, t2i_qrels, i2t_qrels=i2t_qrels)
        enc.unload()
        rows.append({"dataset": "openviic_dev", "task": "text_to_image", "model_id": model_id, **res["text_to_image"]})
        rows.append({"dataset": "openviic_dev", "task": "image_to_text", "model_id": model_id, **res["image_to_text"]})

    csv_path = out / "baseline_results.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    write_eval_manifest(
        out,
        kind="g2_nb02_image_baseline",
        stage=stage,
        run_id=run_id,
        source_sha256=source_sha,
        file_paths=[csv_path],
        extra_meta={"core_sha256": os.environ.get("VMS_CORE_SHA256")},
    )


if __name__ == "__main__":
    main()
