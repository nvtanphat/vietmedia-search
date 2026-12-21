"""NB02 — Thin Kaggle orchestrator for UIT-OpenViIC dev baseline (uses src.vietmedia)."""
from __future__ import annotations

import csv
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

from src.vietmedia.configuration import RetrievalConfig
from src.vietmedia.eval import compute_similarity_matrix, evaluate_rankings
from src.vietmedia.retrieval import SiglipRetrievalEncoder, validate_unique_ids


def _sha256_file(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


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
    stage = os.environ.get("VMS_STAGE", "nb02")
    source_sha = os.environ["VMS_SOURCE_SHA256"]
    out = Path(os.environ["VMS_OUTPUT_DIR"])
    out.mkdir(parents=True, exist_ok=True)

    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers>=4.49.0", "accelerate", "sentencepiece", "pillow"], check=True)
    data_root = _find_dataset_root()
    dev = json.loads((data_root / "dev.json").read_text(encoding="utf-8"))
    image_ids = sorted(dev.keys())
    validate_unique_ids(image_ids, "image_ids")
    img_paths = [data_root / "images" / iid for iid in image_ids]
    captions = []
    for iid in image_ids:
        entry = dev[iid]
        raw_list = entry["captions"] if isinstance(entry, dict) else entry
        seen = set()
        for idx, raw in enumerate(raw_list):
            for line in raw.splitlines():
                txt = " ".join(line.strip().split())
                if txt and txt.lower() not in seen:
                    seen.add(txt.lower())
                    captions.append((f"{iid}::c{idx}::{len(seen)}", iid, txt))

    qids = [c[0] for c in captions]
    t2i_qrels = {c[0]: {c[1]} for c in captions}
    i2t_qrels: dict[str, set[str]] = {}
    for qid, iid, _ in captions:
        i2t_qrels.setdefault(iid, set()).add(qid)

    rows = []
    for model_id in ("google/siglip2-so400m-patch14-384", "google/siglip-so400m-patch14-384"):
        cfg = RetrievalConfig(model_id=model_id, model_revision="main", processor_revision="main")
        enc = SiglipRetrievalEncoder(cfg, device="cuda")
        enc.load()
        img_mat = enc.encode_images(img_paths)
        txt_mat = enc.encode_texts([c[2] for c in captions])
        sim = compute_similarity_matrix(txt_mat, img_mat)
        t2i, _ = evaluate_rankings(sim, qids, image_ids, t2i_qrels)
        i2t, _ = evaluate_rankings(sim.T, image_ids, qids, i2t_qrels)
        rows.append({"dataset": "openviic_dev", "task": "text_to_image", "model_id": model_id, **t2i})
        rows.append({"dataset": "openviic_dev", "task": "image_to_text", "model_id": model_id, **i2t})

    csv_path = out / "baseline_results.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    _write_json(
        out / "manifest.json",
        {"schema_version": 1, "kind": "g2_nb02_image_baseline", "stage": stage, "run_id": run_id,
         "core_sha256": os.environ.get("VMS_CORE_SHA256"), "source_sha256": source_sha,
         "files": {"baseline_results.csv": _sha256_file(csv_path)}},
    )
    (out / "SUCCESS").write_text(run_id + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
