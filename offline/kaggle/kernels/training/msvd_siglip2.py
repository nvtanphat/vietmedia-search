"""Thin Kaggle entrypoint for MSVD-Vi SigLIP-2 LoRA training & pilot comparison."""

from __future__ import annotations

import os
import platform
import subprocess
import sys
import time
from pathlib import Path

from offline.evaluation import extract_unique_captions, sha256_file, split_msvd_by_url_group, write_json
from offline.training.msvd_runner import MODEL_ID, MODEL_REV, SEED, train_variant
from src.vietmedia.retrieval import sample_uniform_frames, validate_unique_ids

MSVD_REPO = "NTQAI/MSVD-Video-Captioning-Vi"
MSVD_REV = "aebe0f58168ce426ead23bb41c87dee3e6e1dd37"
SUPPORTED_VARIANTS = ("r2_full_mean", "r3_sigrot", "r4_attn_pool", "pilot_r1_vs_r2")


def _install_deps() -> None:
    pkgs = [
        "transformers>=4.49.0",
        "peft>=0.14.0",
        "huggingface_hub>=0.27.0",
        "sentencepiece",
        "pillow",
        "opencv-python-headless",
        "pandas",
        "pyarrow",
    ]
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *pkgs], check=True)
    subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"], check=False)


def _write_manifest(out: Path, kind: str, stage: str, run_id: str, source_sha: str, extra_paths: list[Path]) -> None:
    files: dict[str, str] = {}
    for fp in extra_paths:
        if fp.is_file():
            files[fp.relative_to(out).as_posix()] = sha256_file(fp)
        elif fp.is_dir():
            for child in sorted(fp.rglob("*")):
                if child.is_file():
                    files[child.relative_to(out).as_posix()] = sha256_file(child)
    write_json(
        out / "manifest.json",
        {
            "schema_version": 2,
            "kind": kind,
            "stage": stage,
            "run_id": run_id,
            "source_sha256": source_sha,
            "files": files,
        },
    )
    (out / "SUCCESS").write_text(f"{run_id}\n", encoding="utf-8")


def main() -> None:
    t_start = time.perf_counter()
    run_id = os.environ["VMS_RUN_ID"]
    stage = os.environ.get("VMS_STAGE", "retrieval-ft")
    source_sha = os.environ["VMS_SOURCE_SHA256"]
    out = Path(os.environ["VMS_OUTPUT_DIR"])
    out.mkdir(parents=True, exist_ok=True)

    variant = os.environ.get("VMS_MSVD_VARIANT", "r2_full_mean").strip().lower()
    if variant not in SUPPORTED_VARIANTS:
        raise ValueError(f"Unsupported VMS_MSVD_VARIANT={variant!r}; expected one of {SUPPORTED_VARIANTS}")
    epochs = int(os.environ.get("VMS_MSVD_EPOCHS", "3"))
    max_steps_env = os.environ.get("VMS_FT_STEPS", "").strip()
    batch_clips = int(os.environ.get("VMS_BATCH_CLIPS", "8"))
    base_lr = float(os.environ.get("VMS_LR", "1e-4"))
    caps_per_clip = int(os.environ.get("VMS_CAPS_PER_CLIP", "4"))
    sigrot_weight = float(os.environ.get("VMS_SIGROT_WEIGHT", "0.5"))

    _install_deps()
    import pandas as pd
    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoProcessor

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ms_root = Path(snapshot_download(repo_id=MSVD_REPO, repo_type="dataset", revision=MSVD_REV))
    df = pd.read_parquet(ms_root / "data" / "train.parquet")
    all_rows = [
        {"video": str(r["video"]), "captions": [str(x) for x in r["captions"]], "url": str(r.get("url") or r["video"])}
        for r in df.to_dict(orient="records")
    ]
    train_rows, dev_rows, _ = split_msvd_by_url_group(all_rows, seed=SEED, dev_ratio=0.15, test_ratio=0.15)
    dev_ids = [r["video"] for r in dev_rows]
    validate_unique_ids(dev_ids, "ms_dev_ids")
    dev_queries = [
        (f"{r['video']}::q{idx}", r["video"], txt)
        for r in dev_rows
        for idx, txt in enumerate(extract_unique_captions(r.get("captions", []), limit=5), start=1)
    ]
    dev_qids, dev_texts = [q[0] for q in dev_queries], [q[2] for q in dev_queries]
    dev_qrels = {q[0]: {q[1]} for q in dev_queries}
    print(
        f"[{variant}] train_clips={len(train_rows)} dev_clips={len(dev_rows)} dev_queries={len(dev_qids)}", flush=True
    )

    processor = AutoProcessor.from_pretrained(MODEL_ID, revision=MODEL_REV)
    dev_frames = [im for r in dev_rows for im in sample_uniform_frames(ms_root / r["video"], num_frames=4)]
    steps_per_epoch = max(1, len(train_rows) // batch_clips)
    common = dict(
        batch_clips=batch_clips,
        train_rows=train_rows,
        ms_root=ms_root,
        dev_ids=dev_ids,
        dev_qids=dev_qids,
        dev_texts=dev_texts,
        dev_qrels=dev_qrels,
        dev_frames=dev_frames,
        processor=processor,
        device=device,
    )

    if variant == "pilot_r1_vs_r2":
        pilot_steps = int(max_steps_env) if max_steps_env else 60
        r1 = train_variant(
            name="R1_text_lora",
            target_tower="text",
            base_lr=3e-5,
            total_steps=pilot_steps,
            steps_per_epoch=pilot_steps,
            caps_per_clip=2,
            use_sigrot=False,
            sigrot_weight=0.0,
            use_attn_pool=False,
            save_best_dir=None,
            sim_out_path=None,
            eval_r0=True,
            **common,
        )
        r2 = train_variant(
            name="R2_dual_lora",
            target_tower="both",
            base_lr=1.5e-5,
            total_steps=pilot_steps,
            steps_per_epoch=pilot_steps,
            caps_per_clip=2,
            use_sigrot=False,
            sigrot_weight=0.0,
            use_attn_pool=False,
            save_best_dir=None,
            sim_out_path=None,
            eval_r0=False,
            **common,
        )
        rp = out / "msvd_lora_pilot_report.json"
        write_json(
            rp,
            {
                "schema_version": 2,
                "kind": "g3_retrieval_msvd_lora_pilot",
                "stage": stage,
                "run_id": run_id,
                "model_id": MODEL_ID,
                "model_revision": MODEL_REV,
                "dataset_repo": MSVD_REPO,
                "dataset_revision": MSVD_REV,
                "train_clips": len(train_rows),
                "dev_clips": len(dev_rows),
                "dev_queries": len(dev_qids),
                "r0_dev": r1["r0_dev"],
                "r1_text_lora": r1,
                "r2_dual_lora": r2,
                "python": platform.python_version(),
                "torch": torch.__version__,
                "elapsed_s": round(time.perf_counter() - t_start, 2),
            },
        )
        _write_manifest(out, "g3_retrieval_msvd_lora_pilot", stage, run_id, source_sha, [rp])
        return

    total_steps = int(max_steps_env) if max_steps_env else steps_per_epoch * epochs
    best_dir, sim_path = out / "best_lora_adapter", out / "best_dev_sim.npy"
    res = train_variant(
        name=variant,
        target_tower="both",
        base_lr=base_lr,
        total_steps=total_steps,
        steps_per_epoch=steps_per_epoch,
        caps_per_clip=caps_per_clip,
        use_sigrot=(variant == "r3_sigrot"),
        sigrot_weight=sigrot_weight,
        use_attn_pool=(variant == "r4_attn_pool"),
        save_best_dir=best_dir,
        sim_out_path=sim_path,
        eval_r0=True,
        **common,
    )
    rp, dev_ids_path = out / "train_report.json", out / "dev_ids.json"
    write_json(dev_ids_path, {"dev_ids": dev_ids, "dev_qids": dev_qids})
    write_json(
        rp,
        {
            "schema_version": 2,
            "kind": "msvd_vi_siglip2_ft",
            "stage": stage,
            "run_id": run_id,
            "variant": variant,
            "model_id": MODEL_ID,
            "model_revision": MODEL_REV,
            "dataset_repo": MSVD_REPO,
            "dataset_revision": MSVD_REV,
            "train_clips": len(train_rows),
            "dev_clips": len(dev_ids),
            "dev_queries": len(dev_qids),
            "epochs": epochs,
            **res,
            "python": platform.python_version(),
            "torch": torch.__version__,
            "elapsed_s": round(time.perf_counter() - t_start, 2),
        },
    )
    _write_manifest(out, "msvd_vi_siglip2_ft", stage, run_id, source_sha, [rp, dev_ids_path, sim_path, best_dir])
    print(
        f"[{variant}] COMPLETE best_step={res['best_step']} best_dev={res['best_dev']} vram_mb={res['peak_vram_mb']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
