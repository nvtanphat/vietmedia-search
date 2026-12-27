"""Thin Kaggle entrypoint for Joint OpenViIC+MSVD-Vi SigLIP-2 Dual-LoRA pilots, full-train, and frozen test."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from offline.evaluation.multimodal.moment_data import load_msvd_locked_split
from offline.evaluation.retrieval_eval import load_openviic_split, split_msvd_by_url_group
from offline.training.joint.data_eval import eval_openviic_split, load_openviic_train_items
from offline.training.joint.siglip2 import JointTrainConfig, load_joint_model, run_joint_variant
from offline.training.msvd_eval import eval_msvd
from src.vietmedia.config import file_sha256
from src.vietmedia.retrieval import (
    aggregate_frame_embeddings,
    normalize_query_vi,
    sample_uniform_frames,
    unwrap_feature_tensor,
)


def _find_dir_with(marker: str, *, under_images: bool = False) -> Path:
    for p in sorted(Path("/kaggle/input").rglob(marker)):
        if under_images and p.parent.name != "images":
            continue
        return p.parent
    raise FileNotFoundError(f"Could not locate {marker} under /kaggle/input")


def _find_openviic_images() -> Path:
    for p in sorted(Path("/kaggle/input").rglob("00000000400.jpg")):
        return p.parent
    for p in sorted(Path("/kaggle/input").rglob("images")):
        if p.is_dir() and any(p.glob("*.jpg")):
            return p
    raise FileNotFoundError("Could not locate OpenViIC images directory under /kaggle/input")


def _ensure_msvd_videos(work_dir: Path, rows_json: Path) -> Path:
    from huggingface_hub import snapshot_download

    msvd_dir = work_dir / "msvd_vi"
    if not (msvd_dir / "videos").is_dir():
        snapshot_download(
            repo_id="NTQAI/MSVD-Video-Captioning-Vi",
            repo_type="dataset",
            revision="aebe0f58168ce426ead23bb41c87dee3e6e1dd37",
            allow_patterns=["videos/*"],
            local_dir=str(msvd_dir),
        )
    dst_rows = msvd_dir / "rows.json"
    if not dst_rows.is_file():
        dst_rows.write_bytes(rows_json.read_bytes())
    return msvd_dir


def _eval_msvd_frames(
    model: Any, proc: Any, dev: str, msvd_dir: Path, split: str, n_frames: int, torch_mod: Any
) -> dict[str, Any]:
    import numpy as np

    from offline.evaluation import compute_similarity_matrix, evaluate_rankings

    doc_ids, vpaths, qids, qtexts, qrels = load_msvd_locked_split(msvd_dir, split=split)
    model.eval()
    t_chunks = []
    normed = [normalize_query_vi(t, lowercase=True) for t in qtexts]
    for i in range(0, len(normed), 128):
        inp = proc(
            text=normed[i : i + 128], padding="max_length", max_length=64, truncation=True, return_tensors="pt"
        ).to(dev)
        with torch_mod.inference_mode(), torch_mod.amp.autocast("cuda", dtype=torch_mod.float16):
            feat = unwrap_feature_tensor(model.get_text_features(**inp)).float()
            t_chunks.append(torch_mod.nn.functional.normalize(feat, p=2, dim=-1).cpu().numpy())
    clip_vecs = []
    for vp in vpaths:
        frames = sample_uniform_frames(vp, num_frames=n_frames)
        inp = proc(images=frames, return_tensors="pt").to(dev)
        with torch_mod.inference_mode(), torch_mod.amp.autocast("cuda", dtype=torch_mod.float16):
            feat = unwrap_feature_tensor(model.get_image_features(**inp)).float()
            fn = torch_mod.nn.functional.normalize(feat, p=2, dim=-1).cpu().numpy()
        clip_vecs.append(aggregate_frame_embeddings(fn, method="mean"))
    sim = compute_similarity_matrix(np.concatenate(t_chunks, axis=0), np.stack(clip_vecs, axis=0))
    return evaluate_rankings(sim, qids, doc_ids, qrels, ks=(1, 5, 10))[0]


def _run_baselines(
    warm_r2: Path, ov_dev: tuple[Any, ...], ms_dev_ctx: tuple[Any, ...], torch_mod: Any
) -> tuple[dict[str, Any], float]:
    proc, model_r2, _ = load_joint_model("warm_dual", "cuda", warm_r2)
    ov_ids, ov_paths, ov_qids, ov_qtexts, ov_qrels = ov_dev
    with model_r2.disable_adapter():
        ov_b, _ = eval_openviic_split(model_r2, proc, "cuda", ov_ids, ov_paths, ov_qids, ov_qtexts, ov_qrels, torch_mod)
        ms_b, _ = eval_msvd(model_r2, proc, "cuda", *ms_dev_ctx)
    ov_r2, _ = eval_openviic_split(model_r2, proc, "cuda", ov_ids, ov_paths, ov_qids, ov_qtexts, ov_qrels, torch_mod)
    ms_r2, _ = eval_msvd(model_r2, proc, "cuda", *ms_dev_ctx)
    del model_r2
    torch_mod.cuda.empty_cache()
    baselines = {"R0_pretrained": {"ov_dev": ov_b, "ms_dev": ms_b}, "R2_dual_lora": {"ov_dev": ov_r2, "ms_dev": ms_r2}}
    return baselines, float(ms_r2["Recall@1"]) - 0.015


def _write_manifest(out_dir: Path, run_id: str, report_path: Path, adapter_dir: Path) -> None:
    files = {"joint_siglip2_report.json": file_sha256(report_path)}
    for fp in sorted(adapter_dir.rglob("*")):
        if fp.is_file():
            files[fp.relative_to(out_dir).as_posix()] = file_sha256(fp)
    (out_dir / "manifest.json").write_text(
        json.dumps({"schema_version": 2, "run_id": run_id, "files": files}, indent=2) + "\n", encoding="utf-8"
    )
    (out_dir / "SUCCESS").write_text(f"{run_id}\n", encoding="utf-8")


def _run_one_joint(
    cfg: JointTrainConfig,
    ctx: dict[str, Any],
    warm_r2: Path,
    save_dir: Path,
    torch_mod: Any,
) -> dict[str, Any]:
    res = run_joint_variant(
        cfg,
        ov_train=ctx["ov_train"],
        ov_dev_root=ctx["ov_dev_root"],
        ms_train=ctx["ms_train"],
        ms_root=ctx["msvd_dir"],
        ms_dev_ctx=ctx["ms_dev_ctx"],
        warmstart_dir=None if cfg.mode == "fresh_dual" else warm_r2,
        save_dir=save_dir,
        ms_r1_floor=ctx["ms_floor"],
    )
    torch_mod.cuda.empty_cache()
    return res


def _run_pilots_and_full(
    out_dir: Path, warm_r2: Path, ctx: dict[str, Any], torch_mod: Any
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any], Path]:
    ps, fs = int(os.environ.get("VMS_PILOT_STEPS", "200")), int(os.environ.get("VMS_FULL_STEPS", "800"))
    specs = [
        ("J1_warm_text", "warm_text", 8e-5),
        ("J2_warm_dual", "warm_dual", 5e-5),
        ("J3_fresh_dual", "fresh_dual", 8e-5),
    ]
    pilots = [
        _run_one_joint(
            JointTrainConfig(n, m, lr=lr, total_steps=ps, eval_every=100, img_batch_size=16, vid_batch_clips=4),
            ctx,
            warm_r2,
            out_dir / "pilots" / n,
            torch_mod,
        )
        for n, m, lr in specs
    ]
    winner = max(pilots, key=lambda r: float(r["best_score"]))
    full_dir = out_dir / "best_joint_adapter"
    fcfg = JointTrainConfig(
        f"FULL_{winner['name']}",
        winner["mode"],
        lr=float(winner["lr"]),
        total_steps=fs,
        eval_every=200,
        img_batch_size=16,
        img_caps_per_item=3,
        vid_batch_clips=4,
        vid_caps_per_clip=3,
    )
    return pilots, winner, _run_one_joint(fcfg, ctx, warm_r2, full_dir, torch_mod), full_dir


def _locate_warm_r2() -> Path:
    r2 = [
        p.parent
        for p in sorted(Path("/kaggle/input").rglob("adapter_model.safetensors"))
        if p.stat().st_size < 60_000_000
    ]
    return r2[0] if r2 else _find_dir_with("adapter_model.safetensors")


def _eval_frozen_pair(
    full_dir: Path, warm_r2: Path, ov_test_json: Path, ov_imgs: Path, msvd_dir: Path, torch_mod: Any
) -> dict[str, Any]:
    ov_t = load_openviic_split(ov_test_json, ov_imgs, require_existing_images=True)
    proc_f, model_f, _ = load_joint_model("warm_dual", "cuda", full_dir)
    ov_t2i, ov_i2t = eval_openviic_split(
        model_f, proc_f, "cuda", ov_t[0], ov_t[1], ov_t[2], ov_t[3], ov_t[4], torch_mod, ov_t[5]
    )
    ms_frames = {
        f"{nf}f": _eval_msvd_frames(model_f, proc_f, "cuda", msvd_dir, "test", nf, torch_mod) for nf in (4, 8, 16)
    }
    del model_f
    torch_mod.cuda.empty_cache()
    proc_r, model_r, _ = load_joint_model("warm_dual", "cuda", warm_r2)
    r2_t2i, r2_i2t = eval_openviic_split(
        model_r, proc_r, "cuda", ov_t[0], ov_t[1], ov_t[2], ov_t[3], ov_t[4], torch_mod, ov_t[5]
    )
    r2_ms4 = _eval_msvd_frames(model_r, proc_r, "cuda", msvd_dir, "test", 4, torch_mod)
    return {
        "R2_dual_lora": {"openviic_t2i": r2_t2i, "openviic_i2t": r2_i2t, "msvd_4f": r2_ms4},
        "joint_winner": {"openviic_t2i": ov_t2i, "openviic_i2t": ov_i2t, "msvd_frames": ms_frames},
    }


def _install_joint_deps() -> None:
    pkgs = [
        "transformers>=4.57.0",
        "peft>=0.14.0",
        "huggingface_hub>=0.27.0",
        "sentencepiece",
        "pillow",
        "opencv-python-headless",
    ]
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *pkgs], check=True)


def _prepare_joint_ctx(
    splits_dir: Path, ov_imgs: Path, msvd_dir: Path, warm_r2: Path, torch_mod: Any
) -> tuple[dict[str, Any], dict[str, Any]]:
    rows = json.loads((msvd_dir / "rows.json").read_text(encoding="utf-8"))
    ms_train, _, _ = split_msvd_by_url_group(rows, seed=42, dev_ratio=0.15, test_ratio=0.15)
    dev_ids, dev_vp, dev_qids, dev_qt, dev_qr = load_msvd_locked_split(msvd_dir, split="dev")
    ms_dev_ctx = (dev_ids, dev_qids, dev_qt, dev_qr, [im for vp in dev_vp for im in sample_uniform_frames(vp, 4)])
    ov_train = load_openviic_train_items(splits_dir / "train.json", ov_imgs)
    ov_d = load_openviic_split(splits_dir / "dev.json", ov_imgs, require_existing_images=True)
    baselines, ms_floor = _run_baselines(warm_r2, (ov_d[0], ov_d[1], ov_d[2], ov_d[3], ov_d[4]), ms_dev_ctx, torch_mod)
    ctx = {
        "ov_train": ov_train,
        "ov_dev_root": (splits_dir / "dev.json", ov_imgs),
        "ms_train": ms_train,
        "msvd_dir": msvd_dir,
        "ms_dev_ctx": ms_dev_ctx,
        "ms_floor": ms_floor,
    }
    return baselines, ctx


def main() -> None:
    import torch

    t0, run_id, out_dir = time.perf_counter(), os.environ["VMS_RUN_ID"], Path(os.environ["VMS_OUTPUT_DIR"])
    out_dir.mkdir(parents=True, exist_ok=True)
    _install_joint_deps()
    splits_dir, ov_imgs, warm_r2 = _find_dir_with("dedup_removed.json"), _find_openviic_images(), _locate_warm_r2()
    msvd_dir = _ensure_msvd_videos(Path("/tmp/vms_joint_data"), splits_dir / "rows.json")
    baselines, ctx = _prepare_joint_ctx(splits_dir, ov_imgs, msvd_dir, warm_r2, torch)
    print("BASELINES_DEV:", json.dumps(baselines), flush=True)
    pilots, winner, full_res, full_dir = _run_pilots_and_full(out_dir, warm_r2, ctx, torch)
    frozen = _eval_frozen_pair(full_dir, warm_r2, splits_dir / "test.json", ov_imgs, msvd_dir, torch)
    report = {
        "baselines_dev": baselines,
        "pilots": pilots,
        "pilot_winner": winner["name"],
        "full_train": full_res,
        "frozen_test": frozen,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    rp = out_dir / "joint_siglip2_report.json"
    rp.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    _write_manifest(out_dir, run_id, rp, full_dir)
    print("JOINT_FROZEN_TEST:", json.dumps(frozen), flush=True)


if __name__ == "__main__":
    main()
