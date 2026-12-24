"""Shared smoke check and output helpers for retrieval fine-tuning smoke."""

from __future__ import annotations

import math
import platform
from pathlib import Path
from typing import Any

from offline.evaluation import sha256_file, write_json
from offline.training.retrieval_losses import multi_positive_sigmoid_loss, sigrot_unbalanced_ot_loss
from offline.training.temporal import build_temporal_attention_pool
from src.vietmedia.retrieval import normalize_query_vi, sample_uniform_frames, unwrap_feature_tensor


def _smoke_video_pool(
    model: Any, processor: Any, device: str, ms_root: Path, ms_ids: list[str], t_emb: Any, torch_mod: Any
) -> tuple[float, float]:
    vid_ids_s = ms_ids[:1]
    frames = [im for cid in vid_ids_s for im in sample_uniform_frames(ms_root / cid, num_frames=4)]
    inp_vf = processor(images=frames, return_tensors="pt").to(device)
    with torch_mod.amp.autocast(device_type="cuda", dtype=torch_mod.float16, enabled=(device == "cuda")):
        vf_emb = unwrap_feature_tensor(model.get_image_features(**inp_vf)).view(1, 4, -1)
    pool = build_temporal_attention_pool(vf_emb.shape[-1]).to(device)
    vid_loss = multi_positive_sigmoid_loss(
        pool(vf_emb), t_emb.detach()[:1], vid_ids_s, vid_ids_s, model.logit_scale, model.logit_bias
    )["loss"]
    vid_loss.backward()
    return round(float(vid_loss.item()), 5), round(float(pool.score_proj.weight.grad.norm().item()), 6)


def _encode_ft_smoke_inputs(
    model: Any, processor: Any, device: str, ov_data: tuple[Any, ...], torch_mod: Any
) -> tuple[list[str], list[str], Any, Any]:
    from PIL import Image

    ov_root, ov_ids, ov_texts, ov_qids, ov_qrels = ov_data
    img_sample_ids = ov_ids[:2]
    img_batch = [Image.open(ov_root / "images" / iid).convert("RGB") for iid in img_sample_ids]
    img_txt_mids = [next(iter(ov_qrels[ov_qids[i]])) for i in range(4)]
    inp_v = processor(images=img_batch, return_tensors="pt").to(device)
    inp_t = processor(
        text=[normalize_query_vi(ov_texts[i], lowercase=True) for i in range(4)],
        padding="max_length",
        max_length=64,
        truncation=True,
        return_tensors="pt",
    ).to(device)
    with torch_mod.amp.autocast(device_type="cuda", dtype=torch_mod.float16, enabled=(device == "cuda")):
        v_emb = unwrap_feature_tensor(model.get_image_features(**inp_v))
        t_emb = unwrap_feature_tensor(model.get_text_features(**inp_t))
    return img_sample_ids, img_txt_mids, v_emb, t_emb


def run_ft_smoke_checks(
    model: Any, processor: Any, device: str, ov_data: tuple[Any, ...], ms_root: Path, ms_ids: list[str], torch_mod: Any
) -> dict[str, Any]:
    """Run multi-positive + SIGROT + video pooling forward/backward smoke checks."""
    model.train()
    img_sample_ids, img_txt_mids, v_emb, t_emb = _encode_ft_smoke_inputs(model, processor, device, ov_data, torch_mod)
    mp_res = multi_positive_sigmoid_loss(
        v_emb, t_emb, img_sample_ids, img_txt_mids, model.logit_scale, model.logit_bias
    )
    sigrot_res = sigrot_unbalanced_ot_loss(
        v_emb, t_emb[:2], v_emb.detach(), t_emb[:2].detach(), eps=0.05, reg_m=0.5, max_iter=50
    )
    total_loss = 0.1 * mp_res["loss"] + sigrot_res["loss"]
    if not torch_mod.isfinite(total_loss):
        raise RuntimeError(f"Non-finite smoke loss: {total_loss.item()}")
    total_loss.backward()
    nonfinite = sum(p.grad is not None and not math.isfinite(float(p.grad.norm().item())) for p in model.parameters())
    model.zero_grad(set_to_none=True)
    v_loss, v_gnorm = _smoke_video_pool(model, processor, device, ms_root, ms_ids, t_emb, torch_mod)
    vram_mb = round(torch_mod.cuda.max_memory_allocated() / (1024 * 1024), 1) if torch_mod.cuda.is_available() else 0.0
    return {
        "multi_positive_loss": round(float(mp_res["loss"].item()), 5),
        "multi_positive_pos_count": mp_res["pos_count"],
        "sigrot_loss": round(float(sigrot_res["loss"].item()), 5),
        "sigrot_transport_mass": round(sigrot_res["transport_mass"], 5),
        "video_pool_loss": v_loss,
        "video_pool_grad_norm": v_gnorm,
        "nonfinite_grads": nonfinite,
        "peak_vram_mb": vram_mb,
    }


def _build_ft_smoke_report(
    meta: tuple[str, str, str, str],
    model_info: tuple[str, str],
    model: Any,
    load_s: float,
    r0: dict[str, Any],
    smoke_checks: dict[str, Any],
    torch_mod: Any,
) -> dict[str, Any]:
    run_id, stage, _, mode = meta
    model_id, model_rev = model_info
    return {
        "schema_version": 2,
        "kind": "g3_retrieval_siglip2_smoke",
        "stage": stage,
        "run_id": run_id,
        "mode": mode,
        "model_id": model_id,
        "model_revision": model_rev,
        "load_time_s": load_s,
        "param_counts": {
            "total": sum(p.numel() for p in model.parameters()),
            "vision": sum(p.numel() for n, p in model.named_parameters() if "vision" in n.lower()),
            "text": sum(p.numel() for n, p in model.named_parameters() if "text" in n.lower()),
        },
        "r0_baseline": r0,
        "smoke_checks": smoke_checks,
        "python": platform.python_version(),
        "torch": torch_mod.__version__,
    }


def write_ft_smoke_outputs(
    out: Path,
    meta: tuple[str, str, str, str],
    model_info: tuple[str, str],
    model: Any,
    load_s: float,
    r0: dict[str, Any],
    smoke_checks: dict[str, Any],
    torch_mod: Any,
) -> None:
    """Write smoke report, SHA-256 manifest, and SUCCESS marker."""
    run_id, stage, source_sha, _ = meta
    rp = out / "retrieval_ft_smoke_report.json"
    write_json(rp, _build_ft_smoke_report(meta, model_info, model, load_s, r0, smoke_checks, torch_mod))
    manifest = {
        "schema_version": 2,
        "kind": "g3_retrieval_siglip2_smoke",
        "stage": stage,
        "run_id": run_id,
        "source_sha256": source_sha,
        "files": {"retrieval_ft_smoke_report.json": sha256_file(rp)},
    }
    write_json(out / "manifest.json", manifest)
    (out / "SUCCESS").write_text(f"{run_id}\n", encoding="utf-8")
