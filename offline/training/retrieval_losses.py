"""Differentiable FP32 retrieval losses: Multi-Positive SigLIP Sigmoid & SIGROT (Unbalanced OT).

All loss math executes in FP32 with autocast disabled to guarantee numerical stability
on NVIDIA T4 (FP16 mixed precision). No silent detaches on student embeddings.
"""
from __future__ import annotations

from typing import Any


def build_positive_mask(
    vision_media_ids: list[str],
    text_media_ids: list[str],
    device: Any,
) -> Any:
    """Build float32 binary positive mask of shape (B_v, B_t) matching exact media_id."""
    import torch

    if not vision_media_ids or not text_media_ids:
        raise ValueError("vision_media_ids and text_media_ids must be non-empty")
    mask = [[1.0 if vm == tm else 0.0 for tm in text_media_ids] for vm in vision_media_ids]
    return torch.tensor(mask, dtype=torch.float32, device=device)


def multi_positive_sigmoid_loss(
    vision_emb: Any,
    text_emb: Any,
    vision_media_ids: list[str],
    text_media_ids: list[str],
    logit_scale: Any,
    logit_bias: Any,
    *,
    ignore_mask: Any | None = None,
    max_logit_scale: float = 100.0,
) -> dict[str, Any]:
    """Native SigLIP sigmoid contrastive loss supporting rectangular & multi-positive batches.

    Computes S = clamp(exp(logit_scale), max=max_logit_scale) * (V @ T^T) + logit_bias
    in FP32 with stable logsigmoid: L = -log(sigmoid(y * S)), where y in {-1, +1}.
    """
    import torch
    import torch.nn.functional as F

    if vision_emb.shape[0] != len(vision_media_ids):
        raise ValueError("vision_emb batch size must match vision_media_ids")
    if text_emb.shape[0] != len(text_media_ids):
        raise ValueError("text_emb batch size must match text_media_ids")

    with torch.amp.autocast(device_type=vision_emb.device.type, enabled=False):
        v = F.normalize(vision_emb.float(), p=2, dim=-1)
        t = F.normalize(text_emb.float(), p=2, dim=-1)
        scale = logit_scale.float().exp().clamp(max=max_logit_scale)
        bias = logit_bias.float()
        logits = scale * (v @ t.T) + bias

        pos_mask = build_positive_mask(vision_media_ids, text_media_ids, logits.device)
        labels = 2.0 * pos_mask - 1.0  # +1 positive, -1 negative
        per_pair = -F.logsigmoid(labels * logits)

        if ignore_mask is not None:
            valid = (1.0 - ignore_mask.float()).clamp(min=0.0, max=1.0)
            per_pair = per_pair * valid
            denom = valid.sum().clamp(min=1.0)
        else:
            denom = float(logits.shape[0])

        loss = per_pair.sum() / denom
        pos_count = int(pos_mask.sum().item())
        return {
            "loss": loss,
            "pos_count": pos_count,
            "pair_count": int(logits.numel()),
            "logit_scale_eff": float(scale.detach().item()),
        }


def sigrot_unbalanced_ot_loss(
    v_student: Any,
    t_student: Any,
    v_teacher: Any,
    t_teacher: Any,
    *,
    eps: float = 0.05,
    reg_m: float = 0.5,
    max_iter: int = 100,
    num_eps: float = 1e-8,
) -> dict[str, Any]:
    """Entropic Unbalanced OT loss (SIGROT) for aligned (N, D) media-caption pairs.

    Teacher cross-modal affinity graph:
      G = (G_mm + G_tt + G_mt + G_tm) / 4
    Student transport cost:
      C = 1 - cosine(V_student, T_student)
    Solved in log-domain FP32 with autocast disabled; gradients flow through C to student embeddings.
    """
    import torch
    import torch.nn.functional as F

    if v_student.shape[0] != t_student.shape[0]:
        raise ValueError(
            f"SIGROT requires aligned N x N pairs, got v={v_student.shape[0]} t={t_student.shape[0]}"
        )
    if v_teacher.shape[0] != v_student.shape[0] or t_teacher.shape[0] != t_student.shape[0]:
        raise ValueError("Teacher and student batch sizes must match")
    if eps <= 0 or reg_m <= 0 or max_iter <= 0:
        raise ValueError("eps, reg_m, and max_iter must be positive")

    n = v_student.shape[0]
    with torch.amp.autocast(device_type=v_student.device.type, enabled=False):
        vs = F.normalize(v_student.float(), p=2, dim=-1)
        ts = F.normalize(t_student.float(), p=2, dim=-1)
        vt = F.normalize(v_teacher.float().detach(), p=2, dim=-1)
        tt = F.normalize(t_teacher.float().detach(), p=2, dim=-1)

        g_mm = vt @ vt.T
        g_tt = tt @ tt.T
        g_mt = vt @ tt.T
        g_tm = g_mt.T
        g = (g_mm + g_tt + g_mt + g_tm) / 4.0

        # Target transport marginals from positive teacher affinity (strictly positive via num_eps).
        g_pos = (g - g.min()).clamp(min=num_eps)
        a = g_pos.sum(dim=1)
        a = a / a.sum().clamp(min=num_eps)
        b = g_pos.sum(dim=0)
        b = b / b.sum().clamp(min=num_eps)

        cost = 1.0 - (vs @ ts.T)
        log_k = -cost / eps
        log_a = torch.log(a.clamp(min=num_eps))
        log_b = torch.log(b.clamp(min=num_eps))
        tau = reg_m / (reg_m + eps)

        f = torch.zeros(n, dtype=torch.float32, device=vs.device)
        g_dual = torch.zeros(n, dtype=torch.float32, device=vs.device)
        for _ in range(max_iter):
            f = tau * (log_a - torch.logsumexp(log_k + g_dual.unsqueeze(0), dim=1))
            g_dual = tau * (log_b - torch.logsumexp(log_k + f.unsqueeze(1), dim=0))

        log_pi = f.unsqueeze(1) + log_k + g_dual.unsqueeze(0)
        pi = torch.exp(log_pi).clamp(min=0.0)
        if not torch.isfinite(pi).all():
            raise RuntimeError("Non-finite transport plan in SIGROT solver")
        ot_loss = (pi * cost).sum()
        return {
            "loss": ot_loss,
            "transport_mass": float(pi.sum().detach().item()),
        }
