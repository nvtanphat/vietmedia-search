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


def _resolve_loss_masks(
    logits_shape: tuple[int, ...],
    device: Any,
    vision_media_ids: list[str],
    text_media_ids: list[str],
    pos_mask_override: Any | None,
    ignore_mask: Any | None,
    torch_mod: Any,
) -> tuple[Any, Any]:
    if pos_mask_override is not None:
        if tuple(pos_mask_override.shape) != logits_shape:
            raise ValueError(f"pos_mask_override shape {tuple(pos_mask_override.shape)} != logits shape {logits_shape}")
        pos_mask = pos_mask_override.float().to(device).clamp(min=0.0, max=1.0)
    else:
        pos_mask = build_positive_mask(vision_media_ids, text_media_ids, device)
    if ignore_mask is not None:
        if tuple(ignore_mask.shape) != logits_shape:
            raise ValueError(f"ignore_mask shape {tuple(ignore_mask.shape)} != logits shape {logits_shape}")
        valid = (1.0 - ignore_mask.float().to(device)).clamp(min=0.0, max=1.0)
    else:
        valid = torch_mod.ones(logits_shape, dtype=torch_mod.float32, device=device)
    return pos_mask, valid


def _reduce_sigmoid_loss(
    per_pair: Any,
    pos_mask: Any,
    valid: Any,
    balance_pos_neg: bool,
    pos_loss_weight: float,
    ignore_mask: Any | None,
    batch_rows: int,
) -> tuple[Any, Any, Any]:
    pos_valid, neg_valid = pos_mask * valid, (1.0 - pos_mask) * valid
    pos_count_f, neg_count_f = pos_valid.sum(), neg_valid.sum()
    if balance_pos_neg:
        pos_term = pos_loss_weight * ((per_pair * pos_valid).sum() / pos_count_f.clamp(min=1.0))
        neg_term = (1.0 - pos_loss_weight) * ((per_pair * neg_valid).sum() / neg_count_f.clamp(min=1.0))
        loss = pos_term + neg_term
    elif ignore_mask is not None:
        loss = (per_pair * valid).sum() / valid.sum().clamp(min=1.0)
    else:
        loss = per_pair.sum() / float(batch_rows)
    return loss, pos_count_f, neg_count_f


def multi_positive_sigmoid_loss(
    vision_emb: Any,
    text_emb: Any,
    vision_media_ids: list[str],
    text_media_ids: list[str],
    logit_scale: Any,
    logit_bias: Any,
    *,
    pos_mask_override: Any | None = None,
    ignore_mask: Any | None = None,
    balance_pos_neg: bool = False,
    pos_loss_weight: float = 0.5,
    max_logit_scale: float = 100.0,
) -> dict[str, Any]:
    """Native SigLIP sigmoid contrastive loss supporting rectangular & multi-positive batches."""
    import torch
    import torch.nn.functional as F

    if vision_emb.shape[0] != len(vision_media_ids) or text_emb.shape[0] != len(text_media_ids):
        raise ValueError("vision_emb/text_emb batch sizes must match media_id lists")
    if not (0.0 < pos_loss_weight < 1.0):
        raise ValueError(f"pos_loss_weight must be in (0, 1), got {pos_loss_weight}")
    with torch.amp.autocast(device_type=vision_emb.device.type, enabled=False):
        v, t = F.normalize(vision_emb.float(), p=2, dim=-1), F.normalize(text_emb.float(), p=2, dim=-1)
        scale = logit_scale.float().exp().clamp(max=max_logit_scale)
        logits = scale * (v @ t.T) + logit_bias.float()
        pos_mask, valid = _resolve_loss_masks(
            tuple(logits.shape), logits.device, vision_media_ids, text_media_ids, pos_mask_override, ignore_mask, torch
        )
        per_pair = -F.logsigmoid((2.0 * pos_mask - 1.0) * logits)
        loss, pos_count_f, neg_count_f = _reduce_sigmoid_loss(
            per_pair, pos_mask, valid, balance_pos_neg, pos_loss_weight, ignore_mask, logits.shape[0]
        )
        return {
            "loss": loss,
            "pos_count": int(pos_count_f.item()),
            "neg_count": int(neg_count_f.item()),
            "pair_count": int(valid.sum().item()),
            "logit_scale_eff": float(scale.detach().item()),
        }


def _solve_sinkhorn_ot(
    cost: Any, a: Any, b: Any, *, eps: float, reg_m: float, max_iter: int, num_eps: float, torch_mod: Any
) -> Any:
    log_k = -cost / eps
    log_a, log_b = torch_mod.log(a.clamp(min=num_eps)), torch_mod.log(b.clamp(min=num_eps))
    tau = reg_m / (reg_m + eps)
    f = torch_mod.zeros(cost.shape[0], dtype=torch_mod.float32, device=cost.device)
    g_dual = torch_mod.zeros(cost.shape[0], dtype=torch_mod.float32, device=cost.device)
    for _ in range(max_iter):
        f = tau * (log_a - torch_mod.logsumexp(log_k + g_dual.unsqueeze(0), dim=1))
        g_dual = tau * (log_b - torch_mod.logsumexp(log_k + f.unsqueeze(1), dim=0))
    pi = torch_mod.exp(f.unsqueeze(1) + log_k + g_dual.unsqueeze(0)).clamp(min=0.0)
    if not torch_mod.isfinite(pi).all():
        raise RuntimeError("Non-finite transport plan in SIGROT solver")
    return pi


def _sigrot_marginals(vt: Any, tt: Any, num_eps: float) -> tuple[Any, Any]:
    g_mt = vt @ tt.T
    g = ((vt @ vt.T) + (tt @ tt.T) + g_mt + g_mt.T) / 4.0
    g_pos = (g - g.min()).clamp(min=num_eps)
    a, b = g_pos.sum(dim=1), g_pos.sum(dim=0)
    return a / a.sum().clamp(min=num_eps), b / b.sum().clamp(min=num_eps)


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
    """Entropic Unbalanced OT loss (SIGROT) for aligned (N, D) media-caption pairs."""
    import torch
    import torch.nn.functional as F

    if (
        v_student.shape[0] != t_student.shape[0]
        or v_teacher.shape[0] != v_student.shape[0]
        or t_teacher.shape[0] != t_student.shape[0]
    ):
        raise ValueError("Teacher and student batch sizes must match and be aligned N x N pairs")
    if eps <= 0 or reg_m <= 0 or max_iter <= 0:
        raise ValueError("eps, reg_m, and max_iter must be positive")
    with torch.amp.autocast(device_type=v_student.device.type, enabled=False):
        vs, ts = F.normalize(v_student.float(), p=2, dim=-1), F.normalize(t_student.float(), p=2, dim=-1)
        vt, tt = (
            F.normalize(v_teacher.float().detach(), p=2, dim=-1),
            F.normalize(t_teacher.float().detach(), p=2, dim=-1),
        )
        a_norm, b_norm = _sigrot_marginals(vt, tt, num_eps)
        cost = 1.0 - (vs @ ts.T)
        pi = _solve_sinkhorn_ot(
            cost, a_norm, b_norm, eps=eps, reg_m=reg_m, max_iter=max_iter, num_eps=num_eps, torch_mod=torch
        )
        return {"loss": (pi * cost).sum(), "transport_mass": float(pi.sum().detach().item())}
