"""Temporal pooling modules for SigLIP-2 video clip retrieval."""

from __future__ import annotations

from typing import Any


def build_temporal_attention_pool(dim: int) -> Any:
    """Create a lightweight learnable temporal attention pooler initialized near-uniform.

    Starts equivalent to normalized mean pooling so pretrained SigLIP-2 representations
    are preserved at initialization. Masks padded frames explicitly via valid_mask.
    """
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class TemporalAttentionPool(nn.Module):
        def __init__(self, hidden_dim: int) -> None:
            super().__init__()
            self.score_proj = nn.Linear(hidden_dim, 1, bias=False)
            nn.init.zeros_(self.score_proj.weight)

        def forward(self, frame_emb: torch.Tensor, valid_mask: torch.Tensor | None = None) -> torch.Tensor:
            """Aggregate (B, F, D) frame embeddings into L2-normalized (B, D) clip embeddings."""
            scores = self.score_proj(frame_emb.float()).squeeze(-1)  # (B, F)
            if valid_mask is not None:
                mask = valid_mask.bool()
                scores = scores.masked_fill(~mask, -1e9)
            weights = F.softmax(scores, dim=-1).unsqueeze(-1)  # (B, F, 1)
            pooled = (weights * frame_emb.float()).sum(dim=1)
            return F.normalize(pooled, p=2, dim=-1).to(frame_emb.dtype)

    return TemporalAttentionPool(dim)
