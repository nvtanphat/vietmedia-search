"""Single-GPU-owner internal serving package."""

from .residency import ModelResidencyManager, ModelSlotSpec

__all__ = ["ModelResidencyManager", "ModelSlotSpec"]
