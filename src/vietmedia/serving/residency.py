"""Single-T4 model residency manager enforcing VRAM budget and LRU eviction of auxiliary models."""

from __future__ import annotations

import threading
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ModelSlotSpec:
    """VRAM accounting specification for a single GPU model slot."""

    name: str
    tier: str  # "pinned" | "evictable"
    estimated_vram_mb: int


class ModelResidencyManager:
    """Thread-safe VRAM residency tracker protecting pinned core models on a single 16 GB T4."""

    def __init__(self, *, budget_mb: int = 14500, cleanup_fn: Callable[[], None] | None = None) -> None:
        if budget_mb <= 0:
            raise ValueError("budget_mb must be positive")
        self.budget_mb = budget_mb
        self._cleanup_fn = cleanup_fn
        self._lock = threading.Lock()
        self._resident: OrderedDict[str, tuple[ModelSlotSpec, Callable[[], None]]] = OrderedDict()

    def used_vram_mb(self) -> int:
        with self._lock:
            return sum(spec.estimated_vram_mb for spec, _unload in self._resident.values())

    def resident_models(self) -> list[str]:
        with self._lock:
            return list(self._resident.keys())

    def touch(self, name: str) -> None:
        with self._lock:
            if name in self._resident:
                self._resident.move_to_end(name)

    def _evict_for_locked(self, needed_mb: int) -> list[str]:
        evicted: list[str] = []
        while sum(s.estimated_vram_mb for s, _u in self._resident.values()) + needed_mb > self.budget_mb:
            victim_name = next((n for n, (s, _u) in self._resident.items() if s.tier == "evictable"), None)
            if victim_name is None:
                used = sum(s.estimated_vram_mb for s, _u in self._resident.values())
                raise RuntimeError(
                    f"Single-T4 VRAM budget exceeded: used={used}MB + needed={needed_mb}MB > budget={self.budget_mb}MB"
                )
            _spec, unload_fn = self._resident.pop(victim_name)
            unload_fn()
            evicted.append(victim_name)
        return evicted

    def acquire(self, spec: ModelSlotSpec, unload_fn: Callable[[], None]) -> list[str]:
        """Reserve VRAM for a model slot, evicting LRU evictable models when over budget."""
        if spec.tier not in ("pinned", "evictable"):
            raise ValueError(f"Unsupported model tier: {spec.tier!r}")
        with self._lock:
            if spec.name in self._resident:
                self._resident.move_to_end(spec.name)
                return []
            evicted = self._evict_for_locked(spec.estimated_vram_mb)
            if evicted and self._cleanup_fn is not None:
                self._cleanup_fn()
            self._resident[spec.name] = (spec, unload_fn)
            return evicted

    def release(self, name: str) -> bool:
        """Explicitly unload and remove a resident model slot."""
        with self._lock:
            entry = self._resident.pop(name, None)
            if entry is None:
                return False
            entry[1]()
            if self._cleanup_fn is not None:
                self._cleanup_fn()
            return True

    def status(self) -> dict[str, Any]:
        with self._lock:
            items = [
                {"name": n, "tier": s.tier, "estimated_vram_mb": s.estimated_vram_mb}
                for n, (s, _u) in self._resident.items()
            ]
            used = sum(s.estimated_vram_mb for s, _u in self._resident.values())
            return {"budget_mb": self.budget_mb, "used_mb": used, "resident": items}
