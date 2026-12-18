"""Safe GPU/RAM memory cleanup that never purges VRAM while an active model is running."""

from __future__ import annotations

import gc
import sys
import threading
from contextlib import contextmanager
from dataclasses import dataclass

_LOCK = threading.Lock()
_ACTIVE_GPU_LEASES: dict[str, int] = {}


@dataclass(slots=True)
class CleanupReport:
    """Result returned after attempting a guarded memory/VRAM cleanup."""

    gc_collected_objects: int
    gpu_cache_cleared: bool
    active_gpu_models: int
    skipped_reason: str = ""


def acquire_gpu_model(name: str = "whisper") -> None:
    """Register an active GPU model lease so concurrent cleanup does not evict live VRAM."""
    with _LOCK:
        _ACTIVE_GPU_LEASES[name] = _ACTIVE_GPU_LEASES.get(name, 0) + 1


def release_gpu_model(name: str = "whisper") -> None:
    """Release an active GPU model lease when unloading or finishing a job."""
    with _LOCK:
        cur = _ACTIVE_GPU_LEASES.get(name, 0)
        if cur <= 1:
            _ACTIVE_GPU_LEASES.pop(name, None)
        else:
            _ACTIVE_GPU_LEASES[name] = cur - 1


def active_gpu_model_count() -> int:
    """Return the number of active GPU model leases currently held."""
    with _LOCK:
        return sum(_ACTIVE_GPU_LEASES.values())


def has_active_gpu_model() -> bool:
    """Return True if any GPU model is currently loaded and active."""
    return active_gpu_model_count() > 0


@contextmanager
def gpu_model_lease(name: str = "whisper"):
    """Context manager acquiring a GPU model lease and cleaning up safely on exit."""
    acquire_gpu_model(name)
    try:
        yield
    finally:
        release_gpu_model(name)
        safe_release_gpu_and_ram(force_gc=True, allow_gpu_purge=True)


def safe_release_gpu_and_ram(
    *,
    force_gc: bool = True,
    allow_gpu_purge: bool = True,
) -> CleanupReport:
    """Run Python GC and optionally release CUDA allocator caches only when no GPU model is active."""
    collected = gc.collect() if force_gc else 0
    active = active_gpu_model_count()
    if active > 0:
        return CleanupReport(
            gc_collected_objects=collected,
            gpu_cache_cleared=False,
            active_gpu_models=active,
            skipped_reason="Active GPU model still holds a lease; skipped GPU memory clear.",
        )

    gpu_cleared = False
    if allow_gpu_purge:
        # Only flush PyTorch CUDA allocator if torch is already imported in-process.
        torch_mod = sys.modules.get("torch")
        if torch_mod is not None:
            try:
                cuda = getattr(torch_mod, "cuda", None)
                if cuda is not None and cuda.is_available():
                    cuda.empty_cache()
                    cuda.ipc_collect()
                    gpu_cleared = True
            except Exception:
                pass
    return CleanupReport(
        gc_collected_objects=collected,
        gpu_cache_cleared=gpu_cleared,
        active_gpu_models=0,
    )
