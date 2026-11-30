"""Single seam for everything that differs between CUDA, Apple GPUs (MPS) and CPU.

Upstream hard-coded ``cuda`` in a dozen places. Every device decision in the port goes
through this module instead, so the rest of the code reads the same on every backend.
"""
import gc

import torch

__all__ = [
    "resolve_device", "autocast", "empty_cache", "synchronize", "free_memory",
    "supports_float64", "is_unified_memory",
]


def resolve_device(name="auto", index=0):
    """Return the torch device for ``name`` ("auto", "cuda", "mps", "cpu" or "cuda:N").

    "auto" picks CUDA, then the Apple GPU, then CPU. Asking for a backend this machine
    lacks raises instead of silently running somewhere much slower.
    """
    if isinstance(name, torch.device):
        name = str(name)
    if name == "auto":
        if torch.cuda.is_available():
            return torch.device(f"cuda:{index}")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    device = torch.device(f"cuda:{index}" if name == "cuda" else name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but this PyTorch build or machine has no CUDA GPU.")
    if device.type == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS was requested but no Apple GPU is available to PyTorch.")
    return device


def _device_type(device):
    return torch.device(device).type if not isinstance(device, torch.device) else device.type


def supports_float64(device):
    """Metal has no float64; CUDA and CPU do."""
    return _device_type(device) != "mps"


def is_unified_memory(device):
    """On Apple silicon CPU and GPU share one memory pool, so moving a model to CPU frees nothing."""
    return _device_type(device) == "mps"


def autocast(device, dtype):
    """Autocast for ``device``.

    ``float32`` means "full precision": it disables any enclosing autocast, which is what
    upstream's ``torch.cuda.amp.autocast(dtype=torch.float32)`` did for the VAE.
    """
    device_type = _device_type(device)
    if dtype == torch.float32:
        return torch.autocast(device_type=device_type, enabled=False)
    return torch.autocast(device_type=device_type, dtype=dtype)


def synchronize(device):
    device_type = _device_type(device)
    if device_type == "cuda":
        torch.cuda.synchronize()
    elif device_type == "mps":
        torch.mps.synchronize()


def empty_cache(device):
    device_type = _device_type(device)
    if device_type == "cuda":
        torch.cuda.empty_cache()
    elif device_type == "mps":
        torch.mps.empty_cache()


def free_memory(device):
    """Collect Python garbage, then hand cached GPU blocks back to the system."""
    gc.collect()
    empty_cache(device)

