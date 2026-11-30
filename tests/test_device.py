"""Device seam: one place decides which backend runs and how autocast behaves."""
import pytest
import torch

from conftest import HAS_MPS, requires_mps


def test_importing_wan_never_touches_cuda(monkeypatch):
    # The original T5 module evaluated torch.cuda.current_device() as a default
    # argument, so `import wan` crashed on any machine without CUDA.
    import importlib

    import wan
    import wan.modules.t5 as t5
    importlib.reload(t5)
    assert hasattr(wan, "WanI2VDancer")


def test_resolve_auto_prefers_cuda_then_mps_then_cpu():
    from wan.device import resolve_device
    dev = resolve_device("auto")
    if torch.cuda.is_available():
        assert dev.type == "cuda"
    elif HAS_MPS:
        assert dev.type == "mps"
    else:
        assert dev.type == "cpu"


def test_resolve_explicit_cpu():
    from wan.device import resolve_device
    assert resolve_device("cpu") == torch.device("cpu")


def test_resolve_rejects_unavailable_cuda():
    from wan.device import resolve_device
    if torch.cuda.is_available():
        pytest.skip("CUDA present")
    with pytest.raises(RuntimeError, match="CUDA"):
        resolve_device("cuda")


def test_float64_support_flags():
    from wan.device import supports_float64
    assert supports_float64(torch.device("cpu"))
    assert not supports_float64(torch.device("mps"))


def test_unified_memory_flag():
    from wan.device import is_unified_memory
    assert is_unified_memory(torch.device("mps"))
    assert not is_unified_memory(torch.device("cpu"))


def test_autocast_float32_disables_an_outer_autocast():
    # The VAE runs under autocast(float32) nested inside the sampler's bf16
    # autocast. On CUDA that disables autocast; the helper must do the same.
    from wan.device import autocast
    lin = torch.nn.Linear(8, 8)
    x = torch.randn(2, 8)
    with autocast("cpu", torch.bfloat16):
        assert lin(x).dtype == torch.bfloat16
        with autocast("cpu", torch.float32):
            assert lin(x).dtype == torch.float32


@requires_mps
def test_autocast_bf16_on_mps_runs_conv3d_with_bf16_weights_and_fp32_input():
    # The pose branch feeds a float32 latent into bf16 Conv3d weights.
    from wan.device import autocast
    conv = torch.nn.Conv3d(4, 8, kernel_size=(1, 2, 2), stride=(1, 2, 2)).to("mps", torch.bfloat16)
    x = torch.randn(1, 4, 3, 8, 8, device="mps")
    with autocast("mps", torch.bfloat16):
        y = conv(x)
    assert y.dtype == torch.bfloat16 and y.shape == (1, 8, 3, 4, 4)


@requires_mps
def test_empty_cache_and_synchronize_are_safe_on_mps():
    from wan.device import empty_cache, synchronize
    torch.ones(4, device="mps")
    synchronize(torch.device("mps"))
    empty_cache(torch.device("mps"))
