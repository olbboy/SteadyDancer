"""The ported DiT must compute what the upstream DiT computes.

The upstream module is read from git history (commit UPSTREAM) and executed on CPU
with flash-attn swapped for exact softmax attention, so both versions run the same
weights on the same inputs.
"""
import contextlib
import math
import subprocess
import types

import pytest
import torch

from conftest import ROOT, requires_mps

UPSTREAM = "866a721"  # last upstream commit before the port

TINY = dict(model_type="i2v", in_dim=36, in_dim_c=16, dim=96, ffn_dim=128, freq_dim=32,
            text_dim=32, text_len=16, out_dim=16, num_heads=2, num_layers=2)


def _exact_attention(q, k, v, k_lens=None, **_):
    # flash-attn rounds q, k, v to bf16 before the kernel; do the same
    q16, k16, v16 = (t.to(torch.bfloat16).float() for t in (q, k, v))
    b, lq, n, c = q.shape
    s = torch.einsum("blnc,bmnc->bnlm", q16, k16) / math.sqrt(c)
    if k_lens is not None:
        idx = torch.arange(k.shape[1])
        mask = idx[None, :] < torch.as_tensor(k_lens).view(-1, 1)
        s = s.masked_fill(~mask[:, None, None, :], float("-inf"))
    return torch.einsum("bnlm,bmnc->blnc", s.softmax(-1), v16).to(q.dtype)


def load_upstream_model_module():
    src = subprocess.check_output(
        ["git", "show", f"{UPSTREAM}:wan/modules/model_dancer.py"], cwd=ROOT, text=True)
    src = src.replace("from .attention import flash_attention", "")
    src = src.replace("from .small_archs import", "from wan.modules.small_archs import")
    src = src.replace("from .mobilenetv2_dcd import", "from wan.modules.mobilenetv2_dcd import")
    mod = types.ModuleType("upstream_model_dancer")
    mod.flash_attention = _exact_attention
    exec(compile(src, "upstream_model_dancer.py", "exec"), mod.__dict__)

    return mod


@contextlib.contextmanager
def cuda_autocast_norm_policy():
    """Upstream only ever ran under CUDA autocast, which computes layer_norm and group_norm
    in float32 with float32 weights. CPU autocast lacks that rule, so emulate it while the
    oracle runs (the port bakes it into FP32LayerNorm / FP32GroupNorm)."""
    from wan.modules.fp32_norm import FP32GroupNorm, FP32LayerNorm
    saved = torch.nn.LayerNorm.forward, torch.nn.GroupNorm.forward
    torch.nn.LayerNorm.forward = FP32LayerNorm.forward
    torch.nn.GroupNorm.forward = FP32GroupNorm.forward
    try:
        yield
    finally:
        torch.nn.LayerNorm.forward, torch.nn.GroupNorm.forward = saved


def tiny_inputs(device="cpu", f=3, h=8, w=8, ctx_len=5):
    g = torch.Generator().manual_seed(1)
    r = lambda *s: torch.randn(*s, generator=g)
    return dict(
        x=[r(16, f, h, w).to(device)],
        t=torch.tensor([937.0], device=device),
        context=[r(ctx_len, 32).to(device)],
        seq_len=(f + 2) * (h // 2) * (w // 2),
        condition=r(16, f, h, w).to(device),
        ref_x=r(36, 1, h, w).to(device),
        ref_c=r(36, 1, h, w).to(device),
        clip_fea_x=r(1, 257, 1280).to(device),
        clip_fea_c=r(1, 257, 1280).to(device),
        y=[r(20, f, h, w).to(device)],
    )


@pytest.fixture(scope="module")
def pair():
    upstream = load_upstream_model_module()
    torch.manual_seed(3)
    ref = upstream.WanModel(**TINY).eval()
    # upstream zero-initialises the head; give it real weights so outputs are informative
    torch.nn.init.normal_(ref.head.head.weight, std=0.02)
    from wan.modules.model_dancer import WanModel
    port = WanModel(**TINY).eval()
    port.load_state_dict(ref.state_dict())
    return ref, port


def _rel(a, b):
    return ((a.float() - b.float()).norm() / b.float().norm()).item()


def test_port_matches_upstream_under_bf16_autocast_on_cpu(pair):
    # Upstream only ran with bf16 weights under bf16 autocast (it hard-casts the
    # self-attention output to bf16), so compare in exactly that regime.
    import copy
    ref, port = (copy.deepcopy(m).to(torch.bfloat16) for m in pair)
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
        with cuda_autocast_norm_policy():
            expected = ref(**tiny_inputs())[0]
        got = port(**tiny_inputs())[0]
    assert got.shape == expected.shape == (16, 3, 8, 8)
    assert _rel(got, expected) < 1e-2


def test_port_runs_in_plain_float32_on_cpu(pair):
    # Upstream crashed here (bf16 activations into fp32 Linear); the port does not.
    _, port = pair
    with torch.no_grad():
        out = port(**tiny_inputs())[0]
    assert out.dtype == torch.float32 and torch.isfinite(out).all()


def test_state_dict_keys_are_unchanged(pair):
    ref, port = pair
    assert list(ref.state_dict()) == list(port.state_dict())


def test_builds_on_meta_device_with_real_rope_table():
    from wan.modules.model_dancer import WanModel
    with torch.device("meta"):
        m = WanModel(**TINY)
    assert m.blocks[0].self_attn.q.weight.is_meta
    assert m.freqs.device.type == "cpu" and not m.freqs.is_meta


@requires_mps
def test_mps_bf16_autocast_tracks_cpu_float32(pair):
    _, port = pair
    with torch.no_grad():
        expected = port(**tiny_inputs())[0]
        mps_model = WanModel_copy(port).to("mps", torch.bfloat16)
        from wan.device import autocast
        with autocast("mps", torch.bfloat16):
            got = mps_model(**tiny_inputs("mps"))[0]
    assert got.device.type == "mps"
    rel = _rel(got.cpu(), expected)
    assert rel < 0.03, f"relative error {rel:.4f}"


def WanModel_copy(model):
    import copy
    return copy.deepcopy(model)
