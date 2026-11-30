"""Attention without flash-attn: same maths as the varlen flash kernel, bounded memory."""
import math

import pytest
import torch

from conftest import requires_mps


def reference_attention(q, k, v, k_lens=None, causal=False, softmax_scale=None):
    """Plain softmax(QK^T)V in float64, layout [B, L, N, C] like flash_attn."""
    q, k, v = (t.double() for t in (q, k, v))
    b, lq, n, c = q.shape
    lk = k.shape[1]
    scale = softmax_scale if softmax_scale is not None else 1.0 / math.sqrt(c)
    s = torch.einsum("blnc,bmnc->bnlm", q, k) * scale
    mask = torch.ones(b, 1, lq, lk, dtype=torch.bool)
    if k_lens is not None:
        for i, kl in enumerate(k_lens.tolist()):
            mask[i, :, :, kl:] = False
    if causal:
        mask &= torch.ones(lq, lk, dtype=torch.bool).tril()
    s = s.masked_fill(~mask, float("-inf"))
    return torch.einsum("bnlm,bmnc->blnc", s.softmax(-1), v)


@pytest.mark.parametrize("chunk_bytes", [None, 1])
def test_matches_reference_without_lengths(chunk_bytes):
    from wan.modules.attention import sdpa_attention
    q, k, v = (torch.randn(2, 37, 4, 16) for _ in range(3))
    out = sdpa_attention(q, k, v, dtype=torch.float32, max_chunk_bytes=chunk_bytes)
    assert out.shape == (2, 37, 4, 16)
    torch.testing.assert_close(out.double(), reference_attention(q, k, v), atol=1e-5, rtol=1e-5)


def test_key_lengths_mask_padding_like_varlen_flash():
    from wan.modules.attention import sdpa_attention
    q, k, v = (torch.randn(2, 11, 3, 8) for _ in range(3))
    k_lens = torch.tensor([11, 5])
    out = sdpa_attention(q, k, v, k_lens=k_lens, dtype=torch.float32, max_chunk_bytes=1)
    torch.testing.assert_close(out.double(), reference_attention(q, k, v, k_lens=k_lens), atol=1e-5, rtol=1e-5)


def test_full_key_lengths_need_no_mask():
    # The DiT always passes seq_lens equal to the padded length (batch of one).
    from wan.modules.attention import sdpa_attention
    q, k, v = (torch.randn(1, 9, 2, 8) for _ in range(3))
    a = sdpa_attention(q, k, v, k_lens=torch.tensor([9]), dtype=torch.float32)
    b = sdpa_attention(q, k, v, dtype=torch.float32)
    torch.testing.assert_close(a, b)


@pytest.mark.parametrize("chunk_bytes", [None, 1])
def test_causal_is_correct_when_queries_are_chunked(chunk_bytes):
    from wan.modules.attention import sdpa_attention
    q, k, v = (torch.randn(1, 13, 2, 8) for _ in range(3))
    out = sdpa_attention(q, k, v, causal=True, dtype=torch.float32, max_chunk_bytes=chunk_bytes)
    torch.testing.assert_close(out.double(), reference_attention(q, k, v, causal=True), atol=1e-5, rtol=1e-5)


def test_q_scale_and_softmax_scale():
    from wan.modules.attention import sdpa_attention
    q, k, v = (torch.randn(1, 6, 2, 8) for _ in range(3))
    out = sdpa_attention(q, k, v, q_scale=0.5, softmax_scale=0.3, dtype=torch.float32)
    torch.testing.assert_close(out.double(), reference_attention(q * 0.5, k, v, softmax_scale=0.3), atol=1e-5, rtol=1e-5)


def test_returns_input_dtype_like_flash_path():
    from wan.modules.attention import sdpa_attention
    q, k, v = (torch.randn(1, 5, 2, 8) for _ in range(3))
    assert sdpa_attention(q, k, v, dtype=torch.bfloat16).dtype == torch.float32


def test_rejects_sliding_window():
    from wan.modules.attention import sdpa_attention
    q = torch.randn(1, 4, 1, 8)
    with pytest.raises(NotImplementedError):
        sdpa_attention(q, q, q, window_size=(2, 2))


def test_attention_dispatches_to_sdpa_off_cuda():
    from wan.modules.attention import attention
    q, k, v = (torch.randn(1, 7, 2, 8) for _ in range(3))
    out = attention(q, k, v, k_lens=torch.tensor([4]), dtype=torch.float32)
    torch.testing.assert_close(out.double(), reference_attention(q, k, v, k_lens=torch.tensor([4])), atol=1e-5, rtol=1e-5)


def test_chunk_rows_follow_the_memory_budget():
    from wan.modules.attention import query_chunk_rows
    # 1 batch x 40 heads x 36k keys x 4 bytes = 5.76 MB per query row.
    rows = query_chunk_rows(batch=1, heads=40, k_len=36_000, max_chunk_bytes=1 << 30)
    assert rows == (1 << 30) // (40 * 36_000 * 4)
    assert query_chunk_rows(1, 40, 36_000, max_chunk_bytes=1) == 1


@requires_mps
def test_mps_bf16_matches_cpu_reference():
    from wan.modules.attention import attention
    q, k, v = (torch.randn(1, 300, 4, 64) for _ in range(3))
    out = attention(q.to("mps"), k.to("mps"), v.to("mps"), k_lens=torch.tensor([300]))
    ref = reference_attention(q.bfloat16().float(), k.bfloat16().float(), v.bfloat16().float())
    torch.testing.assert_close(out.float().cpu().double(), ref, atol=2e-2, rtol=2e-2)


def test_chunk_budget_env_is_validated_when_used_not_at_import(monkeypatch):
    import importlib
    import wan.modules.attention as A
    monkeypatch.setenv("STEADYDANCER_ATTN_CHUNK_MB", "lots")
    importlib.reload(A)  # importing must still work
    q = torch.randn(1, 4, 2, 8)
    with pytest.raises(ValueError, match="STEADYDANCER_ATTN_CHUNK_MB"):
        A.sdpa_attention(q, q, q)
    monkeypatch.delenv("STEADYDANCER_ATTN_CHUNK_MB")
    importlib.reload(A)
    assert A.default_max_chunk_bytes() == 2048 << 20
