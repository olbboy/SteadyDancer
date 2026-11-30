# Copyright 2024-2025 The Alibaba Wan Team Authors. All rights reserved.
import os

import torch

try:
    import flash_attn_interface
    FLASH_ATTN_3_AVAILABLE = True
except ModuleNotFoundError:
    FLASH_ATTN_3_AVAILABLE = False

try:
    import flash_attn
    FLASH_ATTN_2_AVAILABLE = True
except ModuleNotFoundError:
    FLASH_ATTN_2_AVAILABLE = False

import warnings

__all__ = [
    'flash_attention',
    'sdpa_attention',
    'attention',
]


def flash_attention(
    q,
    k,
    v,
    q_lens=None,
    k_lens=None,
    dropout_p=0.,
    softmax_scale=None,
    q_scale=None,
    causal=False,
    window_size=(-1, -1),
    deterministic=False,
    dtype=torch.bfloat16,
    version=None,
):
    """
    q:              [B, Lq, Nq, C1].
    k:              [B, Lk, Nk, C1].
    v:              [B, Lk, Nk, C2]. Nq must be divisible by Nk.
    q_lens:         [B].
    k_lens:         [B].
    dropout_p:      float. Dropout probability.
    softmax_scale:  float. The scaling of QK^T before applying softmax.
    causal:         bool. Whether to apply causal attention mask.
    window_size:    (left right). If not (-1, -1), apply sliding window local attention.
    deterministic:  bool. If True, slightly slower and uses more memory.
    dtype:          torch.dtype. Apply when dtype of q/k/v is not float16/bfloat16.
    """
    half_dtypes = (torch.float16, torch.bfloat16)
    assert dtype in half_dtypes
    assert q.device.type == 'cuda' and q.size(-1) <= 256

    # params
    b, lq, lk, out_dtype = q.size(0), q.size(1), k.size(1), q.dtype

    def half(x):
        return x if x.dtype in half_dtypes else x.to(dtype)

    # preprocess query
    if q_lens is None:
        q = half(q.flatten(0, 1))
        q_lens = torch.tensor(
            [lq] * b, dtype=torch.int32).to(
                device=q.device, non_blocking=True)
    else:
        q = half(torch.cat([u[:v] for u, v in zip(q, q_lens)]))

    # preprocess key, value
    if k_lens is None:
        k = half(k.flatten(0, 1))
        v = half(v.flatten(0, 1))
        k_lens = torch.tensor(
            [lk] * b, dtype=torch.int32).to(
                device=k.device, non_blocking=True)
    else:
        k = half(torch.cat([u[:v] for u, v in zip(k, k_lens)]))
        v = half(torch.cat([u[:v] for u, v in zip(v, k_lens)]))

    q = q.to(v.dtype)
    k = k.to(v.dtype)

    if q_scale is not None:
        q = q * q_scale

    if version is not None and version == 3 and not FLASH_ATTN_3_AVAILABLE:
        warnings.warn(
            'Flash attention 3 is not available, use flash attention 2 instead.'
        )

    # apply attention
    if (version is None or version == 3) and FLASH_ATTN_3_AVAILABLE:
        # Note: dropout_p, window_size are not supported in FA3 now.
        x = flash_attn_interface.flash_attn_varlen_func(
            q=q,
            k=k,
            v=v,
            cu_seqlens_q=torch.cat([q_lens.new_zeros([1]), q_lens]).cumsum(
                0, dtype=torch.int32).to(q.device, non_blocking=True),
            cu_seqlens_k=torch.cat([k_lens.new_zeros([1]), k_lens]).cumsum(
                0, dtype=torch.int32).to(q.device, non_blocking=True),
            seqused_q=None,
            seqused_k=None,
            max_seqlen_q=lq,
            max_seqlen_k=lk,
            softmax_scale=softmax_scale,
            causal=causal,
            deterministic=deterministic)[0].unflatten(0, (b, lq))
    else:
        assert FLASH_ATTN_2_AVAILABLE
        x = flash_attn.flash_attn_varlen_func(
            q=q,
            k=k,
            v=v,
            cu_seqlens_q=torch.cat([q_lens.new_zeros([1]), q_lens]).cumsum(
                0, dtype=torch.int32).to(q.device, non_blocking=True),
            cu_seqlens_k=torch.cat([k_lens.new_zeros([1]), k_lens]).cumsum(
                0, dtype=torch.int32).to(q.device, non_blocking=True),
            max_seqlen_q=lq,
            max_seqlen_k=lk,
            dropout_p=dropout_p,
            softmax_scale=softmax_scale,
            causal=causal,
            window_size=window_size,
            deterministic=deterministic).unflatten(0, (b, lq))

    # output
    return x.type(out_dtype)


def query_chunk_rows(batch, heads, k_len, max_chunk_bytes):
    """How many query rows fit in ``max_chunk_bytes`` of float32 attention scores."""
    per_row = batch * heads * k_len * 4
    return max(1, int(max_chunk_bytes) // per_row)


# One chunk of scores is at most this large unless the caller says otherwise. Long video
# sequences (30k-55k tokens) would otherwise ask for a 40 x L x L score matrix in one go.
def default_max_chunk_bytes():
    """Score-matrix budget per query chunk; 2 GB was fastest on an M5 Pro (see plans/ spikes)."""
    raw = os.environ.get("STEADYDANCER_ATTN_CHUNK_MB", "2048")
    try:
        mb = int(raw)
    except ValueError:
        raise ValueError(f"STEADYDANCER_ATTN_CHUNK_MB must be a whole number of megabytes, got {raw!r}") from None
    if mb <= 0:
        raise ValueError(f"STEADYDANCER_ATTN_CHUNK_MB must be positive, got {mb}")
    return mb << 20


def sdpa_attention(
    q,
    k,
    v,
    q_lens=None,
    k_lens=None,
    dropout_p=0.,
    softmax_scale=None,
    q_scale=None,
    causal=False,
    window_size=(-1, -1),
    deterministic=False,
    dtype=torch.bfloat16,
    max_chunk_bytes=None,
):
    """Same contract as :func:`flash_attention`, built on ``scaled_dot_product_attention``.

    Inputs and output are ``[B, L, N, C]``. ``k_lens`` masks padded keys exactly like the
    varlen flash kernel. Queries are processed in chunks so peak memory stays bounded on
    backends without a fused long-sequence kernel (Apple GPUs). The result is returned in
    the dtype of ``q``, as the flash path does.
    """
    if tuple(window_size) != (-1, -1):
        raise NotImplementedError("sliding-window attention needs flash-attn")
    if q_lens is not None:
        raise NotImplementedError("query padding (q_lens) is not used by Wan and not supported")
    out_dtype = q.dtype

    if q_scale is not None:
        q = q * q_scale
    b, lq, n, _ = q.shape
    lk = k.shape[1]
    q = q.transpose(1, 2).to(dtype)
    k = k.transpose(1, 2).to(dtype)
    v = v.transpose(1, 2).to(dtype)

    key_mask = None
    if k_lens is not None:
        k_lens = torch.as_tensor(k_lens).to("cpu")
        if bool((k_lens < lk).any()):
            key_mask = (torch.arange(lk)[None, :] < k_lens[:, None]).to(q.device)
            key_mask = key_mask[:, None, None, :]  # [B, 1, 1, Lk]

    budget = default_max_chunk_bytes() if max_chunk_bytes is None else max_chunk_bytes
    rows = query_chunk_rows(b, n, lk, budget)
    out = torch.empty_like(q)
    for start in range(0, lq, rows):
        end = min(lq, start + rows)
        mask = key_mask
        if causal:
            causal_mask = (torch.arange(start, end)[:, None] >= torch.arange(lk)[None, :]).to(q.device)
            mask = causal_mask[None, None] if mask is None else (mask & causal_mask[None, None])
        out[:, :, start:end] = torch.nn.functional.scaled_dot_product_attention(
            q[:, :, start:end], k, v, attn_mask=mask, dropout_p=dropout_p, scale=softmax_scale)
    return out.transpose(1, 2).contiguous().to(out_dtype)


def attention(
    q,
    k,
    v,
    q_lens=None,
    k_lens=None,
    dropout_p=0.,
    softmax_scale=None,
    q_scale=None,
    causal=False,
    window_size=(-1, -1),
    deterministic=False,
    dtype=torch.bfloat16,
    fa_version=None,
):
    """Flash-attn on CUDA when it is installed, bounded-memory SDPA everywhere else."""
    kwargs = dict(q_lens=q_lens, k_lens=k_lens, dropout_p=dropout_p, softmax_scale=softmax_scale,
                  q_scale=q_scale, causal=causal, window_size=window_size,
                  deterministic=deterministic, dtype=dtype)
    if q.device.type == "cuda" and (FLASH_ATTN_2_AVAILABLE or FLASH_ATTN_3_AVAILABLE):
        return flash_attention(q, k, v, version=fa_version, **kwargs)
    return sdpa_attention(q, k, v, **kwargs)
