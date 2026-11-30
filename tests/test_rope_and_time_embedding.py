"""RoPE and timestep embedding without complex numbers or float64 on the GPU."""
import torch

from conftest import requires_mps


# ---- the original upstream formulation, kept verbatim as the oracle ----------
def original_rope_params(max_seq_len, dim, theta=10000):
    freqs = torch.outer(
        torch.arange(max_seq_len),
        1.0 / torch.pow(theta, torch.arange(0, dim, 2).to(torch.float64).div(dim)))
    return torch.polar(torch.ones_like(freqs), freqs)


def original_rope_apply(x, grid_sizes, freqs):
    n, c = x.size(2), x.size(3) // 2
    freqs = freqs.split([c - 2 * (c // 3), c // 3, c // 3], dim=1)
    output = []
    for i, (f, h, w) in enumerate(grid_sizes.tolist()):
        seq_len = f * h * w
        x_i = torch.view_as_complex(x[i, :seq_len].to(torch.float64).reshape(seq_len, n, -1, 2))
        freqs_i = torch.cat([
            freqs[0][:f].view(f, 1, 1, -1).expand(f, h, w, -1),
            freqs[1][:h].view(1, h, 1, -1).expand(f, h, w, -1),
            freqs[2][:w].view(1, 1, w, -1).expand(f, h, w, -1)
        ], dim=-1).reshape(seq_len, 1, -1)
        x_i = torch.view_as_real(x_i * freqs_i).flatten(2)
        x_i = torch.cat([x_i, x[i, seq_len:]])
        output.append(x_i)
    return torch.stack(output)


def original_freqs(d):
    return torch.cat([
        original_rope_params(1024, d - 4 * (d // 6)),
        original_rope_params(1024, 2 * (d // 6)),
        original_rope_params(1024, 2 * (d // 6)),
    ], dim=1)


def original_sinusoidal(dim, position):
    half = dim // 2
    position = position.type(torch.float64)
    sinusoid = torch.outer(position, torch.pow(10000, -torch.arange(half).to(position).div(half)))
    return torch.cat([torch.cos(sinusoid), torch.sin(sinusoid)], dim=1)
# -----------------------------------------------------------------------------


def _inputs(d=24, grid=(3, 4, 5), pad=7):
    f, h, w = grid
    seq = f * h * w
    x = torch.randn(2, seq + pad, 3, d)
    grid_sizes = torch.tensor([grid, (2, 4, 5)])
    return x, grid_sizes


def test_rope_matches_complex_float64_original_on_cpu():
    from wan.modules.model_dancer import rope_apply, rope_params_table, rope_tables
    d = 24
    x, grid_sizes = _inputs(d)
    expected = original_rope_apply(x, grid_sizes, original_freqs(d))
    tables = rope_tables(rope_params_table(d), grid_sizes, torch.device("cpu"))
    got = rope_apply(x, grid_sizes, tables)
    assert got.dtype == torch.float64
    torch.testing.assert_close(got, expected, atol=1e-12, rtol=1e-12)


def test_rope_table_is_real_and_lives_on_cpu_in_float64():
    from wan.modules.model_dancer import rope_params_table
    t = rope_params_table(128)
    assert t.dtype == torch.float64 and t.device.type == "cpu"
    assert t.shape == (1024, 64)


def test_rope_table_ignores_an_ambient_meta_device():
    # The DiT is built under torch.device("meta") for streaming loads; the
    # table is not a parameter and must still hold real numbers.
    from wan.modules.model_dancer import rope_params_table
    with torch.device("meta"):
        t = rope_params_table(128)
    assert t.device.type == "cpu"


@requires_mps
def test_rope_on_mps_matches_float64_original():
    from wan.modules.model_dancer import rope_apply, rope_params_table, rope_tables
    d = 128
    x, grid_sizes = _inputs(d, grid=(2, 6, 8), pad=3)
    expected = original_rope_apply(x, grid_sizes, original_freqs(d))
    tables = rope_tables(rope_params_table(d), grid_sizes, torch.device("mps"))
    got = rope_apply(x.to("mps"), grid_sizes, tables)
    assert got.dtype == torch.float32
    torch.testing.assert_close(got.cpu().double(), expected, atol=1e-5, rtol=1e-5)


def test_sinusoidal_embedding_matches_original():
    from wan.modules.model_dancer import sinusoidal_embedding_1d
    t = torch.tensor([999.0, 500.0, 0.0])
    torch.testing.assert_close(sinusoidal_embedding_1d(256, t).double(), original_sinusoidal(256, t), atol=1e-6, rtol=1e-6)


@requires_mps
def test_sinusoidal_embedding_accepts_mps_positions():
    from wan.modules.model_dancer import sinusoidal_embedding_1d
    t = torch.tensor([999.0, 3.5], device="mps")
    out = sinusoidal_embedding_1d(256, t)
    assert out.device.type == "mps" and out.dtype == torch.float32
    torch.testing.assert_close(out.cpu().double(), original_sinusoidal(256, t.cpu()), atol=1e-6, rtol=1e-6)
