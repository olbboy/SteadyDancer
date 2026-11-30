"""Streaming DiT loader: fp32 shards -> bf16 on device, LoRA merge, optional int8 weights."""
import os

import pytest
import torch
from safetensors.torch import save_file

from conftest import requires_mps
from test_model_dancer_equivalence import TINY, tiny_inputs


@pytest.fixture()
def tiny_ckpt(tmp_path):
    from wan.modules.model_dancer import WanModel
    torch.manual_seed(5)
    model = WanModel(**TINY).eval()
    torch.nn.init.normal_(model.head.head.weight, std=0.02)
    model.save_pretrained(tmp_path, max_shard_size="200KB", safe_serialization=True)
    assert os.path.exists(tmp_path / "diffusion_pytorch_model.safetensors.index.json")
    return tmp_path, model


def test_loads_sharded_fp32_into_bf16(tiny_ckpt):
    from wan.utils.dit_loader import load_dancer_dit
    path, ref = tiny_ckpt
    model = load_dancer_dit(path, device="cpu", dtype=torch.bfloat16)
    sd = model.state_dict()
    for name, p in ref.state_dict().items():
        assert sd[name].dtype == torch.bfloat16, name
        torch.testing.assert_close(sd[name], p.to(torch.bfloat16), atol=0, rtol=0)
    assert not any(p.is_meta for p in model.parameters())
    assert not model.training and not any(p.requires_grad for p in model.parameters())


def test_reports_missing_weights(tiny_ckpt, tmp_path_factory):
    from wan.utils.dit_loader import load_dancer_dit
    path, ref = tiny_ckpt
    other = tmp_path_factory.mktemp("partial")
    sd = {k: v for k, v in ref.state_dict().items() if not k.startswith("head.")}
    save_file(sd, str(other / "diffusion_pytorch_model.safetensors"))
    (other / "config.json").write_text((path / "config.json").read_text())
    with pytest.raises(RuntimeError, match="head.head.weight"):
        load_dancer_dit(other, device="cpu")


def _write_lora(path, ref, rank=4, alpha=None):
    g = torch.Generator().manual_seed(9)
    q = ref.blocks[0].self_attn.q
    down = torch.randn(rank, q.in_features, generator=g) * 0.1
    up = torch.randn(q.out_features, rank, generator=g) * 0.1
    tensors = {
        "diffusion_model.blocks.0.self_attn.q.lora_down.weight": down.to(torch.bfloat16),
        "diffusion_model.blocks.0.self_attn.q.lora_up.weight": up.to(torch.bfloat16),
        "diffusion_model.blocks.0.self_attn.q.diff_b": torch.full((q.out_features,), 0.5),
        "diffusion_model.blocks.0.norm3.diff": torch.full_like(ref.blocks[0].norm3.weight, 0.25),
        "diffusion_model.not_in_model.lora_down.weight": torch.zeros(rank, 3),
        "diffusion_model.not_in_model.lora_up.weight": torch.zeros(3, rank),
    }
    if alpha is not None:
        tensors["diffusion_model.blocks.0.self_attn.q.alpha"] = torch.tensor(float(alpha))
    save_file(tensors, str(path))
    return down.to(torch.bfloat16).float(), up.to(torch.bfloat16).float()


@pytest.mark.parametrize("alpha", [None, 2])
def test_lora_merge_matches_formula(tiny_ckpt, tmp_path, alpha):
    from wan.utils.dit_loader import load_dancer_dit
    path, ref = tiny_ckpt
    lora = tmp_path / "lora.safetensors"
    down, up = _write_lora(lora, ref, rank=4, alpha=alpha)
    model, report = load_dancer_dit(path, device="cpu", dtype=torch.float32,
                                    loras=[(str(lora), 0.8)], return_report=True)
    factor = 0.8 * ((alpha / 4) if alpha is not None else 1.0)
    q_ref = ref.blocks[0].self_attn.q
    torch.testing.assert_close(model.blocks[0].self_attn.q.weight, q_ref.weight + factor * (up @ down), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(model.blocks[0].self_attn.q.bias, q_ref.bias + 0.8 * 0.5, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(model.blocks[0].norm3.weight, ref.blocks[0].norm3.weight + 0.8 * 0.25)
    assert report.lora_applied == 3
    assert report.lora_unmatched == ["diffusion_model.not_in_model"]


def test_lora_with_wrong_shape_is_rejected(tiny_ckpt, tmp_path):
    from wan.utils.dit_loader import load_dancer_dit
    path, _ = tiny_ckpt
    lora = tmp_path / "bad.safetensors"
    save_file({"diffusion_model.head.head.diff_b": torch.zeros(7)}, str(lora))
    with pytest.raises(ValueError, match="head.head.bias"):
        load_dancer_dit(path, device="cpu", loras=[(str(lora), 1.0)])


def test_int8_weights_keep_outputs_close(tiny_ckpt):
    from wan.utils.dit_loader import load_dancer_dit
    from wan.modules.quant import Int8Linear
    path, _ = tiny_ckpt
    full = load_dancer_dit(path, device="cpu", dtype=torch.float32)
    q8 = load_dancer_dit(path, device="cpu", dtype=torch.float32, quantize="int8")
    n_int8 = sum(isinstance(m, Int8Linear) for m in q8.modules())
    assert n_int8 == 2 * (4 + 6 + 2)  # per block: self q,k,v,o; cross q,k,v,o,k_img,v_img; ffn x2
    with torch.no_grad():
        a = full(**tiny_inputs())[0]
        b = q8(**tiny_inputs())[0]
    assert ((a - b).norm() / a.norm()).item() < 2e-2


def test_int8_linear_round_trip():
    from wan.modules.quant import Int8Linear
    lin = torch.nn.Linear(64, 32)
    q = Int8Linear.from_linear(lin)
    assert q.weight_int8.dtype == torch.int8 and q.weight_int8.shape == (32, 64)
    x = torch.randn(5, 64)
    rel = ((q(x) - lin(x)).norm() / lin(x).norm()).item()
    assert rel < 1e-2


@requires_mps
def test_loads_straight_onto_mps(tiny_ckpt):
    from wan.utils.dit_loader import load_dancer_dit
    path, _ = tiny_ckpt
    model = load_dancer_dit(path, device="mps", dtype=torch.bfloat16, quantize="int8")
    assert all(t.device.type == "mps" for t in model.state_dict().values())


# ---- review findings
def test_lora_that_matches_no_weight_is_an_error(tiny_ckpt, tmp_path):
    # a LoRA for another architecture would otherwise be skipped silently, and --fast would then
    # run 4 steps on undistilled weights and produce noise
    from wan.utils.dit_loader import load_dancer_dit
    path, _ = tiny_ckpt
    lora = tmp_path / "foreign.safetensors"
    save_file({"unet.down.0.lora_down.weight": torch.zeros(2, 3),
               "unet.down.0.lora_up.weight": torch.zeros(3, 2)}, str(lora))
    with pytest.raises(ValueError, match="foreign.safetensors.*matched no weight"):
        load_dancer_dit(path, device="cpu", loras=[(str(lora), 1.0)])


def test_lora_tensors_are_held_in_their_file_dtype(tiny_ckpt, tmp_path):
    # fp32 copies of a rank-64 14B LoRA cost ~3 GB of unified memory for no benefit
    from wan.utils.dit_loader import _LoraDeltas
    _, ref = tiny_ckpt
    lora = tmp_path / "lora.safetensors"
    _write_lora(lora, ref)
    deltas = _LoraDeltas([(str(lora), 1.0)])
    held = [t for entries in deltas._items.values() for e in entries for t in e[1:] if torch.is_tensor(t)]
    assert held and all(t.dtype != torch.float32 or t.numel() < 1000 for t in held)
    assert any(t.dtype == torch.bfloat16 for t in held)
