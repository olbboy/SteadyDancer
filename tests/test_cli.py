"""CLI glue in generate_dancer.py."""
import types

import pytest
import torch


def _gd():
    import generate_dancer
    return generate_dancer


def test_fast_preset_fills_only_unset_options():
    gd = _gd()
    a = types.SimpleNamespace(fast=True, lora=[], sample_solver=None, sample_steps=None,
                              sample_shift=None, sample_guide_scale=None)
    gd._apply_fast_preset(a)
    assert a.sample_solver == "distill" and a.sample_steps == 4 and a.sample_guide_scale == 1.0
    assert a.lora and a.lora[0].startswith("hf://Kijai/WanVideo_comfy@")
    b = types.SimpleNamespace(fast=True, lora=["mine.safetensors"], sample_solver="unipc", sample_steps=6,
                              sample_shift=8.0, sample_guide_scale=1.0)
    gd._apply_fast_preset(b)
    assert (b.lora, b.sample_solver, b.sample_steps, b.sample_shift) == (["mine.safetensors"], "unipc", 6, 8.0)


def test_lora_spec_parsing(tmp_path):
    gd = _gd()
    f = tmp_path / "x.safetensors"
    f.write_bytes(b"0")
    assert gd._resolve_lora(str(f)) == (str(f), 1.0)
    assert gd._resolve_lora(f"{f}:0.7") == (str(f), 0.7)
    with pytest.raises(FileNotFoundError):
        gd._resolve_lora(str(tmp_path / "missing.safetensors"))


def test_quant_choice():
    gd = _gd()
    assert gd._pick_dit_quant("none", torch.device("mps")) is None
    assert gd._pick_dit_quant("int8", torch.device("cpu")) == "int8"
    assert gd._pick_dit_quant("auto", torch.device("cpu")) is None
    if torch.backends.mps.is_available():
        expect = "int8" if torch.mps.recommended_max_memory() < 41 * 2**30 else None
        assert gd._pick_dit_quant("auto", torch.device("mps")) == expect


# ---- review findings: LoRA specs are user input and must be validated
def test_fast_preset_pins_the_lora_revision():
    gd = _gd()
    a = types.SimpleNamespace(fast=True, lora=[], sample_solver=None, sample_steps=None,
                              sample_shift=None, sample_guide_scale=None)
    gd._apply_fast_preset(a)
    repo, rev, filename, _ = gd._parse_hf_spec(a.lora[0])
    assert repo == "Kijai/WanVideo_comfy" and len(rev) == 40 and filename.endswith(".safetensors")


@pytest.mark.parametrize("bad", ["nan", "inf", "-inf"])
def test_lora_strength_must_be_finite(tmp_path, bad):
    gd = _gd()
    f = tmp_path / "x.safetensors"
    f.write_bytes(b"0")
    with pytest.raises(ValueError, match="finite"):
        gd._resolve_lora(f"{f}:{bad}")


@pytest.mark.parametrize("spec", ["hf://org/file.safetensors", "hf://org/repo/../x.safetensors",
                                  "hf://org/repo/", "hf://org/repo/a/./b.safetensors"])
def test_bad_hf_specs_are_rejected_with_the_expected_form(spec):
    gd = _gd()
    with pytest.raises(ValueError, match="hf://owner/repo"):
        gd._resolve_lora(spec)


def test_hf_spec_with_revision_and_strength(monkeypatch, tmp_path):
    gd = _gd()
    got = {}
    local = tmp_path / "l.safetensors"
    local.write_bytes(b"0")

    def fake_download(repo_id, filename, revision=None):
        got.update(repo_id=repo_id, filename=filename, revision=revision)
        return str(local)

    import huggingface_hub
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake_download)
    assert gd._resolve_lora("hf://org/repo@abc123/dir/l.safetensors:0.5") == (str(local), 0.5)
    assert got == dict(repo_id="org/repo", filename="dir/l.safetensors", revision="abc123")


# ---- fast mode is the default on Apple silicon (owner's decision, 2026-11-30)
def _ns(**kw):
    base = dict(fast=None, lora=[], sample_solver=None, sample_steps=None, sample_shift=None,
                sample_guide_scale=None)
    base.update(kw)
    return types.SimpleNamespace(**base)


def test_fast_is_default_on_mps_single_process():
    assert _gd()._resolve_fast(_ns(), "mps", 1) is True


def test_cuda_and_multi_process_keep_the_upstream_sampler():
    gd = _gd()
    assert gd._resolve_fast(_ns(), "cuda", 1) is False
    assert gd._resolve_fast(_ns(), "cpu", 1) is False
    assert gd._resolve_fast(_ns(), "mps", 2) is False


@pytest.mark.parametrize("override", [dict(sample_guide_scale=5.0), dict(sample_steps=40),
                                      dict(sample_solver="unipc"), dict(lora=["mine.safetensors"])])
def test_explicit_sampling_choices_turn_the_automatic_fast_mode_off(override):
    assert _gd()._resolve_fast(_ns(**override), "mps", 1) is False


def test_explicit_flags_always_win():
    gd = _gd()
    assert gd._resolve_fast(_ns(fast=True), "cuda", 1) is True
    assert gd._resolve_fast(_ns(fast=False), "mps", 1) is False


def test_cli_accepts_fast_and_no_fast():
    gd = _gd()
    parser = gd._build_parser()
    assert parser.parse_args(["--fast"]).fast is True
    assert parser.parse_args(["--no-fast"]).fast is False
    assert parser.parse_args([]).fast is None
