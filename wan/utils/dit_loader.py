"""Load the SteadyDancer DiT one tensor at a time.

The released checkpoint is 65.6 GB of float32 shards. ``WanModel.from_pretrained`` reads it
whole and converts afterwards, which needs more memory than a 48 GB Mac has. This loader
builds the model on the meta device, then streams each tensor from disk, merges any LoRA
delta in float32, casts (or quantizes) it, and places it straight on the target device, so
peak memory is the finished model plus one tensor.
"""
import json
import os
from dataclasses import dataclass, field

import torch
import torch.nn as nn
from safetensors import safe_open

from ..modules.model_dancer import WanModel
from ..modules.quant import Int8Linear

__all__ = ["load_dancer_dit", "LoadReport", "QUANTIZED_LINEARS"]

# Linear layers inside each transformer block; they hold ~98% of the parameters.
QUANTIZED_LINEARS = (
    "self_attn.q", "self_attn.k", "self_attn.v", "self_attn.o",
    "cross_attn.q", "cross_attn.k", "cross_attn.v", "cross_attn.o",
    "cross_attn.k_img", "cross_attn.v_img",
    "ffn.0", "ffn.2",
)

_LORA_PAIRS = ((".lora_down.weight", ".lora_up.weight"), (".lora_A.weight", ".lora_B.weight"))
_LORA_PREFIXES = ("diffusion_model.", "model.diffusion_model.", "transformer.")


@dataclass
class LoadReport:
    lora_applied: int = 0
    lora_unmatched: list = field(default_factory=list)
    unexpected: list = field(default_factory=list)


def _strip_prefix(key):
    for prefix in _LORA_PREFIXES:
        if key.startswith(prefix):
            return key[len(prefix):], prefix
    return key, ""


class _LoraDeltas:
    """Collects LoRA / diff tensors keyed by the model parameter they modify.

    Tensors are kept in the dtype they have in the file (usually bf16) and only expanded to
    float32 one parameter at a time, while that parameter is being merged.
    """

    def __init__(self, loras):
        self._items = {}      # param name -> [("lowrank", up, down, factor) | ("diff", tensor, scale)]
        self._origin = {}     # param name -> original base key in the LoRA file
        self._files = {}      # param name -> LoRA files that touch it
        self._paths = []
        for path, scale in loras:
            self._paths.append(path)
            self._add_file(path, float(scale))
        self._used = set()

    def _add(self, param, origin, path, entry):
        self._items.setdefault(param, []).append(entry)
        self._origin.setdefault(param, origin)
        self._files.setdefault(param, set()).add(path)

    def _add_file(self, path, scale):
        with safe_open(path, framework="pt", device="cpu") as f:
            tensors = {k: f.get_tensor(k) for k in f.keys()}
        bases = {}
        for key in tensors:
            for down_sfx, up_sfx in _LORA_PAIRS:
                if key.endswith(down_sfx):
                    bases[key[: -len(down_sfx)]] = (down_sfx, up_sfx)
        for base, (down_sfx, up_sfx) in bases.items():
            down = tensors[base + down_sfx]
            up = tensors[base + up_sfx]
            alpha = tensors.get(base + ".alpha")
            rank = down.shape[0]
            factor = scale * (float(alpha) / rank if alpha is not None else 1.0)
            name, _ = _strip_prefix(base)
            self._add(name + ".weight", base, path, ("lowrank", up, down, factor))
        for key, t in tensors.items():
            for suffix, leaf in ((".diff", ".weight"), (".diff_b", ".bias")):
                if key.endswith(suffix):
                    base = key[: -len(suffix)]
                    name, _ = _strip_prefix(base)
                    self._add(name + leaf, base, path, ("diff", t, scale))

    @staticmethod
    def _delta(entry):
        if entry[0] == "lowrank":
            _, up, down, factor = entry
            return factor * (up.float().flatten(1) @ down.float().flatten(1))
        _, t, scale = entry
        return scale * t.float()

    def check_matches(self, model_names):
        """Fail before streaming 60+ GB if a LoRA file targets none of this model's weights."""
        for path in self._paths:
            if not any(path in files and name in model_names for name, files in self._files.items()):
                sample = sorted(o for n, o in self._origin.items() if path in self._files[n])[:3]
                raise ValueError(
                    f"LoRA {path} matched no weight of this model (its keys look like {sample}); "
                    "it was probably made for a different architecture")

    def apply(self, name, tensor):
        entries = self._items.get(name)
        if not entries:
            return tensor
        out = tensor.float()
        for entry in entries:
            delta = self._delta(entry)
            if delta.shape != out.shape:
                if delta.numel() != out.numel():
                    raise ValueError(
                        f"LoRA entry {self._origin[name]} does not fit {name}: "
                        f"{tuple(delta.shape)} vs {tuple(out.shape)}")
                delta = delta.reshape(out.shape)
            out = out + delta
        self._used.add(name)
        return out

    def report(self, report, model_names):
        report.lora_applied = len(self._used)
        unmatched = {self._origin[n] for n in self._items if n not in model_names}
        report.lora_unmatched = sorted(unmatched)


def _shard_files(checkpoint_dir):
    index = os.path.join(checkpoint_dir, "diffusion_pytorch_model.safetensors.index.json")
    if os.path.exists(index):
        with open(index) as f:
            weight_map = json.load(f)["weight_map"]
        return [os.path.join(checkpoint_dir, name) for name in sorted(set(weight_map.values()))]
    single = os.path.join(checkpoint_dir, "diffusion_pytorch_model.safetensors")
    if os.path.exists(single):
        return [single]
    raise FileNotFoundError(f"no diffusion_pytorch_model safetensors in {checkpoint_dir}")


def _model_config(checkpoint_dir):
    with open(os.path.join(checkpoint_dir, "config.json")) as f:
        cfg = json.load(f)
    return {k: v for k, v in cfg.items() if not k.startswith("_")}


def _swap_in_int8_linears(model):
    for block in model.blocks:
        for path in QUANTIZED_LINEARS:
            parent_path, leaf = path.rsplit(".", 1)
            parent = block.get_submodule(parent_path)
            lin = getattr(parent, leaf)
            setattr(parent, leaf, Int8Linear(lin.in_features, lin.out_features,
                                             lin.bias is not None, device="meta"))


def _place(model, name, tensor, device, dtype):
    module_path, leaf = name.rsplit(".", 1)
    module = model.get_submodule(module_path)
    if isinstance(module, Int8Linear) and leaf == "weight":
        module.set_weight(tensor.to(device, torch.float32))
        return
    if tensor.is_floating_point():
        tensor = tensor.to(device=device, dtype=dtype)
    else:
        tensor = tensor.to(device)
    if leaf in module._parameters:
        module._parameters[leaf] = nn.Parameter(tensor, requires_grad=False)
    elif leaf in module._buffers:
        module._buffers[leaf] = tensor
    else:
        raise KeyError(name)


def load_dancer_dit(checkpoint_dir, device="cpu", dtype=torch.bfloat16, quantize=None,
                    loras=(), return_report=False):
    """Build SteadyDancer's ``WanModel`` from ``checkpoint_dir`` directly on ``device``.

    ``quantize``: ``None`` or ``"int8"`` (weight-only, block linears).
    ``loras``: sequence of ``(path, scale)``; merged into the float32 weights before casting.
    """
    if quantize not in (None, "int8"):
        raise ValueError(f"unknown quantize mode {quantize!r}")
    device = torch.device(device)
    with torch.device("meta"):
        model = WanModel(**_model_config(checkpoint_dir))
    if quantize == "int8":
        _swap_in_int8_linears(model)

    expected = {}
    for name, module in model.named_modules():
        if isinstance(module, Int8Linear):
            expected[f"{name}.weight"] = True
            if module.bias is not None:
                expected[f"{name}.bias"] = True
        else:
            for leaf, _ in list(module.named_parameters(recurse=False)) + list(module.named_buffers(recurse=False)):
                expected[f"{name}.{leaf}" if name else leaf] = True

    deltas = _LoraDeltas(loras)
    deltas.check_matches(expected)
    report = LoadReport()
    seen = set()
    with torch.no_grad():
        for shard in _shard_files(checkpoint_dir):
            with safe_open(shard, framework="pt", device="cpu") as f:
                for name in f.keys():
                    if name not in expected:
                        report.unexpected.append(name)
                        continue
                    tensor = deltas.apply(name, f.get_tensor(name))
                    _place(model, name, tensor, device, dtype)
                    seen.add(name)
                    del tensor
    missing = sorted(set(expected) - seen)
    if missing:
        raise RuntimeError(f"checkpoint {checkpoint_dir} is missing {len(missing)} weights, e.g. {missing[:5]}")
    deltas.report(report, set(expected))
    model.eval().requires_grad_(False)
    return (model, report) if return_report else model
