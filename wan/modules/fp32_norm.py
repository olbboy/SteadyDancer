"""Normalisation layers that always compute in float32.

Upstream only ran under CUDA autocast, whose policy runs ``layer_norm`` and ``group_norm``
in float32 (casting bf16 weights up) and returns float32. CPU and MPS autocast have no such
rule and reject bf16 weights on float32 inputs. These drop-in subclasses make the CUDA
behaviour explicit so every backend computes the same thing. State-dict keys are unchanged.
"""
import torch.nn as nn
import torch.nn.functional as F

__all__ = ["FP32LayerNorm", "FP32GroupNorm"]


def _f32(t):
    return t.float() if t is not None else None


class FP32LayerNorm(nn.LayerNorm):

    def forward(self, x):
        return F.layer_norm(x.float(), self.normalized_shape, _f32(self.weight), _f32(self.bias), self.eps)


class FP32GroupNorm(nn.GroupNorm):

    def forward(self, x):
        return F.group_norm(x.float(), self.num_groups, _f32(self.weight), _f32(self.bias), self.eps)
