"""Weight-only int8 storage for the DiT's large linear layers.

The 14B transformer is 32.8 GB in bf16, which leaves almost nothing of a 48 GB Mac for the
VAE, activations and macOS. Storing the attention and feed-forward weights as int8 with one
float scale per output row halves that, and each layer is expanded back to the activation
dtype just before its matrix multiply, so the arithmetic itself is unchanged.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ["Int8Linear", "quantize_rows"]


def quantize_rows(weight):
    """Symmetric per-output-row int8: returns ``(int8 weight, float32 scale)``."""
    w = weight.float()
    scale = w.abs().amax(dim=1).clamp(min=1e-12) / 127.0
    q = torch.round(w / scale[:, None]).clamp_(-127, 127).to(torch.int8)
    return q, scale


class Int8Linear(nn.Module):

    def __init__(self, in_features, out_features, bias=True, device=None):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.register_buffer(
            "weight_int8", torch.empty(out_features, in_features, dtype=torch.int8, device=device))
        self.register_buffer("scale", torch.empty(out_features, dtype=torch.float32, device=device))
        if bias:
            self.bias = nn.Parameter(torch.empty(out_features, device=device), requires_grad=False)
        else:
            self.register_parameter("bias", None)

    @classmethod
    def from_linear(cls, linear):
        q = cls(linear.in_features, linear.out_features, linear.bias is not None,
                device=linear.weight.device)
        q.set_weight(linear.weight.detach())
        if linear.bias is not None:
            q.bias = nn.Parameter(linear.bias.detach().clone(), requires_grad=False)
        return q

    def set_weight(self, weight):
        q, scale = quantize_rows(weight)
        self.weight_int8 = q
        self.scale = scale

    def forward(self, x):
        dtype = torch.get_autocast_dtype(x.device.type) if torch.is_autocast_enabled(x.device.type) else x.dtype
        # expand in float32 so the scale is not rounded to bf16 before it is applied
        w = (self.weight_int8.float() * self.scale[:, None]).to(dtype)
        b = self.bias.to(dtype) if self.bias is not None else None
        return F.linear(x.to(dtype), w, b)

    def extra_repr(self):
        return f"in_features={self.in_features}, out_features={self.out_features}, bias={self.bias is not None}"
