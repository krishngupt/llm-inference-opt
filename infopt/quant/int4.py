"""INT4 weight-only quantization with a layout designed for a fused Triton decode kernel.

Scheme: symmetric, group-wise along the input dim K (one fp16 scale per GROUP weights),
q = round(w / s) clamped to [-8, 7], stored as q + 8 in an unsigned nibble.

Packing layout (the key design choice):
    packed[k, n] = (q[n, k] + 8) | (q[n, k + K/2] + 8) << 4     shape [K/2, N], uint8
i.e. byte k holds weight k in its low nibble and weight k + K/2 in its high nibble.
The kernel can then compute x[:, :K/2] @ W_lo + x[:, K/2:] @ W_hi with two plain tile
loads and no nibble interleaving, which Triton handles poorly. Storing it [K/2, N] (N
contiguous) makes each warp's loads coalesced along the output dimension.
Scales are stored [K/GROUP, N] for the same reason.

Memory: 0.5 byte per weight + 2 bytes per GROUP weights (0.56 B/weight at GROUP=32),
vs 2 B/weight for fp16 -> ~3.6x fewer bytes to stream per decode step.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from infopt.kernels.triton_int4 import HAS_TRITON  # also registers torch.ops.infopt.int4_matmul

DEFAULT_GROUP = 32


def quantize_int4(w: torch.Tensor, group: int = DEFAULT_GROUP) -> tuple[torch.Tensor, torch.Tensor]:
    """w: [N, K] float -> (packed [K/2, N] uint8, scales [K/group, N] fp16)."""
    N, K = w.shape
    if K % 2 or K % group:
        raise ValueError(f"K={K} must be even and divisible by group={group}")
    wg = w.float().reshape(N, K // group, group)
    scale = (wg.abs().amax(-1, keepdim=True) / 7.0).clamp(min=1e-8)
    scale = scale.half().float()  # quantize against the fp16 scale the kernel will actually use
    q = (torch.round(wg / scale).clamp(-8, 7) + 8).to(torch.int16).reshape(N, K)
    lo, hi = q[:, : K // 2], q[:, K // 2:]
    packed = (lo | (hi << 4)).to(torch.uint8).t().contiguous()
    scales = scale.squeeze(-1).half().t().contiguous()
    return packed, scales


def dequantize_int4(packed: torch.Tensor, scales: torch.Tensor, group: int, dtype=torch.float32) -> torch.Tensor:
    """Inverse of quantize_int4: returns W' [N, K]."""
    p = packed.t().to(torch.int16)
    q = torch.cat([(p & 0xF) - 8, (p >> 4) - 8], dim=1).float()
    s = scales.t().float().repeat_interleave(group, dim=1)
    return (q * s).to(dtype)


def int4_linear_ref(x: torch.Tensor, packed, scales, group: int) -> torch.Tensor:
    """Reference path: dequantize the whole matrix, then a dense matmul."""
    return F.linear(x, dequantize_int4(packed, scales, group, x.dtype))


class Int4Linear(nn.Module):
    # Up to this many rows (batch * tokens) use the fused GEMV kernel. Above it the matmul is
    # compute-bound (prefill), so dequantize once and let cuBLAS run a dense GEMM.
    FUSED_MAX_M = 64

    def __init__(self, packed, scales, bias, group: int, in_features: int, out_features: int):
        super().__init__()
        self.register_buffer("packed", packed)
        self.register_buffer("scales", scales)
        self.bias = None if bias is None else nn.Parameter(bias, requires_grad=False)
        self.group, self.in_features, self.out_features = group, in_features, out_features
        self.use_triton = True

    @classmethod
    def from_linear(cls, lin: nn.Linear, group: int = DEFAULT_GROUP) -> "Int4Linear":
        packed, scales = quantize_int4(lin.weight.detach(), group)
        bias = None if lin.bias is None else lin.bias.detach().clone()
        return cls(packed, scales, bias, group, lin.in_features, lin.out_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shape = x.shape
        x2 = x.reshape(-1, shape[-1])
        if self.use_triton and HAS_TRITON and x2.is_cuda and x2.shape[0] <= self.FUSED_MAX_M:
            y = torch.ops.infopt.int4_matmul(x2, self.packed, self.scales, self.group)
        else:
            y = int4_linear_ref(x2, self.packed, self.scales, self.group)
        if self.bias is not None:
            y = y + self.bias
        return y.reshape(*shape[:-1], self.out_features)

    def extra_repr(self):
        return f"in={self.in_features}, out={self.out_features}, group={self.group}"


def quantize_model_int4(model: nn.Module, group: int = DEFAULT_GROUP) -> nn.Module:
    """Replace every nn.Linear (including lm_head) with Int4Linear, in place.

    A tied lm_head gets its own int4 copy; the embedding table stays in fp16 because a
    decode step only gathers B rows of it.
    """
    for name, mod in list(model.named_modules()):
        for child_name, child in list(mod.named_children()):
            if isinstance(child, nn.Linear):
                setattr(mod, child_name, Int4Linear.from_linear(child, group))
    return model


def weight_bytes(model: nn.Module) -> int:
    """Bytes of weights streamed per decode step (excludes the gathered embedding table)."""
    emb = model.model.embed_tokens.weight
    skip = {id(emb), id(model.rope.cos), id(model.rope.sin)}
    seen, total = set(), 0
    for t in list(model.parameters()) + list(model.buffers()):
        if id(t) in skip or id(t) in seen:
            continue
        seen.add(id(t))
        total += t.numel() * t.element_size()
    if getattr(model.lm_head, "weight", None) is emb:  # tied, unquantized lm_head streams the full table
        total += emb.numel() * emb.element_size()
    return total
