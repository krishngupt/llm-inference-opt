"""Normalization ops with an optional hand-written Triton path.

`fused_add_rmsnorm(x, residual, w)` returns (x + residual, rmsnorm(x + residual) * w).
In eager PyTorch that is ~6 separate kernels (add, pow, mean, rsqrt, mul, mul), each
reading and writing the full activation from memory. The Triton kernel does it in
one pass, which matters because these ops are purely memory-bound.
"""
import torch

from infopt.kernels.triton_rmsnorm import HAS_TRITON, triton_fused_add_rmsnorm, triton_rmsnorm


def rmsnorm_ref(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    return weight * xf.to(x.dtype)


def fused_add_rmsnorm_ref(x, residual, weight, eps):
    h = x + residual
    return h, rmsnorm_ref(h, weight, eps)


def _triton_ok(x: torch.Tensor) -> bool:
    return HAS_TRITON and x.is_cuda


def rmsnorm(x, weight, eps, use_triton: bool = False):
    if use_triton and _triton_ok(x):
        return triton_rmsnorm(x, weight, eps)
    return rmsnorm_ref(x, weight, eps)


def fused_add_rmsnorm(x, residual, weight, eps, use_triton: bool = False):
    if use_triton and _triton_ok(x):
        return triton_fused_add_rmsnorm(x, residual, weight, eps)
    return fused_add_rmsnorm_ref(x, residual, weight, eps)
