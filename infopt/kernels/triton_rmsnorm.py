"""Triton kernels: RMSNorm and fused residual-add + RMSNorm.

One program instance handles one row (one token's hidden vector). The whole row
fits in registers/SRAM for typical hidden sizes (<= 8192), so each element is read
from global memory once and written once. Statistics are accumulated in fp32.

Requires an NVIDIA (or ROCm) GPU. On machines without Triton, HAS_TRITON is False
and callers fall back to the PyTorch reference.
"""
import torch

try:
    import triton
    import triton.language as tl

    HAS_TRITON = torch.cuda.is_available()
except ImportError:  # e.g. macOS
    HAS_TRITON = False


if HAS_TRITON:

    @triton.jit
    def _fused_add_rmsnorm_kernel(
        X, R, W, H_OUT, Y_OUT,
        stride_row, N, eps,
        HAS_RESIDUAL: tl.constexpr, BLOCK: tl.constexpr,
    ):
        row = tl.program_id(0)
        cols = tl.arange(0, BLOCK)
        mask = cols < N
        offs = row * stride_row + cols

        x = tl.load(X + offs, mask=mask, other=0.0).to(tl.float32)
        if HAS_RESIDUAL:
            x += tl.load(R + offs, mask=mask, other=0.0).to(tl.float32)
            tl.store(H_OUT + offs, x.to(H_OUT.dtype.element_ty), mask=mask)

        var = tl.sum(x * x, axis=0) / N
        rstd = 1.0 / tl.sqrt(var + eps)
        w = tl.load(W + cols, mask=mask, other=0.0).to(tl.float32)
        # Match the reference rounding: normalize in fp32, cast to input dtype, then scale.
        y = (x * rstd).to(Y_OUT.dtype.element_ty).to(tl.float32) * w
        tl.store(Y_OUT + offs, y.to(Y_OUT.dtype.element_ty), mask=mask)

    def _launch(x, residual, weight, eps):
        shape = x.shape
        x2 = x.reshape(-1, shape[-1]).contiguous()
        n_rows, n = x2.shape
        y = torch.empty_like(x2)
        if residual is not None:
            r2 = residual.reshape(-1, n).contiguous()
            h = torch.empty_like(x2)
        else:
            r2, h = x2, x2  # unused
        block = triton.next_power_of_2(n)
        num_warps = 4 if block <= 2048 else 8 if block <= 4096 else 16
        _fused_add_rmsnorm_kernel[(n_rows,)](
            x2, r2, weight, h, y, x2.stride(0), n, eps,
            HAS_RESIDUAL=residual is not None, BLOCK=block, num_warps=num_warps,
        )
        return h.view(shape), y.view(shape)

    def triton_fused_add_rmsnorm(x, residual, weight, eps):
        return _launch(x, residual, weight, eps)

    def triton_rmsnorm(x, weight, eps):
        return _launch(x, None, weight, eps)[1]

else:

    def triton_fused_add_rmsnorm(*args, **kwargs):
        raise RuntimeError("Triton with CUDA is not available on this machine")

    def triton_rmsnorm(*args, **kwargs):
        raise RuntimeError("Triton with CUDA is not available on this machine")
