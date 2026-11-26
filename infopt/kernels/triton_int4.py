"""Fused INT4 dequantize + matmul for small M (decode), in Triton.

y[M, N] = x[M, K] @ dequant(W)[K, N], W packed as described in infopt/quant/int4.py.

Why a custom kernel: decode is memory-bound, so time ~ bytes of weights read. An fp16
GEMV streams 2 B/weight; dequantizing to fp16 first and then calling cuBLAS still streams
2 B/weight plus the dequant pass. This kernel reads the packed 0.5 B/weight straight
from DRAM and unpacks in registers, so the fp16 weight matrix never exists in memory.

v2-v3 design (v1 reached only 14-23 GB/s on a T4 and was 1.4-3.4x SLOWER than fp16 cuBLAS):
  * One K-step = one quantization group (BLOCK_K == GROUP). The group's scale is then a
    single [BLOCK_N] vector, applied once to the [BLOCK_M, BLOCK_N] partial product
    instead of multiplying every weight (v1 gathered a [BLOCK_K, BLOCK_N] scale tile).
  * Split-K: the K/2 range is divided across SPLIT_K programs that atomically add fp32
    partial sums. Decode layers have small N (e.g. 896), so without split-K only
    N/BLOCK_N ~ 7-28 programs run on a 40-SM GPU, leaving most of it idle.
  * Each byte tile yields two fp16 weight tiles (low nibbles = rows k, high nibbles =
    rows k + K/2), so no nibble interleaving is needed. tl.dot needs M >= 16; rows
    beyond M are masked, wasting tensor-core math, but math is not the bottleneck.
"""
import torch

try:
    import triton
    import triton.language as tl

    HAS_TRITON = torch.cuda.is_available()
except ImportError:
    HAS_TRITON = False


if HAS_TRITON:

    # Tuned once per layer shape (N, K): M is always <= 64 here and the kernel is
    # bandwidth-bound, so the best tiling barely depends on it.
    _configs = [
        triton.Config({"BLOCK_N": bn, "SPLIT_K": sk}, num_warps=4, num_stages=ns)
        for bn in (32, 64, 128)
        for sk in (1, 2, 4, 8, 16)
        for ns in (2, 3)
    ]

    @triton.autotune(configs=_configs, key=["N", "K"], reset_to_zero=["Y"])
    @triton.jit
    def _int4_mm_kernel(
        X, WQ, S, Y,
        M, N, K,
        stride_xm, stride_wk, stride_sk, stride_ym,
        GROUP: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, SPLIT_K: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        pid_k = tl.program_id(1)
        pid_m = tl.program_id(2)
        rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        rg = tl.arange(0, GROUP)
        m_mask = rm < M
        n_mask = rn < N

        half = K // 2
        n_groups = half // GROUP                       # groups in each half
        per_split = tl.cdiv(n_groups, SPLIT_K)
        g_start = pid_k * per_split
        g_end = tl.minimum(g_start + per_split, n_groups)

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for g in range(g_start, g_end):
            rk = g * GROUP + rg
            w = tl.load(WQ + rk[:, None] * stride_wk + rn[None, :], mask=n_mask[None, :], other=0).to(tl.int32)
            w_lo = ((w & 0xF) - 8).to(tl.float16)
            w_hi = ((w >> 4) - 8).to(tl.float16)
            s_lo = tl.load(S + g * stride_sk + rn, mask=n_mask, other=0.0).to(tl.float32)
            s_hi = tl.load(S + (g + n_groups) * stride_sk + rn, mask=n_mask, other=0.0).to(tl.float32)

            x_lo = tl.load(X + rm[:, None] * stride_xm + rk[None, :], mask=m_mask[:, None], other=0.0)
            x_hi = tl.load(X + rm[:, None] * stride_xm + (rk + half)[None, :], mask=m_mask[:, None], other=0.0)

            acc += tl.dot(x_lo, w_lo) * s_lo[None, :]
            acc += tl.dot(x_hi, w_hi) * s_hi[None, :]

        tl.atomic_add(Y + rm[:, None] * stride_ym + rn[None, :], acc, mask=m_mask[:, None] & n_mask[None, :])

    # v3: dedicated M == 1 (batch-1 decode) GEMV path. No tensor cores: padding one row to a
    # 16-row tl.dot tile forces register-layout shuffles that cost more than the math.
    # Each program reduces a [GROUP, BLOCK_N] tile over K with plain FMAs + tl.sum.
    _gemv_configs = [
        triton.Config({"BLOCK_N": bn, "SPLIT_K": sk}, num_warps=nw)
        for bn in (64, 128, 256)
        for sk in (1, 2, 4, 8, 16)
        for nw in (2, 4)
    ]

    @triton.autotune(configs=_gemv_configs, key=["N", "K"], reset_to_zero=["Y"])
    @triton.jit
    def _int4_gemv_kernel(
        X, WQ, S, Y, N, K, stride_wk, stride_sk,
        GROUP: tl.constexpr, BLOCK_N: tl.constexpr, SPLIT_K: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        pid_k = tl.program_id(1)
        rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        rg = tl.arange(0, GROUP)
        n_mask = rn < N
        half = K // 2
        n_groups = half // GROUP
        per_split = tl.cdiv(n_groups, SPLIT_K)
        g_start = pid_k * per_split
        g_end = tl.minimum(g_start + per_split, n_groups)

        acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
        for g in range(g_start, g_end):
            rk = g * GROUP + rg
            w = tl.load(WQ + rk[:, None] * stride_wk + rn[None, :], mask=n_mask[None, :], other=0x88).to(tl.int32)
            x_lo = tl.load(X + rk).to(tl.float32)
            x_hi = tl.load(X + rk + half).to(tl.float32)
            p_lo = tl.sum(((w & 0xF) - 8).to(tl.float32) * x_lo[:, None], axis=0)
            p_hi = tl.sum(((w >> 4) - 8).to(tl.float32) * x_hi[:, None], axis=0)
            s_lo = tl.load(S + g * stride_sk + rn, mask=n_mask, other=0.0).to(tl.float32)
            s_hi = tl.load(S + (g + n_groups) * stride_sk + rn, mask=n_mask, other=0.0).to(tl.float32)
            acc += p_lo * s_lo + p_hi * s_hi
        tl.atomic_add(Y + rn, acc, mask=n_mask)

    def _launch(x: torch.Tensor, packed: torch.Tensor, scales: torch.Tensor, group: int) -> torch.Tensor:
        assert x.dtype == torch.float16 and scales.dtype == torch.float16, "kernel is fp16"
        x = x.contiguous()
        M, K = x.shape
        N = packed.shape[1]
        assert (K // 2) % group == 0 and group >= 16, "need K % (2 * group) == 0 and group >= 16"
        y = torch.zeros((M, N), device=x.device, dtype=torch.float32)  # split-K accumulates here
        if M == 1:
            grid1 = lambda meta: (triton.cdiv(N, meta["BLOCK_N"]), meta["SPLIT_K"])  # noqa: E731
            _int4_gemv_kernel[grid1](x, packed, scales, y, N, K, packed.stride(0), scales.stride(0), GROUP=group)
            return y.to(x.dtype)
        grid = lambda meta: (triton.cdiv(N, meta["BLOCK_N"]), meta["SPLIT_K"], triton.cdiv(M, 16))  # noqa: E731
        _int4_mm_kernel[grid](
            x, packed, scales, y, M, N, K,
            x.stride(0), packed.stride(0), scales.stride(0), y.stride(0),
            GROUP=group, BLOCK_M=16,
        )
        return y.to(x.dtype)

    # Register as an opaque custom op so torch.compile / CUDA graphs treat it as one node
    # instead of trying to trace into Triton's autotuner.
    @torch.library.custom_op("infopt::int4_matmul", mutates_args=())
    def int4_matmul(x: torch.Tensor, packed: torch.Tensor, scales: torch.Tensor, group: int) -> torch.Tensor:
        return _launch(x, packed, scales, group)

    @int4_matmul.register_fake
    def _(x, packed, scales, group):
        return x.new_empty((x.shape[0], packed.shape[1]))

else:

    def int4_matmul(*args, **kwargs):
        raise RuntimeError("Triton with CUDA is not available on this machine")
