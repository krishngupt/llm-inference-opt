"""Fused residual-add + RMSNorm: eager PyTorch vs torch.compile (Inductor) vs hand-written Triton.

Also checks numerical parity against the fp32 reference. Reports time and effective
bandwidth (bytes that must be moved: read x, residual, weight; write h, y).
"""
import torch

from common import base_parser, device_name, out_path, write_markdown_table
from infopt.kernels import HAS_TRITON, fused_add_rmsnorm_ref


def bench(fn, device, iters=200):
    if device == "cuda":
        import triton.testing
        return triton.testing.do_bench(fn, warmup=25, rep=100) * 1e-3
    import time
    for _ in range(10):
        fn()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    return (time.perf_counter() - t0) / iters


# Each new shape / cache buffer is a new graph; don't let dynamo silently fall back to eager.
torch._dynamo.config.cache_size_limit = 64


def main():
    p = base_parser(__doc__)
    p.add_argument("--hidden", default="896,4096")
    p.add_argument("--rows", default="1,16,256,4096,16384", help="rows = batch * tokens")
    args = p.parse_args()
    dtype = torch.float16 if args.device == "cuda" else torch.float32
    eps = 1e-6

    compiled = torch.compile(fused_add_rmsnorm_ref)
    impls = {"eager": fused_add_rmsnorm_ref, "torch.compile": compiled}
    if HAS_TRITON and args.device == "cuda":
        from infopt.kernels import triton_fused_add_rmsnorm
        impls["triton"] = triton_fused_add_rmsnorm

    rows = []
    for n in map(int, args.hidden.split(",")):
        for m in map(int, args.rows.split(",")):
            x = torch.randn(m, n, device=args.device, dtype=dtype)
            r = torch.randn_like(x)
            w = torch.randn(n, device=args.device, dtype=dtype)
            h32, y32 = fused_add_rmsnorm_ref(x.float(), r.float(), w.float(), eps)
            nbytes = (4 * m * n + n) * x.element_size()
            row = {"hidden": n, "rows": m}
            for name, fn in impls.items():
                h, y = fn(x, r, w, eps)
                err = (y.float() - y32).abs().max().item()
                t = bench(lambda: fn(x, r, w, eps), args.device)
                row[f"{name}_us"] = t * 1e6
                row[f"{name}_GBps"] = nbytes / t / 1e9
                row[f"{name}_maxerr"] = err
            if "triton" in impls:
                row["triton_vs_eager"] = row["eager_us"] / row["triton_us"]
                row["triton_vs_compile"] = row["torch.compile_us"] / row["triton_us"]
            rows.append(row)
            print({k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()})

    write_markdown_table(rows, out_path(f"kernel_add_rmsnorm_{args.device}.md"),
                         f"Fused add+RMSNorm on {device_name(args.device)} ({dtype})")


if __name__ == "__main__":
    main()
