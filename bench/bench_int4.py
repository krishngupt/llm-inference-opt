"""INT4 weight-only decode: fused Triton dequant+matmul kernel vs fp16.

Part 1 (GPU) - kernel microbenchmark on the model's real layer shapes, M = 1/4/16:
    fp16 cuBLAS (F.linear)  vs  dequantize-then-cuBLAS  vs  fused Triton INT4
    reporting time, effective weight bandwidth and speedup over fp16.
Part 2 (GPU) - end-to-end decode latency, fp16 vs INT4, eager-static and compile-static.
Part 3 (any) - WikiText-2 perplexity, fp16 vs INT4 (group 32), same eval windows.

    python bench/bench_int4.py                       # GPU, everything
    python bench/bench_int4.py --device cpu --parts 3  # accuracy only (reference dequant path)
"""
import copy
import statistics

import numpy as np
import torch
import torch.nn.functional as F

from common import base_parser, device_name, load, out_path, write_markdown_table
from infopt.generate import Generator
from infopt.kernels.triton_int4 import HAS_TRITON
from infopt.quant import dequantize_int4, quantize_int4, quantize_model_int4, weight_bytes

torch._dynamo.config.cache_size_limit = 64


def do_bench(fn):
    import triton.testing
    return triton.testing.do_bench(fn, warmup=25, rep=100) * 1e-3


def part_kernels(model, args):
    from infopt.kernels.triton_int4 import int4_matmul

    c = model.cfg
    hd = c.head_dim
    shapes = {
        "q_proj": (c.hidden_size, c.num_attention_heads * hd),
        "k_proj": (c.hidden_size, c.num_key_value_heads * hd),
        "gate/up_proj": (c.hidden_size, c.intermediate_size),
        "down_proj": (c.intermediate_size, c.hidden_size),
        "lm_head": (c.hidden_size, c.vocab_size),
    }
    rows = []
    for name, (K, N) in shapes.items():
        w = torch.randn(N, K, device="cuda", dtype=torch.float16) * 0.02
        packed, scales = quantize_int4(w, args.group)
        int4_bytes = packed.numel() + scales.numel() * 2
        for M in (1, 4, 16):
            x = torch.randn(M, K, device="cuda", dtype=torch.float16)
            t_fp16 = do_bench(lambda: F.linear(x, w))
            t_deq = do_bench(lambda: F.linear(x, dequantize_int4(packed, scales, args.group, torch.float16)))
            t_int4 = do_bench(lambda: int4_matmul(x, packed, scales, args.group))
            rows.append({
                "layer": name, "K": K, "N": N, "M": M,
                "fp16_us": t_fp16 * 1e6, "dequant+cuBLAS_us": t_deq * 1e6, "triton_int4_us": t_int4 * 1e6,
                "fp16_GBps": w.numel() * 2 / t_fp16 / 1e9,
                "int4_GBps": int4_bytes / t_int4 / 1e9,
                "speedup_vs_fp16": t_fp16 / t_int4,
            })
            print({k: round(v, 2) if isinstance(v, float) else v for k, v in rows[-1].items()})
    write_markdown_table(rows, out_path("int4_kernel_cuda.md"),
                         f"Fused INT4 dequant+matmul (Triton) vs fp16 cuBLAS on {device_name('cuda')}, group {args.group}")


def decode_p50(model, mode, bs, prompt=512, new=128):
    g = Generator(model, mode, max_seq_len=prompt + new + 8)
    ids = torch.randint(100, 30000, (bs, prompt), device="cuda")
    g.generate(ids, 16)
    g.generate(ids, 16)
    r = g.generate(ids, new, timed=True)
    return statistics.median(r.step_s) * 1e3


def part_e2e(model_fp16, model_int4, args):
    rows = []
    for mode in ("eager-static", "compile-static"):
        for bs in (1, 4, 16):
            a = decode_p50(model_fp16, mode, bs)
            b = decode_p50(model_int4, mode, bs)
            rows.append({"mode": mode, "batch": bs, "fp16_ms_per_step": a, "int4_ms_per_step": b,
                         "speedup": a / b, "int4_tok_per_s": bs / b * 1e3})
            print(rows[-1])
    rows.append({"mode": "weights streamed / step (MB)", "batch": "-",
                 "fp16_ms_per_step": weight_bytes(model_fp16) / 1e6, "int4_ms_per_step": weight_bytes(model_int4) / 1e6,
                 "speedup": weight_bytes(model_fp16) / weight_bytes(model_int4), "int4_tok_per_s": "-"})
    write_markdown_table(rows, out_path("int4_end_to_end_cuda.md"),
                         f"Decode step latency (p50), prompt 512, fp16 vs INT4 on {device_name('cuda')}")


def part_ppl(model_ref, model_int4, args):
    from datasets import load_dataset
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model)
    text = "\n\n".join(load_dataset("wikitext", "wikitext-2-raw-v1", split="test")["text"])
    ids = torch.tensor(tok(text)["input_ids"][: args.window * args.windows]).view(args.windows, args.window)

    def ppl(m):
        nll = []
        with torch.inference_mode():
            for w in ids:
                w = w[None].to(args.device)
                logits = m(w).float()
                nll.append(F.cross_entropy(logits[0, :-1], w[0, 1:]).item())
        return float(np.exp(np.mean(nll)))

    a, b = ppl(model_ref), ppl(model_int4)
    ref_name = "fp16" if args.device == "cuda" else "fp32"
    rows = [{"model": ref_name, "ppl_wikitext2": a, "weights_MB": weight_bytes(model_ref) / 1e6},
            {"model": f"int4 g{args.group} (weight-only)", "ppl_wikitext2": b, "weights_MB": weight_bytes(model_int4) / 1e6}]
    print(rows)
    write_markdown_table(rows, out_path(f"int4_ppl_{args.device}.md"),
                         f"INT4 accuracy: {args.windows}x{args.window} WikiText-2 tokens, {device_name(args.device)}")


def main():
    p = base_parser(__doc__)
    p.add_argument("--group", type=int, default=32)
    p.add_argument("--parts", default="1,2,3")
    p.add_argument("--window", type=int, default=512)
    p.add_argument("--windows", type=int, default=8)
    args = p.parse_args()
    parts = set(args.parts.split(","))

    model = load(args)
    model_q = quantize_model_int4(copy.deepcopy(model), args.group)
    if args.device == "cuda" and HAS_TRITON:
        if "1" in parts:
            part_kernels(model, args)
        if "2" in parts:
            part_e2e(model, model_q, args)
    elif parts & {"1", "2"}:
        print("parts 1-2 need a CUDA GPU with Triton; skipping")
    if "3" in parts:
        part_ppl(model, model_q, args)


if __name__ == "__main__":
    main()
