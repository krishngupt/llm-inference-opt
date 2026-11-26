"""Roofline analysis of prefill vs decode for a decoder-only LLM.

Arithmetic intensity (AI) = FLOPs / bytes moved from DRAM. If AI is below the device
ridge point (peak FLOP/s / peak bandwidth) the step is memory-bound: it cannot go
faster than bandwidth allows, no matter how many FLOPs the chip has.

Per forward step of T new tokens per sequence, batch B, context length L:
    FLOPs  ~ 2 * N_params * B * T  +  4 * n_layers * d_model * B * T * L    (matmuls + attention)
    bytes  ~ weight_bytes  +  KV cache read (B * L * kv_bytes_per_token)    (weights read once per step)

Decode (T=1) at small B has AI ~ B FLOP/byte (fp16), far below any GPU's ridge
point (~200 on T4): weight streaming dominates, which is why batching, KV-cache
size, quantization and fewer kernel launches are the levers that matter.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import DEVICE_PEAKS, out_path, write_markdown_table  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
    p.add_argument("--gpu", default="Tesla T4", choices=list(DEVICE_PEAKS))
    p.add_argument("--bytes-per-param", type=float, default=2.0, help="2=fp16, 1=int8, 0.5=int4")
    p.add_argument("--context", type=int, default=1024)
    args = p.parse_args()

    from transformers import AutoConfig

    c = AutoConfig.from_pretrained(args.model)
    head_dim = c.hidden_size // c.num_attention_heads
    n_params = (c.vocab_size * c.hidden_size * (1 if c.tie_word_embeddings else 2)
                + c.num_hidden_layers * (
                    c.hidden_size * head_dim * (2 * c.num_attention_heads + 2 * c.num_key_value_heads)
                    + 3 * c.hidden_size * c.intermediate_size))
    w_bytes = n_params * args.bytes_per_param
    kv_tok = 2 * c.num_hidden_layers * c.num_key_value_heads * head_dim * 2  # fp16 cache
    peak_tflops, peak_bw = DEVICE_PEAKS[args.gpu]
    ridge = peak_tflops * 1e12 / (peak_bw * 1e9)
    L = args.context

    rows = []
    for phase, T, batches in [("prefill", L, [1, 4]), ("decode", 1, [1, 4, 16, 64, 256])]:
        for B in batches:
            flops = 2 * n_params * B * T + 4 * c.num_hidden_layers * c.hidden_size * B * T * L
            bytes_ = w_bytes + B * L * kv_tok
            ai = flops / bytes_
            t_compute = flops / (peak_tflops * 1e12)
            t_memory = bytes_ / (peak_bw * 1e9)
            rows.append({
                "phase": phase, "batch": B, "tokens/seq": T,
                "GFLOPs": flops / 1e9, "MB moved": bytes_ / 1e6,
                "AI (FLOP/B)": ai,
                "bound": "compute" if ai > ridge else "memory",
                "roofline_ms": max(t_compute, t_memory) * 1e3,
            })

    print(f"{args.model}: {n_params/1e6:.0f}M params, weights {w_bytes/1e6:.0f} MB, "
          f"KV {kv_tok/1e3:.1f} KB/token | {args.gpu}: ridge point {ridge:.0f} FLOP/byte")
    write_markdown_table(rows, out_path(f"roofline_{args.gpu.replace(' ', '_')}.md"),
                         f"Roofline: {args.model.split('/')[-1]} on {args.gpu} (context {L}, ridge {ridge:.0f} FLOP/B)")


if __name__ == "__main__":
    main()
