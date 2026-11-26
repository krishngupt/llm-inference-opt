"""Decode benchmark: sweep cache mode x batch size x prompt length.

Reports prefill latency, per-token decode latency (p50/p99), throughput, KV-cache
size and achieved memory bandwidth (bytes that must be read per decode step / step time).

    python bench/bench_decode.py                          # GPU, Qwen2.5-0.5B
    python bench/bench_decode.py --tiny --device cpu      # smoke test
"""
import csv
import statistics

import torch

from common import base_parser, device_name, load, out_path, write_markdown_table
from infopt.generate import Generator


def _num(v: str):
    for cast in (int, float):
        try:
            return cast(v)
        except ValueError:
            pass
    return v


def percentile(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(q / 100 * (len(xs) - 1))))]


# Each new shape / cache buffer is a new graph; don't let dynamo silently fall back to eager.
torch._dynamo.config.cache_size_limit = 64


def main():
    p = base_parser(__doc__)
    p.add_argument("--modes", default="eager-dynamic,eager-static,compile-static")
    p.add_argument("--batch-sizes", default="1,4,8,16,32")
    p.add_argument("--prompt-lens", default="128,512,1024")
    p.add_argument("--new-tokens", type=int, default=128)
    p.add_argument("--max-seq-len", type=int, default=2048)
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--no-isolate", action="store_true",
                   help="run all modes in one process (default: one subprocess per mode, so leftover "
                        "compile workers / thread pools from one mode cannot skew the next)")
    args = p.parse_args()

    modes = args.modes.split(",")
    tag = "tiny" if args.tiny else args.model.split("/")[-1]
    name = f"decode_{tag}_{args.device}"
    if len(modes) > 1 and not args.no_isolate:
        import subprocess
        import sys
        rows = []
        for mode in modes:
            argv = [a for a in sys.argv[1:]]
            if "--modes" in argv:
                i = argv.index("--modes")
                del argv[i:i + 2]
            subprocess.run([sys.executable, __file__, *argv, "--modes", mode], check=True)
            with open(out_path(f"{name}_{mode}.csv")) as f:
                rows += list(csv.DictReader(f))
        rows = [{k: _num(v) for k, v in r.items()} for r in rows]
        _save(rows, name, f"Decode benchmark: {tag} on {device_name(args.device)}, {args.new_tokens} new tokens")
        return
    if len(modes) == 1:
        name = f"{name}_{modes[0]}"

    model = load(args)
    cfg = model.cfg
    # Bytes streamed per decode step: every weight matrix once. parameters() dedups tied
    # embeddings; an untied embedding table is only gathered (B rows), so leave it out.
    weight_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    if not cfg.tie_word_embeddings:
        e = model.model.embed_tokens.weight
        weight_bytes -= e.numel() * e.element_size()
    kv_bytes_per_token = 2 * cfg.num_hidden_layers * cfg.num_key_value_heads * cfg.head_dim * next(model.parameters()).element_size()
    dev = device_name(args.device)
    print(f"device={dev} params={model.num_params()/1e6:.0f}M weights={weight_bytes/1e6:.0f}MB")

    rows = []
    for mode in modes:
        gen = Generator(model, mode, max_seq_len=args.max_seq_len)
        for bs in map(int, args.batch_sizes.split(",")):
            for plen in map(int, args.prompt_lens.split(",")):
                if plen + args.new_tokens > args.max_seq_len:
                    continue
                ids = torch.randint(100, cfg.vocab_size - 100, (bs, plen), device=args.device)
                try:
                    for _ in range(args.warmup):  # includes compilation / CUDA-graph capture
                        gen.generate(ids, min(args.new_tokens, 16))
                    if args.device == "cuda":
                        torch.cuda.reset_peak_memory_stats()
                    r = gen.generate(ids, args.new_tokens, timed=True)
                except torch.OutOfMemoryError:
                    print(f"OOM: {mode} bs={bs} plen={plen}")
                    torch.cuda.empty_cache()
                    continue
                steps = r.step_s
                mean = statistics.mean(steps)
                ctx = plen + args.new_tokens / 2  # average context length during decode
                # Static cache attends over the whole buffer, so it reads all of it every step.
                kv_read = kv_bytes_per_token * bs * (args.max_seq_len if "static" in mode else ctx)
                row = {
                    "mode": mode, "batch": bs, "prompt": plen,
                    "prefill_ms": r.prefill_s * 1e3,
                    "decode_p50_ms": percentile(steps, 50) * 1e3,
                    "decode_p99_ms": percentile(steps, 99) * 1e3,
                    "tok_per_s": bs / mean,
                    "kv_cache_MB": r.cache_bytes / 1e6,
                    "achieved_GBps": (weight_bytes + kv_read) / mean / 1e9,
                }
                if args.device == "cuda":
                    row["peak_mem_MB"] = torch.cuda.max_memory_allocated() / 1e6
                rows.append(row)
                print({k: round(v, 2) if isinstance(v, float) else v for k, v in row.items()})

    _save(rows, name, f"Decode benchmark: {tag} on {dev}, {args.new_tokens} new tokens")


def _save(rows, name, title):
    with open(out_path(name + ".csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    write_markdown_table(rows, out_path(name + ".md"), title)


if __name__ == "__main__":
    main()
