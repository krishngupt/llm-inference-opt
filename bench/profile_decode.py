"""Profile decode steps with torch.profiler: top operators by device time + a Chrome trace.

Open results/trace_<mode>.json in https://ui.perfetto.dev or chrome://tracing.
"""
import torch
from torch.profiler import ProfilerActivity, profile

from common import base_parser, load, out_path
from infopt.generate import Generator


def main():
    p = base_parser(__doc__)
    p.add_argument("--mode", default="eager-dynamic")
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--prompt", type=int, default=512)
    p.add_argument("--new-tokens", type=int, default=32)
    args = p.parse_args()

    model = load(args)
    gen = Generator(model, args.mode, max_seq_len=args.prompt + args.new_tokens + 8)
    ids = torch.randint(100, model.cfg.vocab_size - 100, (args.batch, args.prompt), device=args.device)
    gen.generate(ids, 8)  # warmup / compile

    acts = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if args.device == "cuda" else [])
    with profile(activities=acts, record_shapes=True) as prof:
        gen.generate(ids, args.new_tokens)

    sort = "cuda_time_total" if args.device == "cuda" else "cpu_time_total"
    table = prof.key_averages().table(sort_by=sort, row_limit=20)
    print(table)
    with open(out_path(f"profile_{args.mode}_{args.device}.txt"), "w") as f:
        f.write(table)
    prof.export_chrome_trace(out_path(f"trace_{args.mode}_{args.device}.json"))

    # Kernel-launch count is the key number for small-batch decode on GPU.
    if args.device == "cuda":
        n_kernels = sum(e.count for e in prof.key_averages() if "CUDA" in str(getattr(e, "device_type", "")))
        print(f"CUDA kernel launches for {args.new_tokens} tokens: {n_kernels} "
              f"({n_kernels / args.new_tokens:.0f} per token)")


if __name__ == "__main__":
    main()
