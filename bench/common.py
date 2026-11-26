import argparse
import os
import platform
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from infopt.model import ModelConfig, Transformer  # noqa: E402

RESULTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
DTYPES = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}

# Peak numbers for roofline analysis: (dense fp16 TFLOP/s, DRAM GB/s). Datasheet values.
DEVICE_PEAKS = {
    "Tesla T4": (65.0, 320.0),
    "NVIDIA L4": (121.0, 300.0),
    "NVIDIA A100-SXM4-40GB": (312.0, 1555.0),
    "NVIDIA A100-SXM4-80GB": (312.0, 2039.0),
    "NVIDIA H100 80GB HBM3": (989.0, 3350.0),
}


def base_parser(desc: str) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=desc)
    p.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
    p.add_argument("--tiny", action="store_true", help="random tiny model, no download (smoke test)")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--dtype", default=None, choices=list(DTYPES), help="default: fp16 on cuda, fp32 otherwise")
    return p


def load(args) -> Transformer:
    dtype = DTYPES[args.dtype] if args.dtype else (torch.float16 if args.device == "cuda" else torch.float32)
    if args.tiny:
        m = Transformer(ModelConfig.tiny())
        return m.to(args.device, dtype).eval()
    return Transformer.from_pretrained(args.model, dtype=dtype, device=args.device)


def device_name(device: str) -> str:
    if device.startswith("cuda"):
        return torch.cuda.get_device_name()
    if device == "mps":
        return "Apple MPS"
    return platform.processor() or platform.machine()


def out_path(name: str) -> str:
    os.makedirs(RESULTS, exist_ok=True)
    return os.path.join(RESULTS, name)


def write_markdown_table(rows: list[dict], path: str, title: str) -> None:
    if not rows:
        return
    cols = list(rows[0])
    lines = [f"### {title}", "", "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        lines.append("| " + " | ".join(f"{v:.3g}" if isinstance(v, float) else str(v) for v in r.values()) + " |")
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
