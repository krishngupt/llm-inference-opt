"""Why does INT8 dynamic quantization hurt so much? Ablate which MatMuls get quantized.

quantize_dynamic quantizes activations per tensor, so a few outlier channels stretch the
scale for the whole tensor and crush every other value into a handful of int8 levels.
(Finding: excluding attention QK^T/PV changes nothing, since ORT leaves activation x activation
MatMuls unquantized; the damage comes from down_proj, whose SwiGLU input has huge outliers.)
This script:
  1. measures activation outliers (max|x| / mean|x|) at the input of each linear type;
  2. re-quantizes while excluding attention MatMuls, lm_head, and down_proj step by step;
  3. reports perplexity, top-1 agreement and size for each variant.
Requires bench/onnx_quant.py to have produced results/onnx/model_fp32.onnx.
"""
import os
from collections import defaultdict

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic

from common import base_parser, load, out_path, write_markdown_table
from onnx_quant import dir_size, eval_tokens, log_softmax


def outlier_stats(model, ids):
    stats = defaultdict(list)
    hooks = []
    for name, mod in model.named_modules():
        if isinstance(mod, torch.nn.Linear):
            kind = name.split(".")[-1]
            hooks.append(mod.register_forward_hook(
                lambda m, inp, out, k=kind: stats[k].append(
                    (inp[0].abs().amax().item(), inp[0].abs().mean().item()))))
    with torch.inference_mode():
        for w in ids:
            model(torch.from_numpy(w)[None])
    for h in hooks:
        h.remove()
    rows = []
    for k, v in stats.items():
        mx = max(a for a, _ in v)
        ratio = np.mean([a / b for a, b in v])
        rows.append({"linear input": k, "max|x|": mx, "mean max/mean ratio": float(ratio)})
    return sorted(rows, key=lambda r: -r["max|x|"])


def main():
    p = base_parser(__doc__)
    p.add_argument("--windows", type=int, default=4)
    p.add_argument("--window", type=int, default=512)
    args = p.parse_args()
    args.device, args.dtype = "cpu", "fp32"

    from transformers import AutoTokenizer
    model = load(args)
    tok = AutoTokenizer.from_pretrained(args.model)
    ids = eval_tokens(tok, args.window * args.windows, model.cfg.vocab_size, False).reshape(args.windows, args.window)

    print("activation outliers at linear-layer inputs:")
    write_markdown_table(outlier_stats(model, ids), out_path("activation_outliers.md"),
                         "Activation outliers at linear-layer inputs (Qwen2.5-0.5B, WikiText-2)")

    with torch.inference_mode():
        ref = [model(torch.from_numpy(w)[None]).numpy()[0] for w in ids]
    ref_top1 = [r.argmax(-1) for r in ref]

    work = out_path("onnx")
    src = os.path.join(work, "model_fp32.onnx")
    g = onnx.load(src, load_external_data=False)
    mm = [n.name for n in g.graph.node if n.op_type == "MatMul"]
    attn_mm = [n for n in mm if n.endswith("self_attn/MatMul") or n.endswith("self_attn/MatMul_1")]
    lm_head = [n for n in mm if "lm_head" in n]
    down = [n for n in mm if "down_proj" in n]

    variants = {
        "int8 all MatMuls": [],
        "- attention QK/PV": attn_mm,
        "- attention, lm_head": attn_mm + lm_head,
        "- attention, lm_head, down_proj": attn_mm + lm_head + down,
        "- down_proj only": down,
    }

    def ppl(logits):
        nll = [-log_softmax(l[:-1])[np.arange(len(w) - 1), w[1:]].mean() for l, w in zip(logits, ids)]
        return float(np.exp(np.mean(np.asarray(nll, dtype=np.float64))))

    rows = [{"variant": "fp32 (PyTorch)", "excluded MatMuls": 0, "size_MB": sum(p.numel() * 4 for p in model.parameters()) / 1e6,
             "ppl": ppl(ref), "top1_agree_%": 100.0}]
    for i, (name, excl) in enumerate(variants.items()):
        dst = os.path.join(work, f"ablation_{i}.onnx")
        if not os.path.exists(dst):
            quantize_dynamic(src, dst, weight_type=QuantType.QInt8, per_channel=True, op_types_to_quantize=["MatMul"],
                             nodes_to_exclude=excl, use_external_data_format=True)
        sess = ort.InferenceSession(dst, providers=["CPUExecutionProvider"])
        logits = [sess.run(None, {"input_ids": w[None].astype(np.int64)})[0][0] for w in ids]
        agree = float(np.mean([np.mean(l.argmax(-1) == r) for l, r in zip(logits, ref_top1)]) * 100)
        rows.append({"variant": name, "excluded MatMuls": len(excl), "size_MB": dir_size(dst) / 1e6,
                     "ppl": ppl(logits), "top1_agree_%": agree})
        print(rows[-1])
    write_markdown_table(rows, out_path("int8_ablation.md"),
                         f"INT8 dynamic quantization ablation ({args.windows}x{args.window} WikiText-2 tokens)")


if __name__ == "__main__":
    main()
