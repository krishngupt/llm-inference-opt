"""Export the model graph to ONNX, quantize it, and measure the accuracy/latency/size trade-off.

Variants (all run in ONNX Runtime on CPU):
  fp32       - exported graph, no quantization
  int8       - dynamic quantization: int8 weights, activations quantized on the fly per batch
  int4-w     - weight-only block-wise int4 (MatMulNBits, block size 32), activations stay fp32

Metrics: model size on disk, prefill latency, WikiText-2 perplexity, and top-1 next-token
agreement with the PyTorch fp32 model.

    python bench/onnx_quant.py                     # Qwen2.5-0.5B (~10 min on a laptop CPU)
    python bench/onnx_quant.py --tiny              # smoke test
"""
import os
import time

import numpy as np
import torch

from common import base_parser, load, out_path, write_markdown_table


class PrefillWrapper(torch.nn.Module):
    """input_ids [B, T] -> logits [B, T, V], no KV cache. Uses explicit-math attention for export."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_ids):
        return self.model(input_ids)


def dir_size(path: str) -> int:
    d = os.path.dirname(path)
    stem = os.path.basename(path)
    return sum(os.path.getsize(os.path.join(d, f)) for f in os.listdir(d) if f.startswith(stem))


def export(model, path, vocab):
    model.attn_impl = "math"
    dummy = torch.randint(0, vocab, (1, 16))
    torch.onnx.export(
        PrefillWrapper(model), (dummy,), path, opset_version=17,
        input_names=["input_ids"], output_names=["logits"],
        dynamic_axes={"input_ids": {0: "batch", 1: "seq"}, "logits": {0: "batch", 1: "seq"}},
        do_constant_folding=True,
    )
    model.attn_impl = "sdpa"
    # Re-save with external weights so >2 GB models stay within the protobuf limit.
    import onnx
    m = onnx.load(path)
    onnx.save(m, path, save_as_external_data=True, all_tensors_to_one_file=True,
              location=os.path.basename(path) + ".data", size_threshold=1024)
    # The exporter wrote one file per large tensor first; they are now duplicated in .data.
    d = os.path.dirname(path)
    for f in os.listdir(d):
        if not f.startswith("model_"):
            os.remove(os.path.join(d, f))


def quantize_int8(src, dst):
    from onnxruntime.quantization import QuantType, quantize_dynamic
    quantize_dynamic(src, dst, weight_type=QuantType.QInt8, per_channel=True,
                     op_types_to_quantize=["MatMul"], use_external_data_format=True)


def quantize_int4(src, dst):
    import onnx
    from onnxruntime.quantization.matmul_4bits_quantizer import MatMul4BitsQuantizer
    q = MatMul4BitsQuantizer(onnx.load(src), block_size=32, is_symmetric=True)
    q.process()
    q.model.save_model_to_file(dst, use_external_data_format=True)


def eval_tokens(tokenizer, n_tokens: int, vocab: int, tiny: bool) -> np.ndarray:
    if tiny:
        return np.random.default_rng(0).integers(0, vocab, n_tokens)
    from datasets import load_dataset
    text = "\n\n".join(load_dataset("wikitext", "wikitext-2-raw-v1", split="test")["text"])
    return np.array(tokenizer(text)["input_ids"][:n_tokens])


def log_softmax(x):
    x = x - x.max(-1, keepdims=True)
    return x - np.log(np.exp(x).sum(-1, keepdims=True))


def main():
    p = base_parser(__doc__)
    p.add_argument("--window", type=int, default=512)
    p.add_argument("--windows", type=int, default=8, help="number of non-overlapping eval windows")
    p.add_argument("--latency-lens", default="128,512")
    p.add_argument("--workdir", default=None, help="where ONNX files go (default: results/onnx)")
    args = p.parse_args()
    args.device, args.dtype = "cpu", "fp32"

    import onnxruntime as ort

    model = load(args)
    vocab = model.cfg.vocab_size
    tok = None
    if not args.tiny:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(args.model)
    ids = eval_tokens(tok, args.window * args.windows, vocab, args.tiny).reshape(args.windows, args.window)

    work = args.workdir or out_path("onnx")
    os.makedirs(work, exist_ok=True)
    paths = {"fp32": os.path.join(work, "model_fp32.onnx"),
             "int8": os.path.join(work, "model_int8.onnx"),
             "int4-w": os.path.join(work, "model_int4.onnx")}
    if not os.path.exists(paths["fp32"]):
        print("exporting ONNX ...")
        export(model, paths["fp32"], vocab)
    if not os.path.exists(paths["int8"]):
        print("quantizing int8 ...")
        quantize_int8(paths["fp32"], paths["int8"])
    if not os.path.exists(paths["int4-w"]):
        print("quantizing int4 ...")
        quantize_int4(paths["fp32"], paths["int4-w"])

    # Reference: PyTorch fp32 predictions
    with torch.inference_mode():
        ref_logits = [model(torch.from_numpy(w)[None]).numpy()[0] for w in ids]
    ref_top1 = [l.argmax(-1) for l in ref_logits]

    def ppl(logits_list):
        nll = [-log_softmax(l[:-1])[np.arange(len(w) - 1), w[1:]].mean() for l, w in zip(logits_list, ids)]
        return float(np.exp(np.mean(np.asarray(nll, dtype=np.float64))))

    rows = [{"variant": "pytorch-fp32", "size_MB": sum(p.numel() * 4 for p in model.parameters()) / 1e6,
             "ppl_wikitext2": ppl(ref_logits), "top1_agree_%": 100.0}]
    lat_lens = list(map(int, args.latency_lens.split(",")))
    for T in lat_lens:
        x = torch.randint(0, vocab, (1, T))
        with torch.inference_mode():
            model(x)
            t0 = time.perf_counter()
            for _ in range(3):
                model(x)
        rows[0][f"prefill{T}_ms"] = (time.perf_counter() - t0) / 3 * 1e3

    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    for name, path in paths.items():
        sess = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
        logits = [sess.run(None, {"input_ids": w[None].astype(np.int64)})[0][0] for w in ids]
        agree = np.mean([np.mean(l.argmax(-1) == r) for l, r in zip(logits, ref_top1)]) * 100
        row = {"variant": f"onnx-{name}", "size_MB": dir_size(path) / 1e6,
               "ppl_wikitext2": ppl(logits), "top1_agree_%": float(agree)}
        for T in lat_lens:
            x = np.random.default_rng(0).integers(0, vocab, (1, T)).astype(np.int64)
            sess.run(None, {"input_ids": x})
            t0 = time.perf_counter()
            for _ in range(3):
                sess.run(None, {"input_ids": x})
            row[f"prefill{T}_ms"] = (time.perf_counter() - t0) / 3 * 1e3
        rows.append(row)
        print(row)

    tag = "tiny" if args.tiny else args.model.split("/")[-1]
    write_markdown_table(rows, out_path(f"onnx_quant_{tag}.md"),
                         f"ONNX Runtime CPU: {tag}, perplexity on {args.windows}x{args.window} WikiText-2 tokens")


if __name__ == "__main__":
    main()
