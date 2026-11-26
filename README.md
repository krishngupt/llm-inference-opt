# LLM Inference Optimization: from eager PyTorch to compiled, fused and quantized

An end-to-end study of what makes small-LLM inference fast, built on a **from-scratch Llama/Qwen2-style decoder** that loads Hugging Face weights. The decoder's logits match `transformers` to within 2e-3, and its greedy tokens match exactly.

Each optimization is measured against the same baseline, on the same model (Qwen2.5-0.5B), across batch sizes and sequence lengths:

| Stage | What | Why it matters |
|---|---|---|
| 1. Baseline + profiling | Eager PyTorch, HF-style growing KV cache; `torch.profiler` op breakdown and Chrome traces | Find where time goes before optimizing |
| 2. Static KV cache + `torch.compile` | Preallocated cache written in place (`index_copy_`), fixed shapes, decode step compiled with `mode="reduce-overhead"` (CUDA graphs) | Small-batch decode is launch- and memory-bound; fixed shapes allow graph capture |
| 3. Triton fused kernel | Residual-add + RMSNorm in a single pass, with parity tests in fp16/bf16 | Memory-bound elementwise chains waste bandwidth on intermediates |
| 4. ONNX + quantization | Graph export, ONNX Runtime INT8 dynamic and INT4 weight-only quantization | Accuracy (perplexity) vs latency vs memory trade-off |
| 5. Roofline | Arithmetic intensity of prefill vs decode against device peaks | Explains *which* optimizations can help each phase |

## Results

> GPU numbers: Google Colab **Tesla T4** (320 GB/s, 65 TFLOP/s fp16), PyTorch 2.14, Triton 3.8, Qwen2.5-0.5B in fp16, via `run_all_gpu.sh`. All 67 tests (63 run, 4 bf16 skips on T4) pass on the GPU, including Triton kernel parity and logit parity against `transformers`.

### Decode (GPU)
Decode step latency (p50), prompt 512, 128 new tokens, `max_seq_len` 2048:

| batch | eager, growing cache (baseline) | eager, static cache | torch.compile + CUDA graphs, static cache | speedup vs baseline |
|---|---|---|---|---|
| 1 | 23.9 ms | 22.8 ms | 11.7 ms | 2.04x |
| 4 | 24.2 ms | 23.1 ms | 15.9 ms | 1.52x |
| 8 | 25.0 ms | 30.0 ms | 23.6 ms | 1.06x |
| 16 | 31.0 ms | 49.9 ms | 39.1 ms | 0.79x |
| 32 | 37.5 ms | 91.5 ms | 70.3 ms | 0.53x |

- **Batch 1: 2.0x faster** (23.9 -> 11.7 ms, 42 -> 85 tok/s). CUDA graphs cut kernel launches from 1,187 to 487 per token (`results/profile_summary_cuda.txt`). Small-batch decode on a T4 is launch-bound, not bandwidth-bound: even compiled, it reaches 86 GB/s, about 27% of peak.
- **Batch >= 16: the static cache loses** (batch 32: 70.3 ms vs 37.5 ms for the growing cache). It attends over the whole 2048-slot buffer every step, with masking, so it reads and computes on mostly empty KV slots. The fix is to attend only over the filled length (length buckets, paged KV, FlashDecoding), which is the natural next step.

Full sweep (3 modes x 5 batch sizes x 3 prompt lengths): `results/decode_Qwen2.5-0.5B_cuda.md`.

### Triton fused add + RMSNorm (GPU)
| hidden | rows | eager_us | eager_GBps | eager_maxerr | torch.compile_us | torch.compile_GBps | torch.compile_maxerr | triton_us | triton_GBps | triton_maxerr | triton_vs_eager | triton_vs_compile |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 896 | 1 | 50.3 | 0.178 | 0.00325 | 7.53 | 1.19 | 0.00169 | 7.38 | 1.21 | 0.00217 | 6.82 | 1.02 |
| 896 | 16 | 47.5 | 2.45 | 0.00471 | 5.36 | 21.7 | 0.00194 | 5.33 | 21.9 | 0.00451 | 8.9 | 1 |
| 896 | 256 | 43 | 42.7 | 0.00667 | 12.3 | 149 | 0.0038 | 11.2 | 165 | 0.00643 | 3.85 | 1.1 |
| 896 | 4096 | 684 | 42.9 | 0.00993 | 127 | 232 | 0.0039 | 129 | 228 | 0.00622 | 5.3 | 0.982 |
| 896 | 16384 | 2.65e+03 | 44.3 | 0.011 | 486 | 242 | 0.0039 | 506 | 232 | 0.0083 | 5.24 | 0.959 |
| 4096 | 1 | 25.7 | 1.59 | 0.00387 | 7.61 | 5.38 | 0.00378 | 5.43 | 7.54 | 0.00316 | 4.73 | 1.4 |
| 4096 | 16 | 37.4 | 14.2 | 0.00577 | 8.65 | 61.6 | 0.00577 | 6.43 | 82.9 | 0.00421 | 5.82 | 1.35 |
| 4096 | 256 | 196 | 42.9 | 0.00835 | 42 | 200 | 0.00766 | 38.9 | 216 | 0.00615 | 5.03 | 1.08 |
| 4096 | 4096 | 3.03e+03 | 44.4 | 0.0119 | 565 | 237 | 0.0119 | 577 | 233 | 0.0119 | 5.24 | 0.98 |
| 4096 | 16384 | 1.21e+04 | 44.5 | 0.0112 | 2.55e+03 | 210 | 0.00924 | 2.28e+03 | 236 | 0.00775 | 5.31 | 1.12 |

The hand-written kernel is 3.9-8.9x faster than eager PyTorch and **on par with Inductor's generated kernel** (0.96-1.4x), since both are bandwidth-limited (about 230 GB/s at large sizes). End to end it changes nothing (decode 23.9 vs 24.1 ms): these ops are a small share of the step. A useful negative result, and the reason the INT4 kernel below was the better target.

### INT4 weight-only with a fused Triton dequant + matmul kernel
Decode is memory-bound, so the win comes from streaming fewer weight bytes. `infopt/quant/int4.py` packs symmetric, group-wise INT4 weights (group 32) in a layout made for the kernel. Each byte holds weight `k` in its low nibble and weight `k + K/2` in its high nibble, so the kernel does two plain tile loads and needs no nibble interleaving. `infopt/kernels/triton_int4.py` reads the packed bytes straight from DRAM and dequantizes in registers, so an fp16 copy of the weights never exists in memory. Batch 1 uses a dedicated GEMV path; batches 2-64 use a split-K tensor-core (`tl.dot`) path. It is registered as a `torch.library.custom_op`, so it works under `torch.compile` and CUDA graphs.

Accuracy (WikiText-2, 8 x 512 tokens; identical on the T4 GPU and on CPU):

| model | ppl_wikitext2 | weights_MB |
|---|---|---|
| fp32 | 18 | 1.98e+03 |
| int4 g32 (weight-only) | 22 | 278 |

Weights streamed per decode step fall from 988 MB (fp16) to 278 MB, 3.6x fewer bytes. Group 32 beat group 64 (perplexity 22.0 vs 23.0). A per-group clipping search that minimizes weight MSE made group 64 *worse* (24.1). Minimizing weight reconstruction error is not the same as minimizing output error, which is why output-aware methods (GPTQ, AWQ) are the next step.

#### Kernel iterations (Tesla T4)
The first version was **slower than fp16**. Profiling each layer drove two rounds of fixes:

| version | change | batch-1 `lm_head` (896 x 151936) | batch-1 decode, compiled (fp16: 8.9 ms) |
|---|---|---|---|
| v1 | tiled `tl.dot`, per-element scale gather | 3.35 ms (0.70x fp16) | 16.6 ms (0.52x) |
| v2 | one K-step per quant group, scale applied once per group; split-K so small-N layers fill all 40 SMs | 1.84 ms (0.75x) | 10.9 ms (0.80x) |
| v3 | dedicated batch-1 GEMV path (no tensor cores, so no register-layout shuffles from padding one row to 16) | **0.38 ms (6.9x faster than fp16)** | **5.9 ms (1.51x faster than fp16)** |

v3 per-layer microbenchmark (fp16 cuBLAS vs fused INT4):

| layer | K | N | M | fp16_us | dequant+cuBLAS_us | triton_int4_us | fp16_GBps | int4_GBps | speedup_vs_fp16 |
|---|---|---|---|---|---|---|---|---|---|
| q_proj | 896 | 896 | 1 | 15.3 | 145 | 14.7 | 105 | 30.7 | 1.04 |
| q_proj | 896 | 896 | 4 | 15.3 | 146 | 23.5 | 105 | 19.2 | 0.649 |
| q_proj | 896 | 896 | 16 | 15.6 | 149 | 31.2 | 103 | 14.5 | 0.499 |
| k_proj | 896 | 128 | 1 | 8.1 | 43.3 | 10.7 | 28.3 | 6.04 | 0.758 |
| k_proj | 896 | 128 | 4 | 10.7 | 44.9 | 11.6 | 21.4 | 5.58 | 0.927 |
| k_proj | 896 | 128 | 16 | 10.8 | 46 | 12.6 | 21.3 | 5.1 | 0.853 |
| gate/up_proj | 896 | 4864 | 1 | 55.7 | 990 | 25.8 | 157 | 95.2 | 2.16 |
| gate/up_proj | 896 | 4864 | 4 | 54.1 | 994 | 72.7 | 161 | 33.7 | 0.744 |
| gate/up_proj | 896 | 4864 | 16 | 54.8 | 1e+03 | 86.4 | 159 | 28.4 | 0.634 |
| down_proj | 4864 | 896 | 1 | 45.8 | 993 | 32.3 | 190 | 75.9 | 1.42 |
| down_proj | 4864 | 896 | 4 | 55.1 | 1e+03 | 78.1 | 158 | 31.4 | 0.706 |
| down_proj | 4864 | 896 | 16 | 55.8 | 1e+03 | 90 | 156 | 27.2 | 0.621 |
| lm_head | 896 | 151936 | 1 | 2.62e+03 | 7.34e+04 | 383 | 104 | 200 | 6.85 |
| lm_head | 896 | 151936 | 4 | 1.16e+03 | 7.4e+04 | 2.06e+03 | 236 | 37.2 | 0.561 |
| lm_head | 896 | 151936 | 16 | 1.44e+03 | 7.22e+04 | 2.36e+03 | 190 | 32.5 | 0.609 |

End to end (prompt 512, `max_seq_len` 648):

| mode | batch | fp16_ms_per_step | int4_ms_per_step | speedup | int4_tok_per_s |
|---|---|---|---|---|---|
| eager-static | 1 | 25.4 | 50.2 | 0.507 | 19.9 |
| eager-static | 4 | 25.4 | 53.9 | 0.471 | 74.2 |
| eager-static | 16 | 24.9 | 55 | 0.453 | 291 |
| compile-static | 1 | 8.92 | 5.9 | 1.51 | 169 |
| compile-static | 4 | 9.81 | 13.6 | 0.721 | 294 |
| compile-static | 16 | 18.9 | 24 | 0.786 | 665 |
| weights streamed / step (MB) | - | 988 | 278 | 3.55 | - |

- **Batch 1, compiled: 1.51x faster than fp16** (8.9 -> 5.9 ms, 112 -> 169 tok/s) and **4.3x faster than eager fp16** in the same setup (25.4 -> 5.9 ms).
- **Batch 4-16: INT4 is still 0.72-0.79x of fp16.** The tensor-core path is limited by dequantization and layout overhead, not by bytes. Closing this needs a better M>1 kernel (for example a Marlin-style pre-shuffled weight layout); that is the next step.
- **Eager INT4 is about 2x slower than eager fp16.** Each INT4 linear launches 3 kernels (zero-init, kernel, cast), so it only pays off with CUDA graphs.
- Treat the 6.9x `lm_head` figure with care. fp16 cuBLAS at M=1 on this shape varied from 1.38 to 2.62 ms across the three runs (and M=4 was faster than M=1), so cuBLAS picks a poor kernel here. Against the best fp16 time seen (1.38 ms), the INT4 kernel is 3.6x faster. The end-to-end 1.51x is the robust number.

History: `results/int4_v1_*`, `results/int4_v2_*`.

### ONNX Runtime quantization (CPU, Apple M3 Pro)
| variant | size_MB | ppl_wikitext2 | top1_agree_% | prefill128_ms | prefill512_ms |
|---|---|---|---|---|---|
| pytorch-fp32 | 1.98e+03 | 18 | 100 | 187 | 610 |
| onnx-fp32 | 2.54e+03 | 18 | 100 | 247 | 983 |
| onnx-int8 | 1.06e+03 | 75.2 | 41.8 | 170 | 745 |
| onnx-int4-w | 871 | 21.2 | 74.5 | 377 | 1.12e+03 |

Perplexity is measured on 8 x 512 WikiText-2 test tokens. "top1_agree" is the share of positions where the quantized model's next-token prediction matches fp32 PyTorch.

**INT4 weight-only** (block size 32) is the clear winner. The model is 2.3x smaller than fp32 PyTorch (2.9x smaller than the fp32 ONNX file), and perplexity rises only from 18.0 to 21.2. Activations stay in fp32, so outliers do no harm. CPU prefill is slower because the weights are dequantized on the fly; on memory-bound GPU decode, the 4x fewer weight bytes are what matter.

**INT8 dynamic** quantizes activations per tensor and breaks the model (perplexity 75). The ablation below finds out why.

#### Root cause: activation outliers at `down_proj`
| linear input | max|x| | mean max/mean ratio |
|---|---|---|
| down_proj | 1.74e+03 | 2.08e+03 |
| gate_proj | 336 | 73.8 |
| up_proj | 336 | 73.8 |
| lm_head | 241 | 52.8 |
| q_proj | 46.6 | 46.7 |
| k_proj | 46.6 | 46.7 |
| v_proj | 46.6 | 46.7 |
| o_proj | 11.3 | 25.4 |

The input to `down_proj` (the SwiGLU output) has peaks of about 1,700, about 37x larger than the attention inputs. With one scale per tensor, those outliers crush all the other values into a few int8 levels. Keeping only the 24 `down_proj` MatMuls in fp32 recovers almost all of the accuracy:

| variant | excluded MatMuls | size_MB | ppl | top1_agree_% |
|---|---|---|---|---|
| fp32 (PyTorch) | 0 | 1.98e+03 | 17.4 | 100 |
| int8 all MatMuls | 0 | 1.06e+03 | 63.2 | 46.5 |
| - attention QK/PV | 48 | 1.06e+03 | 63.2 | 46.5 |
| - attention, lm_head | 49 | 1.47e+03 | 62.4 | 46.3 |
| - attention, lm_head, down_proj | 73 | 1.78e+03 | 18.2 | 86.5 |
| - down_proj only | 24 | 1.37e+03 | 18.5 | 85.4 |

Excluding the attention QK^T/PV MatMuls changes nothing, because ONNX Runtime leaves activation-by-activation MatMuls unquantized. Excluding `lm_head` barely helps. Mixed precision, with `down_proj` kept in fp32, gives perplexity 18.5 against 17.4 for fp32 at 1.45x smaller size. The production-grade fixes are per-token activation scales or outlier migration (as in SmoothQuant), which are the next step.

### Roofline: why decode and prefill need different optimizations
| phase | batch | tokens/seq | GFLOPs | MB moved | AI (FLOP/B) | bound | roofline_ms |
|---|---|---|---|---|---|---|---|
| prefill | 1 | 1024 | 1.1e+03 | 1e+03 | 1.1e+03 | compute | 17 |
| prefill | 4 | 1024 | 4.41e+03 | 1.04e+03 | 4.24e+03 | compute | 67.8 |
| decode | 1 | 1 | 1.08 | 1e+03 | 1.08 | memory | 3.13 |
| decode | 4 | 1 | 4.3 | 1.04e+03 | 4.15 | memory | 3.24 |
| decode | 16 | 1 | 17.2 | 1.19e+03 | 14.5 | memory | 3.72 |
| decode | 64 | 1 | 68.9 | 1.79e+03 | 38.4 | memory | 5.6 |
| decode | 256 | 1 | 275 | 4.21e+03 | 65.4 | memory | 13.2 |

At batch 1, decode does about 1 FLOP per byte of weights read, while a T4's ridge point is about 200. Decode is therefore bound by memory bandwidth, not compute: the time per token is roughly the time to stream about 1 GB of weights. The levers that help are:
- **Batching:** one weight read is shared by many sequences, so throughput scales almost for free until the KV cache dominates.
- **Fewer bytes:** INT8/INT4 weights and a smaller KV cache (GQA, quantized KV).
- **Less overhead:** CUDA graphs and fused kernels. At batch 1 the GPU otherwise idles between hundreds of tiny kernel launches per token.

Prefill is compute-bound, so it benefits from efficient attention kernels and large matmuls instead.

## Findings
1. **Small-batch decode on a T4 is launch-bound before it is bandwidth-bound.** Eager batch-1 decode used about 43 GB/s of 320. CUDA graphs (via a fixed-shape static cache) gave 2.0x.
2. **The static cache trades large-batch speed for graph capture.** Attending over the full buffer costs more than it saves once batch x context grows. Attend only over the filled length.
3. **Hand-written kernels only pay off where the compiler can't follow.** The RMSNorm kernel tied Inductor; the INT4 kernel (a format Inductor can't generate) gave 1.5x end to end.
4. **Kernel performance came from profiling, not the first design.** v1 was 2x slower than fp16; split-K, per-group scaling and a GEMV path took it to 1.5x faster.
5. **Quantization accuracy depends on where the outliers are.** Weight-only INT4 cost perplexity 18 -> 22. INT8 with activation quantization broke at `down_proj` outliers until those layers stayed in fp32.

## Layout
```
infopt/model.py               from-scratch decoder, static + dynamic KV cache, HF weight loading
infopt/generate.py            prefill + greedy decode; eager / static / compiled modes
infopt/kernels/               Triton fused add+RMSNorm, PyTorch reference, dispatch
tests/test_correctness.py     cache equivalence, compile parity, Triton parity, HF logit parity
bench/bench_decode.py         latency / throughput / bandwidth sweep (each mode in its own process)
bench/profile_decode.py       torch.profiler tables + Chrome traces
bench/bench_kernel.py         Triton vs eager vs torch.compile, with numerical error
bench/onnx_quant.py           ONNX export, INT8 / INT4 quantization, WikiText-2 perplexity
bench/int8_ablation.py        activation-outlier analysis + mixed-precision INT8 ablation
bench/bench_int4.py           INT4 kernel microbench, end-to-end decode, perplexity
bench/roofline.py             analytic roofline for prefill vs decode
run_all_gpu.sh                full GPU run
notebooks/colab_gpu_run.ipynb one-click Colab T4 run
```

## Run it
```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest -q                      # fast tests (tiny random model)
RUN_HF=1 .venv/bin/python -m pytest -q -k hf       # logit parity vs transformers
cd bench && ../.venv/bin/python bench_decode.py --device cpu --batch-sizes 1,4 --prompt-lens 128 --new-tokens 32 --max-seq-len 256
../.venv/bin/python onnx_quant.py                  # ONNX + quantization (CPU)
```
GPU: open `notebooks/colab_gpu_run.ipynb` in Colab with a T4 runtime, or run `bash run_all_gpu.sh` on any CUDA machine.

## Limitations / next steps
- Greedy decoding with a single shared position per batch (no ragged batches or paged KV cache). Continuous batching with a paged cache, as in vLLM, is the natural next step.
- RoPE scaling (Llama-3.1/3.2) is not implemented; Qwen2.5 and Llama-2-style models work.
- Single device only; tensor parallelism across 2 GPUs is a planned extension.
