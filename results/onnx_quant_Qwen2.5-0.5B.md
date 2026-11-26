### ONNX Runtime CPU: Qwen2.5-0.5B, perplexity on 8x512 WikiText-2 tokens

| variant | size_MB | ppl_wikitext2 | top1_agree_% | prefill128_ms | prefill512_ms |
|---|---|---|---|---|---|
| pytorch-fp32 | 1.98e+03 | 18 | 100 | 187 | 610 |
| onnx-fp32 | 2.54e+03 | 18 | 100 | 247 | 983 |
| onnx-int8 | 1.06e+03 | 75.2 | 41.8 | 170 | 745 |
| onnx-int4-w | 871 | 21.2 | 74.5 | 377 | 1.12e+03 |
