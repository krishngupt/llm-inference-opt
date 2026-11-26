### INT8 dynamic quantization ablation (4x512 WikiText-2 tokens)

| variant | excluded MatMuls | size_MB | ppl | top1_agree_% |
|---|---|---|---|---|
| fp32 (PyTorch) | 0 | 1.98e+03 | 17.4 | 100 |
| int8 all MatMuls | 0 | 1.06e+03 | 63.2 | 46.5 |
| - attention QK/PV | 48 | 1.06e+03 | 63.2 | 46.5 |
| - attention, lm_head | 49 | 1.47e+03 | 62.4 | 46.3 |
| - attention, lm_head, down_proj | 73 | 1.78e+03 | 18.2 | 86.5 |
| - down_proj only | 24 | 1.37e+03 | 18.5 | 85.4 |
