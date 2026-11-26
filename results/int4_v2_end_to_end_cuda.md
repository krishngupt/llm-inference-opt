### Decode step latency (p50), prompt 512, fp16 vs INT4 on Tesla T4

| mode | batch | fp16_ms_per_step | int4_ms_per_step | speedup | int4_tok_per_s |
|---|---|---|---|---|---|
| eager-static | 1 | 23.3 | 52.2 | 0.446 | 19.1 |
| eager-static | 4 | 23.7 | 52 | 0.456 | 77 |
| eager-static | 16 | 30.1 | 52.3 | 0.575 | 306 |
| compile-static | 1 | 8.76 | 10.9 | 0.804 | 91.8 |
| compile-static | 4 | 9.9 | 13.4 | 0.738 | 298 |
| compile-static | 16 | 18.4 | 23.5 | 0.781 | 681 |
| weights streamed / step (MB) | - | 988 | 278 | 3.55 | - |
