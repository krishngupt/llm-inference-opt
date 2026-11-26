### Decode step latency (p50), prompt 512, fp16 vs INT4 on Tesla T4

| mode | batch | fp16_ms_per_step | int4_ms_per_step | speedup | int4_tok_per_s |
|---|---|---|---|---|---|
| eager-static | 1 | 25.4 | 50.2 | 0.507 | 19.9 |
| eager-static | 4 | 25.4 | 53.9 | 0.471 | 74.2 |
| eager-static | 16 | 24.9 | 55 | 0.453 | 291 |
| compile-static | 1 | 8.92 | 5.9 | 1.51 | 169 |
| compile-static | 4 | 9.81 | 13.6 | 0.721 | 294 |
| compile-static | 16 | 18.9 | 24 | 0.786 | 665 |
| weights streamed / step (MB) | - | 988 | 278 | 3.55 | - |
