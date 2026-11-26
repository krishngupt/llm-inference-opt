### Decode step latency (p50), prompt 512, fp16 vs INT4 on Tesla T4

| mode | batch | fp16_ms_per_step | int4_ms_per_step | speedup | int4_tok_per_s |
|---|---|---|---|---|---|
| eager-static | 1 | 23.5 | 47.1 | 0.499 | 21.2 |
| eager-static | 4 | 24.1 | 47.3 | 0.509 | 84.6 |
| eager-static | 16 | 24.3 | 48 | 0.506 | 334 |
| compile-static | 1 | 8.64 | 16.6 | 0.521 | 60.3 |
| compile-static | 4 | 9.78 | 18.3 | 0.533 | 218 |
| compile-static | 16 | 18.4 | 27.6 | 0.666 | 579 |
| weights streamed / step (MB) | - | 988 | 278 | 3.55 | - |
