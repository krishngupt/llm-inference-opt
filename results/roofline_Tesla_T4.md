### Roofline: Qwen2.5-0.5B on Tesla T4 (context 1024, ridge 203 FLOP/B)

| phase | batch | tokens/seq | GFLOPs | MB moved | AI (FLOP/B) | bound | roofline_ms |
|---|---|---|---|---|---|---|---|
| prefill | 1 | 1024 | 1.1e+03 | 1e+03 | 1.1e+03 | compute | 17 |
| prefill | 4 | 1024 | 4.41e+03 | 1.04e+03 | 4.24e+03 | compute | 67.8 |
| decode | 1 | 1 | 1.08 | 1e+03 | 1.08 | memory | 3.13 |
| decode | 4 | 1 | 4.3 | 1.04e+03 | 4.15 | memory | 3.24 |
| decode | 16 | 1 | 17.2 | 1.19e+03 | 14.5 | memory | 3.72 |
| decode | 64 | 1 | 68.9 | 1.79e+03 | 38.4 | memory | 5.6 |
| decode | 256 | 1 | 275 | 4.21e+03 | 65.4 | memory | 13.2 |
