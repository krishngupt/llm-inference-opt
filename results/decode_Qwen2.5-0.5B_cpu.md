### Decode benchmark: Qwen2.5-0.5B on arm, 32 new tokens

| mode | batch | prompt | prefill_ms | decode_p50_ms | decode_p99_ms | tok_per_s | kv_cache_MB | achieved_GBps |
|---|---|---|---|---|---|---|---|---|
| eager-dynamic | 1 | 128 | 185 | 26.2 | 29.5 | 37.8 | 3.91 | 74.8 |
| eager-dynamic | 4 | 128 | 400 | 85.2 | 92.7 | 46.8 | 15.6 | 23.3 |
| eager-static | 1 | 128 | 136 | 23.2 | 23.9 | 43 | 6.29 | 85.2 |
| eager-static | 4 | 128 | 408 | 88.4 | 91 | 45.2 | 25.2 | 22.6 |
| compile-static | 1 | 128 | 137 | 21.3 | 21.9 | 47 | 6.29 | 93.1 |
| compile-static | 4 | 128 | 696 | 103 | 528 | 31.1 | 25.2 | 15.6 |
