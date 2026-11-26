### Decode benchmark: Qwen2.5-0.5B on arm, 32 new tokens

| mode | batch | prompt | prefill_ms | decode_p50_ms | decode_p99_ms | tok_per_s | kv_cache_MB | achieved_GBps |
|---|---|---|---|---|---|---|---|---|
| eager-static | 1 | 128 | 136 | 23.2 | 23.9 | 43 | 6.29 | 85.2 |
| eager-static | 4 | 128 | 408 | 88.4 | 91 | 45.2 | 25.2 | 22.6 |
