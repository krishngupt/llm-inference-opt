### Decode benchmark: Qwen2.5-0.5B on arm, 32 new tokens

| mode | batch | prompt | prefill_ms | decode_p50_ms | decode_p99_ms | tok_per_s | kv_cache_MB | achieved_GBps |
|---|---|---|---|---|---|---|---|---|
| compile-static | 1 | 128 | 137 | 21.3 | 21.9 | 47 | 6.29 | 93.1 |
| compile-static | 4 | 128 | 696 | 103 | 528 | 31.1 | 25.2 | 15.6 |
