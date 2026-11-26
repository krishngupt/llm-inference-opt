### Decode benchmark: Qwen2.5-0.5B on arm, 32 new tokens

| mode | batch | prompt | prefill_ms | decode_p50_ms | decode_p99_ms | tok_per_s | kv_cache_MB | achieved_GBps |
|---|---|---|---|---|---|---|---|---|
| eager-dynamic | 1 | 128 | 185 | 26.2 | 29.5 | 37.8 | 3.91 | 74.8 |
| eager-dynamic | 4 | 128 | 400 | 85.2 | 92.7 | 46.8 | 15.6 | 23.3 |
