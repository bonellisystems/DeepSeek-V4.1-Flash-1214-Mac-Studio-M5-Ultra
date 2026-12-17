# Standard Benchmark Report: `wave3-off-t0-depths` (hyperion--DeepSeek-V4.1-Flash-1214-lossless)

## 1. Run Configuration
- **Timestamp**: 2026-12-17T02:27:16
- **Device**: Apple M5 Ultra (80-core GPU, 512.0 GiB unified memory, macOS 27.2.1 (26B131))
- **Engine**: `` (branch `?` @ `?`)
- **Model**: `hyperion--DeepSeek-V4.1-Flash-1214-lossless` (``, max_pos=None, quant={})
- **KV Cache Quant**: BF16 | **Speculative / Flags**: default
- **Sampling**: `{"temperature": 0.0, "top_p": null, "top_k": null, "min_p": null}` | **Prefix Caching**: ON

## 2. Speed, Concurrency & Goodput
### Concurrency Sweep — Thinking OFF
- **Goodput (TTFT p95 < 2s & per-stream > 15 tok/s)**: **1 streams**, **0.220 req/s**, 112.74 agg tok/s (117.25 tok/s/stream, TTFT p95 173.1 ms)

| Streams | OK | Per-Stream tok/s (mean / min) | Agg tok/s | Req/s | TTFT p50 / p95 / p99 (ms) | ITL p50 / p95 / p99 (ms) | Peak GPU VRAM (GiB) | SLO |
|---|---|---|---|---|---|---|---|---|
| 1 | 1/1 | 117.25 / 117.25 | **112.74** | 0.220 | 173.1 / 173.1 / 173.1 | 0.02 / 37.39 / 38.92 | 306.55 | PASS |

### Prefill & Decode by Context Depth — Thinking OFF
| Depth | Prompt Tok | Cold Prefill (tok/s) | Cold TTFT (s) | Cached TTFT (s) | Cached Hit % | Decode at Depth (tok/s) | ITL p50 / p95 (ms) | Peak GPU VRAM (GiB) |
|---|---|---|---|---|---|---|---|---|
| 16384 | 13793 | 4741.3 | 2.9091 | 0.108 | 100% | 105.19 | 0.02 / 34.44 | 308.48 |
| 32768 | 27654 | 5399.6 | 5.1215 | 0.1109 | 100% | 106.39 | 0.02 / 37.68 | 311.8 |
| 65536 | 55476 | 5500.4 | 10.0859 | 0.1148 | 100% | 112.91 | 0.01 / 35.09 | 318.3 |
| 131072 | 110799 | 5408.2 | 20.4873 | 0.1143 | 100% | 105.41 | 0.01 / 36.34 | 325.97 |
| 262144 | 221612 | 5241.7 | 42.2788 | 0.1253 | 100% | 96.12 | 0.01 / 37.22 | 328.26 |
| 524288 | 443621 | 4745.6 | 93.4799 | 0.1359 | 100% | 99.62 | 0.01 / 37.55 | 332.08 |
| 1048576 | 887879 | 3819.5 | 232.4594 | 0.1581 | 100% | 97.54 | 0.01 / 36.85 | 337.16 |

