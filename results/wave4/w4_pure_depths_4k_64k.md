# Standard Benchmark Report: `Wave 4 Pure-Precision Gold` (hyperion--DeepSeek-V4.1-Flash-1214-lossless)

## 1. Run Configuration
- **Timestamp**: 2026-12-21T15:48:19
- **Device**: Apple M5 Ultra (80-core GPU, 512.0 GiB unified memory, macOS 27.2.1 (26B131))
- **Engine**: `` (branch `?` @ `?`)
- **Model**: `hyperion--DeepSeek-V4.1-Flash-1214-lossless` (``, max_pos=None, quant={})
- **KV Cache Quant**: BF16 | **Speculative / Flags**: default
- **Sampling**: `{"temperature": 0.0, "top_p": null, "top_k": null, "min_p": null}` | **Prefix Caching**: ON

## 2. Speed, Concurrency & Goodput
### Concurrency Sweep — Thinking OFF
- **Goodput (TTFT p95 < 2s & per-stream > 15 tok/s)**: **1 streams**, **0.211 req/s**, 108.11 agg tok/s (112.69 tok/s/stream, TTFT p95 191.67 ms)

| Streams | OK | Per-Stream tok/s (mean / min) | Agg tok/s | Req/s | TTFT p50 / p95 / p99 (ms) | ITL p50 / p95 / p99 (ms) | Peak GPU VRAM (GiB) | SLO |
|---|---|---|---|---|---|---|---|---|
| 1 | 1/1 | 112.69 / 112.69 | **108.11** | 0.211 | 191.67 / 191.67 / 191.67 | 0.02 / 38.95 / 40.38 | 313.58 | PASS |

### Prefill & Decode by Context Depth — Thinking OFF
| Depth | Prompt Tok | Cold Prefill (tok/s) | Cold TTFT (s) | Cached TTFT (s) | Cached Hit % | Decode at Depth (tok/s) | ITL p50 / p95 (ms) | Peak GPU VRAM (GiB) |
|---|---|---|---|---|---|---|---|---|
| 4096 | 3412 | 1811.0 | 1.884 | 0.1173 | 99% | 95.89 | 0.02 / 32.27 | 313.93 |
| 16384 | 13793 | 2386.4 | 5.7799 | 0.1054 | 100% | 100.18 | 0.02 / 36.68 | 315.24 |
| 65536 | 55476 | 2662.2 | 20.8383 | 0.1151 | 100% | 109.77 | 0.01 / 37.74 | 321.62 |

## 4. Hardware & Memory Limits
- **Peak GPU VRAM (In Use)**: 321.62 GiB (Alloc: 322.22 GiB)
- **Peak Server RSS**: None GiB
- **Max Swap Delta**: 0.0 MiB (0 MiB = zero swap spill)
- **OOM / Context Limit Hit**: `[]`

