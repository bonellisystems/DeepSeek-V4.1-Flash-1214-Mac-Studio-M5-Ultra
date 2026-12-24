# Standard Benchmark Report: `w5_primary` (hyperion--DeepSeek-V4.1-Flash-1214-lossless)

## 1. Run Configuration
- **Timestamp**: 2026-12-23T08:51:55
- **Device**: Apple M5 Ultra (80-core GPU, 512.0 GiB unified memory, macOS 27.2.1 (26B131))
- **Engine**: `` (branch `?` @ `?`)
- **Model**: `hyperion--DeepSeek-V4.1-Flash-1214-lossless` (``, max_pos=None, quant={})
- **KV Cache Quant**: BF16 | **Speculative / Flags**: default
- **Sampling**: `{"temperature": 0.0, "top_p": null, "top_k": null, "min_p": null}` | **Prefix Caching**: ON

## 2. Speed, Concurrency & Goodput
### Concurrency Sweep — Thinking OFF
- **Goodput (TTFT p95 < 2s & per-stream > 15 tok/s)**: **1 streams**, **0.212 req/s**, 108.51 agg tok/s (113.15 tok/s/stream, TTFT p95 196.38 ms)

| Streams | OK | Per-Stream tok/s (mean / min) | Agg tok/s | Req/s | TTFT p50 / p95 / p99 (ms) | ITL p50 / p95 / p99 (ms) | Peak GPU VRAM (GiB) | SLO |
|---|---|---|---|---|---|---|---|---|
| 1 | 1/1 | 113.15 / 113.15 | **108.51** | 0.212 | 196.38 / 196.38 / 196.38 | 0.01 / 38.51 / 39.47 | 317.79 | PASS |

### Prefill & Decode by Context Depth — Thinking OFF
| Depth | Prompt Tok | Cold Prefill (tok/s) | Cold TTFT (s) | Cached TTFT (s) | Cached Hit % | Decode at Depth (tok/s) | ITL p50 / p95 (ms) | Peak GPU VRAM (GiB) |
|---|---|---|---|---|---|---|---|---|
| 4096 | 3412 | 1820.3 | 1.8744 | 0.1101 | 99% | 91.22 | 0.02 / 34.38 | 318.43 |
| 8192 | 6845 | 3390.7 | 2.0188 | 0.0999 | 100% | 105.89 | 0.01 / 35.51 | 320.2 |
| 16384 | 13793 | 3843.5 | 3.5886 | 0.1038 | 100% | 104.46 | 0.01 / 37.36 | 322.43 |
| 32768 | 27654 | 4192.9 | 6.5954 | 0.111 | 100% | 100.97 | 0.01 / 38.67 | 327.06 |
| 65536 | 55476 | 4854.9 | 11.4269 | 0.1135 | 100% | 100.1 | 0.01 / 38.23 | 328.42 |
| 131072 | 110799 | 4849.4 | 22.8479 | 0.1135 | 100% | 97.77 | 0.01 / 37.61 | 333.36 |
| 262144 | 221612 | 4709.5 | 47.0563 | 0.1334 | 100% | 91.54 | 0.01 / 37.74 | 335.4 |
| 524288 | 443621 | 4506.2 | 98.4461 | 0.1561 | 100% | 84.87 | 0.01 / 39.6 | 336.71 |
| 1048576 | 887879 | 4069.7 | 218.1696 | 0.2256 | 100% | 77.67 | 0.01 / 44.28 | 341.11 |

## 5. Accuracy & Quality
### RULER Long-Context Recall
| Depth | Multi-Needle (4) | Aggregation (3) | Multi-Hop QA | Overall |
|---|---|---|---|---|
| 16384 | 4/4 (100.0%) | 0/3 (near 2/3) | PASS | **66.7%** |
| 32768 | 4/4 (100.0%) | 0/3 (near 1/3) | PASS | **66.7%** |
| 65536 | 4/4 (100.0%) | 0/3 (near 1/3) | PASS | **66.7%** |
| 131072 | 4/4 (100.0%) | 0/3 (near 0/3) | PASS | **66.7%** |

### Perplexity & KL-Divergence: supported=True, PPL=1.0767, mean_NLL=0.07392, KL_vs_base=None, top1_agree=None

### Structured Output & Tool Calling (native grammar: True)
| Mode & Context | JSON Schema Adherence | Tool Calling Adherence |
|---|---|---|
| off_short | 3/3 (100.0%) | 2/2 (100.0%) |
| off_long | 3/3 (100.0%) | 2/2 (100.0%) |

### Spot Checks & Long-Output (4K-8K+) Degeneration Check
- **Spot Checks (Thinking OFF)**: 6/6 passed
- **Long Output (Thinking OFF, cap 4096)**: 4096 tok (124.28 tok/s, finish=length), 16-gram repeat=0.0, max_consec_line=1 -> **PASS**

