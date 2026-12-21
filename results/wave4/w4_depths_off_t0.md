# Standard Benchmark Report: `wave4-off-t0-depths` (hyperion--DeepSeek-V4.1-Flash-1214-lossless)

## 1. Run Configuration
- **Timestamp**: 2026-12-21T01:44:17
- **Device**: Apple M5 Ultra (80-core GPU, 512.0 GiB unified memory, macOS 27.2.1 (26B131))
- **Engine**: `` (branch `?` @ `?`)
- **Model**: `hyperion--DeepSeek-V4.1-Flash-1214-lossless` (``, max_pos=None, quant={})
- **KV Cache Quant**: BF16 | **Speculative / Flags**: default
- **Sampling**: `{"temperature": 0.0, "top_p": null, "top_k": null, "min_p": null}` | **Prefix Caching**: ON

## 2. Speed, Concurrency & Goodput
### Concurrency Sweep — Thinking OFF
- **Goodput (TTFT p95 < 2s & per-stream > 15 tok/s)**: **1 streams**, **0.213 req/s**, 109.21 agg tok/s (113.84 tok/s/stream, TTFT p95 189.31 ms)

| Streams | OK | Per-Stream tok/s (mean / min) | Agg tok/s | Req/s | TTFT p50 / p95 / p99 (ms) | ITL p50 / p95 / p99 (ms) | Peak GPU VRAM (GiB) | SLO |
|---|---|---|---|---|---|---|---|---|
| 1 | 1/1 | 113.84 / 113.84 | **109.21** | 0.213 | 189.31 / 189.31 / 189.31 | 0.01 / 38.03 / 39.51 | 313.31 | PASS |

### Prefill & Decode by Context Depth — Thinking OFF
| Depth | Prompt Tok | Cold Prefill (tok/s) | Cold TTFT (s) | Cached TTFT (s) | Cached Hit % | Decode at Depth (tok/s) | ITL p50 / p95 (ms) | Peak GPU VRAM (GiB) |
|---|---|---|---|---|---|---|---|---|
| 4096 | 3412 | 2011.0 | 1.6967 | 0.1182 | 99% | 103.38 | 0.02 / 34.12 | 313.97 |
| 8192 | 6845 | 3424.1 | 1.9991 | 0.1072 | 100% | 102.5 | 0.02 / 34.93 | 315.23 |
| 16384 | 13793 | 4184.1 | 3.2965 | 0.1102 | 100% | 108.05 | 0.01 / 37.98 | 318.25 |
| 32768 | 27654 | 4375.6 | 6.3201 | 0.1166 | 100% | 101.2 | 0.01 / 38.04 | 325.66 |
| 65536 | 55476 | 5005.5 | 11.083 | 0.12 | 100% | 105.4 | 0.02 / 35.9 | 330.63 |
| 131072 | 110799 | 4165.3 | 26.6002 | 0.1172 | 100% | 106.08 | 0.02 / 37.78 | 338.89 |
| 262144 | 221612 | 4417.6 | 50.1652 | 0.1421 | 100% | 100.66 | 0.02 / 38.38 | 339.22 |
| 524288 | 443621 | 3970.0 | 111.7432 | 0.1497 | 100% | 99.2 | 0.02 / 37.09 | 342.8 |
| 1048576 | 887879 | 3465.5 | 256.2025 | 12.3621 | 100% | 63.18 | 0.02 / 36.83 | 345.1 |

## 4. Hardware & Memory Limits
- **Peak GPU VRAM (In Use)**: 345.1 GiB (Alloc: 345.73 GiB)
- **Peak Server RSS**: None GiB
- **Max Swap Delta**: 0.0 MiB (0 MiB = zero swap spill)
- **OOM / Context Limit Hit**: `[]`

## 5. Accuracy & Quality
### RULER Long-Context Recall
| Depth | Multi-Needle (4) | Aggregation (3) | Multi-Hop QA | Overall |
|---|---|---|---|---|
| 16384 | 4/4 (100.0%) | 0/3 (near 3/3) | PASS | **66.7%** |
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
- **Long Output (Thinking OFF, cap 4096)**: 4096 tok (124.47 tok/s, finish=length), 16-gram repeat=0.0, max_consec_line=1 -> **PASS**

