# Standard Benchmark Report: `hyperion-1214-wave1g-champion` (hyperion--DeepSeek-V4.1-Flash-1214-lossless)

## 1. Run Configuration
- **Timestamp**: 2026-12-16T01:47:59
- **Device**: Apple M5 Ultra (80-core GPU, 512.0 GiB unified memory, macOS 27.2.1 (26B131))
- **Engine**: `` (branch `?` @ `?`)
- **Model**: `hyperion--DeepSeek-V4.1-Flash-1214-lossless` (``, max_pos=None, quant={})
- **KV Cache Quant**: BF16 | **Speculative / Flags**: default
- **Sampling**: `{"temperature": 0.0, "top_p": null, "top_k": null, "min_p": null}` | **Prefix Caching**: ON

## 2. Speed, Concurrency & Goodput
### Concurrency Sweep — Thinking OFF
- **Goodput (TTFT p95 < 2s & per-stream > 15 tok/s)**: none met both SLOs

| Streams | OK | Per-Stream tok/s (mean / min) | Agg tok/s | Req/s | TTFT p50 / p95 / p99 (ms) | ITL p50 / p95 / p99 (ms) | Peak GPU VRAM (GiB) | SLO |
|---|---|---|---|---|---|---|---|---|

### Concurrency Sweep — Thinking ON
- **Goodput (TTFT p95 < 2s & per-stream > 15 tok/s)**: none met both SLOs

| Streams | OK | Per-Stream tok/s (mean / min) | Agg tok/s | Req/s | TTFT p50 / p95 / p99 (ms) | ITL p50 / p95 / p99 (ms) | Peak GPU VRAM (GiB) | SLO |
|---|---|---|---|---|---|---|---|---|

### Prefill & Decode by Context Depth — Thinking OFF
| Depth | Prompt Tok | Cold Prefill (tok/s) | Cold TTFT (s) | Cached TTFT (s) | Cached Hit % | Decode at Depth (tok/s) | ITL p50 / p95 (ms) | Peak GPU VRAM (GiB) |
|---|---|---|---|---|---|---|---|---|
| 0 | 36 | 230.8 | 0.156 | — | — | 91.67 | 0.01 / 34.04 | 402.78 |
| 4096 | 3412 | 4337.5 | 0.7866 | 0.3023 | 99% | 101.03 | 0.01 / 33.82 | 403.36 |
| 8192 | 6845 | 5143.9 | 1.3307 | 0.2875 | 100% | 106.15 | 0.01 / 35.38 | 403.79 |
| 16384 | 13793 | 5515.0 | 2.501 | 0.2936 | 100% | 103.88 | 0.01 / 36.82 | 405.73 |
| 32768 | 27654 | 5682.7 | 4.8664 | 0.3027 | 100% | 105.16 | 0.01 / 35.69 | 411.46 |
| 65536 | 55476 | 5663.4 | 9.7956 | 0.3081 | 100% | 101.57 | 0.01 / 34.44 | 415.13 |
| 131072 | 110799 | 5444.2 | 20.3517 | 0.3105 | 100% | 103.88 | 0.01 / 35.31 | 417.57 |
| 262144 | 221612 | 5092.3 | 43.5193 | 0.3401 | 100% | 93.95 | 0.02 / 35.7 | 421.77 |
| 524288 | 443621 | 4453.9 | 99.6017 | 0.3909 | 100% | 109.03 | 0.01 / 39.32 | 429.83 |
| 1024000 | 866716 | 3572.5 | 242.6104 | 0.5181 | 100% | 102.35 | 0.01 / 36.27 | 433.08 |

### Prefill & Decode by Context Depth — Thinking ON
| Depth | Prompt Tok | Cold Prefill (tok/s) | Cold TTFT (s) | Cached TTFT (s) | Cached Hit % | Decode at Depth (tok/s) | ITL p50 / p95 (ms) | Peak GPU VRAM (GiB) |
|---|---|---|---|---|---|---|---|---|
| 0 | 61 | 325.2 | 0.1875 | — | — | 93.28 | 0.01 / 32.95 | 405.08 |
| 16384 | 13818 | 5461.9 | 2.5299 | 0.2996 | 100% | 96.62 | 0.01 / 34.0 | 409.92 |
| 32768 | 27679 | 5567.5 | 4.9716 | 0.2975 | 100% | 93.17 | 0.01 / 33.09 | 417.0 |
| 65536 | 55501 | 5563.3 | 9.9763 | 0.3023 | 100% | 86.02 | 0.01 / 33.83 | 417.2 |

## 4. Hardware & Memory Limits
- **Peak GPU VRAM (In Use)**: 433.08 GiB (Alloc: 433.16 GiB)
- **Peak Server RSS**: None GiB
- **Max Swap Delta**: 0.0 MiB (0 MiB = zero swap spill)
- **OOM / Context Limit Hit**: `[]`

## 5. Accuracy & Quality
### RULER Long-Context Recall
| Depth | Multi-Needle (4) | Aggregation (3) | Multi-Hop QA | Overall |
|---|---|---|---|---|
| 16384 | 4/4 (100.0%) | 1/3 (near 3/3) | PASS | **77.8%** |
| 32768 | 4/4 (100.0%) | 1/3 (near 3/3) | PASS | **77.8%** |
| 65536 | 4/4 (100.0%) | 0/3 (near 3/3) | PASS | **66.7%** |
| 131072 | 4/4 (100.0%) | 0/3 (near 3/3) | PASS | **66.7%** |

### Perplexity & KL-Divergence: supported=True, PPL=1.0755, mean_NLL=0.07281, KL_vs_base=None, top1_agree=None

### Structured Output & Tool Calling (native grammar: True)
| Mode & Context | JSON Schema Adherence | Tool Calling Adherence |
|---|---|---|
| off_short | 3/3 (100.0%) | 2/2 (100.0%) |
| off_long | 3/3 (100.0%) | 2/2 (100.0%) |
| on_short | 3/3 (100.0%) | 2/2 (100.0%) |
| on_long | 3/3 (100.0%) | 2/2 (100.0%) |

### Spot Checks & Long-Output (4K-8K+) Degeneration Check
- **Spot Checks (Thinking OFF)**: 6/6 passed
- **Spot Checks (Thinking ON)**: 6/6 passed
- **Long Output (Thinking OFF, cap 4096)**: 4096 tok (127.91 tok/s, finish=length), 16-gram repeat=0.0054, max_consec_line=1 -> **PASS**
- **Long Output (Thinking ON, cap 4096)**: 4096 tok (106.68 tok/s, finish=length), 16-gram repeat=0.0, max_consec_line=1 -> **PASS**

