# Standard Benchmark Report: `Wave 1-H Champion (ENGRAM_RESIDENT=0, 48G S3-FIFO, 5.15x Exact 1M Indexer, RingSlab, gumbel_reject_batch)` (hyperion--DeepSeek-V4.1-Flash-1214-lossless)

## 1. Run Configuration
- **Timestamp**: 2026-12-16T04:08:30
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
| 4096 | 3412 | 3780.3 | 0.9026 | 0.2726 | 99% | 99.89 | 0.01 / 34.58 | 306.29 |
| 8192 | 6845 | 4684.1 | 1.4613 | 0.2649 | 100% | 103.36 | 0.01 / 37.03 | 306.73 |
| 16384 | 13793 | 5151.7 | 2.6774 | 0.2718 | 100% | 107.44 | 0.01 / 38.15 | 307.25 |
| 32768 | 27654 | 4916.5 | 5.6248 | 0.2798 | 100% | 103.87 | 0.01 / 35.04 | 311.04 |
| 65536 | 55476 | 5599.5 | 9.9072 | 0.2771 | 100% | 104.89 | 0.01 / 34.9 | 314.94 |
| 131072 | 110799 | 5569.9 | 19.8924 | 0.279 | 100% | 101.6 | 0.01 / 39.33 | 322.5 |
| 262144 | 221612 | 5378.1 | 41.2061 | 0.2873 | 100% | 100.67 | 0.01 / 39.81 | 322.93 |
| 524288 | 443621 | 4879.6 | 90.9125 | 0.3208 | 100% | 90.98 | 0.01 / 36.45 | 330.54 |
| 1048576 | 887879 | 4089.9 | 217.0917 | 0.3652 | 100% | 98.5 | 0.01 / 35.56 | 335.54 |

### Prefill & Decode by Context Depth — Thinking ON
| Depth | Prompt Tok | Cold Prefill (tok/s) | Cold TTFT (s) | Cached TTFT (s) | Cached Hit % | Decode at Depth (tok/s) | ITL p50 / p95 (ms) | Peak GPU VRAM (GiB) |
|---|---|---|---|---|---|---|---|---|
| 0 | 61 | 346.4 | 0.1761 | — | — | 92.5 | 0.02 / 33.73 | 307.85 |
| 16384 | 13818 | 5247.2 | 2.6334 | 0.2678 | 100% | 86.46 | 0.02 / 33.45 | 310.58 |
| 32768 | 27679 | 5621.7 | 4.9236 | 0.2701 | 100% | 88.99 | 0.02 / 33.51 | 316.59 |
| 65536 | 55501 | 5628.1 | 9.8614 | 0.2695 | 100% | 95.08 | 0.01 / 33.01 | 321.06 |

## 4. Hardware & Memory Limits
- **Peak GPU VRAM (In Use)**: 335.54 GiB (Alloc: 335.62 GiB)
- **Peak Server RSS**: None GiB
- **Max Swap Delta**: 0.0 MiB (0 MiB = zero swap spill)
- **OOM / Context Limit Hit**: `[]`

## 5. Accuracy & Quality
### RULER Long-Context Recall
| Depth | Multi-Needle (4) | Aggregation (3) | Multi-Hop QA | Overall |
|---|---|---|---|---|
| 16384 | 4/4 (100.0%) | 0/3 (near 3/3) | PASS | **66.7%** |
| 32768 | 4/4 (100.0%) | 1/3 (near 3/3) | PASS | **77.8%** |
| 65536 | 4/4 (100.0%) | 0/3 (near 3/3) | PASS | **66.7%** |
| 131072 | 4/4 (100.0%) | 0/3 (near 3/3) | PASS | **66.7%** |

### Perplexity & KL-Divergence: supported=True, PPL=1.0698, mean_NLL=0.06748, KL_vs_base=None, top1_agree=None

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
- **Long Output (Thinking OFF, cap 4096)**: 4096 tok (127.13 tok/s, finish=length), 16-gram repeat=0.0054, max_consec_line=1 -> **PASS**
- **Long Output (Thinking ON, cap 4096)**: 4096 tok (121.41 tok/s, finish=length), 16-gram repeat=0.0229, max_consec_line=1 -> **PASS**

