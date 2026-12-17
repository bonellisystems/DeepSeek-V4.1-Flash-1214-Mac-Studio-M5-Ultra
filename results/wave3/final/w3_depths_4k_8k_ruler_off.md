# Standard Benchmark Report: `wave3-4k-8k-ruler` (hyperion--DeepSeek-V4.1-Flash-1214-lossless)

## 1. Run Configuration
- **Timestamp**: 2026-12-17T12:46:51
- **Device**: Apple M5 Ultra (80-core GPU, 512.0 GiB unified memory, macOS 27.2.1 (26B131))
- **Engine**: `` (branch `?` @ `?`)
- **Model**: `hyperion--DeepSeek-V4.1-Flash-1214-lossless` (``, max_pos=None, quant={})
- **KV Cache Quant**: BF16 | **Speculative / Flags**: default
- **Sampling**: `{"temperature": 0.0, "top_p": null, "top_k": null, "min_p": null}` | **Prefix Caching**: ON

## 2. Speed, Concurrency & Goodput
### Concurrency Sweep — Thinking OFF
- **Goodput (TTFT p95 < 2s & per-stream > 15 tok/s)**: **1 streams**, **0.215 req/s**, 110.25 agg tok/s (114.69 tok/s/stream, TTFT p95 177.39 ms)

| Streams | OK | Per-Stream tok/s (mean / min) | Agg tok/s | Req/s | TTFT p50 / p95 / p99 (ms) | ITL p50 / p95 / p99 (ms) | Peak GPU VRAM (GiB) | SLO |
|---|---|---|---|---|---|---|---|---|
| 1 | 1/1 | 114.69 / 114.69 | **110.25** | 0.215 | 177.39 / 177.39 / 177.39 | 0.02 / 37.3 / 38.67 | 304.89 | PASS |

### Prefill & Decode by Context Depth — Thinking OFF
| Depth | Prompt Tok | Cold Prefill (tok/s) | Cold TTFT (s) | Cached TTFT (s) | Cached Hit % | Decode at Depth (tok/s) | ITL p50 / p95 (ms) | Peak GPU VRAM (GiB) |
|---|---|---|---|---|---|---|---|---|
| 4096 | 3412 | 3650.4 | 0.9347 | 0.114 | 99% | 102.67 | 0.02 / 35.44 | 305.52 |
| 8192 | 6845 | 4631.2 | 1.478 | 0.1026 | 100% | 102.34 | 0.02 / 35.35 | 306.92 |

## 4. Hardware & Memory Limits
- **Peak GPU VRAM (In Use)**: 306.92 GiB (Alloc: 307.38 GiB)
- **Peak Server RSS**: None GiB
- **Max Swap Delta**: 0.0 MiB (0 MiB = zero swap spill)
- **OOM / Context Limit Hit**: `[]`

## 5. Accuracy & Quality
### RULER Long-Context Recall
| Depth | Multi-Needle (4) | Aggregation (3) | Multi-Hop QA | Overall |
|---|---|---|---|---|
| 16384 | 4/4 (100.0%) | 0/3 (near 2/3) | PASS | **66.7%** |
| 32768 | 4/4 (100.0%) | 1/3 (near 3/3) | PASS | **77.8%** |
| 65536 | 4/4 (100.0%) | 0/3 (near 3/3) | PASS | **66.7%** |
| 131072 | 4/4 (100.0%) | 0/3 (near 3/3) | PASS | **66.7%** |

### Perplexity & KL-Divergence: supported=True, PPL=1.0698, mean_NLL=0.06748, KL_vs_base=None, top1_agree=None

### Structured Output & Tool Calling (native grammar: True)
| Mode & Context | JSON Schema Adherence | Tool Calling Adherence |
|---|---|---|
| off_short | 3/3 (100.0%) | 2/2 (100.0%) |
| off_long | 3/3 (100.0%) | 2/2 (100.0%) |

### Spot Checks & Long-Output (4K-8K+) Degeneration Check
- **Spot Checks (Thinking OFF)**: 6/6 passed
- **Long Output (Thinking OFF, cap 4096)**: 4096 tok (127.18 tok/s, finish=length), 16-gram repeat=0.0, max_consec_line=1 -> **PASS**

