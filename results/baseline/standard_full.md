# Standard Benchmark Report: `hyperion-1214-w1-baseline-lossless` (hyperion--DeepSeek-V4.1-Flash-1214-lossless)

## 1. Run Configuration
- **Timestamp**: 2026-12-15T12:13:53
- **Device**: Apple M5 Ultra (80-core GPU, 512.0 GiB unified memory, macOS 27.2.1 (26B131))
- **Engine**: `` (branch `?` @ `?`)
- **Model**: `hyperion--DeepSeek-V4.1-Flash-1214-lossless` (``, max_pos=None, quant={})
- **KV Cache Quant**: BF16 | **Speculative / Flags**: default
- **Sampling**: `{"temperature": 0.0, "top_p": null, "top_k": null, "min_p": null}` | **Prefix Caching**: ON

## 2. Speed, Concurrency & Goodput
### Concurrency Sweep — Thinking OFF
- **Goodput (TTFT p95 < 2s & per-stream > 15 tok/s)**: **8 streams**, **0.271 req/s**, 138.91 agg tok/s (18.68 tok/s/stream, TTFT p95 1852.6 ms)

| Streams | OK | Per-Stream tok/s (mean / min) | Agg tok/s | Req/s | TTFT p50 / p95 / p99 (ms) | ITL p50 / p95 / p99 (ms) | Peak GPU VRAM (GiB) | SLO |
|---|---|---|---|---|---|---|---|---|
| 1 | 1/1 | 92.58 / 92.58 | **88.36** | 0.173 | 269.78 / 269.78 / 269.78 | 0.02 / 38.54 / 40.64 | 304.8 | PASS |
| 4 | 4/4 | 35.35 / 33.84 | **130.46** | 0.255 | 479.03 / 805.13 / 834.66 | 0.01 / 112.58 / 120.59 | 305.72 | PASS |
| 8 | 8/8 | 18.68 / 17.84 | **138.91** | 0.271 | 968.54 / 1852.6 / 1931.3 | 0.01 / 210.86 / 229.42 | 307.03 | PASS |
| 16 | 16/16 | 9.36 / 9.04 | **141.67** | 0.277 | 2125.1 / 4864.52 / 5168.45 | 106.28 / 110.72 / 400.36 | 305.42 | FAIL |

### Concurrency Sweep — Thinking ON
- **Goodput (TTFT p95 < 2s & per-stream > 15 tok/s)**: **4 streams**, **0.135 req/s**, 138.58 agg tok/s (39.33 tok/s/stream, TTFT p95 990.08 ms)

| Streams | OK | Per-Stream tok/s (mean / min) | Agg tok/s | Req/s | TTFT p50 / p95 / p99 (ms) | ITL p50 / p95 / p99 (ms) | Peak GPU VRAM (GiB) | SLO |
|---|---|---|---|---|---|---|---|---|
| 1 | 1/1 | 121.81 / 121.81 | **117.91** | 0.115 | 280.6 / 280.6 / 280.6 | 0.01 / 39.18 / 40.72 | 304.82 | PASS |
| 4 | 4/4 | 39.33 / 35.16 | **138.58** | 0.135 | 590.77 / 990.08 / 1026.66 | 0.01 / 116.91 / 127.5 | 305.85 | PASS |
| 8 | 8/8 | 21.21 / 19.52 | **150.59** | 0.147 | 1197.75 / 2357.6 / 2470.52 | 0.01 / 218.49 / 243.23 | 306.88 | FAIL |
| 16 | 16/16 | 8.99 / 8.79 | **139.5** | 0.136 | 2721.5 / 6092.32 / 6448.1 | 107.59 / 208.56 / 302.65 | 305.62 | FAIL |

### Prefill & Decode by Context Depth — Thinking OFF
| Depth | Prompt Tok | Cold Prefill (tok/s) | Cold TTFT (s) | Cached TTFT (s) | Cached Hit % | Decode at Depth (tok/s) | ITL p50 / p95 (ms) | Peak GPU VRAM (GiB) |
|---|---|---|---|---|---|---|---|---|
| 0 | 36 | 200.1 | 0.1799 | — | — | 94.92 | 0.01 / 34.83 | 304.76 |
| 4096 | 3412 | 3542.8 | 0.9631 | 0.2908 | 99% | 104.16 | 0.01 / 38.56 | 305.42 |
| 8192 | 6845 | 4304.0 | 1.5904 | 0.2779 | 100% | 105.22 | 0.01 / 38.16 | 306.09 |
| 16384 | 13793 | 4611.4 | 2.991 | 0.2812 | 100% | 100.84 | 0.01 / 36.74 | 306.64 |
| 32768 | 27654 | 4771.5 | 5.7957 | 0.2895 | 100% | 98.05 | 0.01 / 36.07 | 308.85 |
| 65536 | 55476 | 5198.0 | 10.6726 | 0.2934 | 100% | 100.3 | 0.01 / 38.09 | 315.95 |
| 131072 | 110799 | 5132.6 | 21.5871 | 0.2984 | 100% | 96.45 | 0.01 / 38.73 | 320.03 |
| 262144 | 221612 | 5108.5 | 43.3813 | 0.3224 | 100% | 101.24 | 0.01 / 38.66 | 321.75 |
| 524288 | 443621 | 4655.0 | 95.3 | 0.3551 | 100% | 97.46 | 0.02 / 37.63 | 329.62 |
| 1024000 | 866716 | 4062.9 | 213.3236 | 215.8509 | 0% | 91.61 | 0.02 / 41.67 | 327.02 |

### Prefill & Decode by Context Depth — Thinking ON
| Depth | Prompt Tok | Cold Prefill (tok/s) | Cold TTFT (s) | Cached TTFT (s) | Cached Hit % | Decode at Depth (tok/s) | ITL p50 / p95 (ms) | Peak GPU VRAM (GiB) |
|---|---|---|---|---|---|---|---|---|
| 0 | 61 | 220.9 | 0.2761 | — | — | 91.5 | 0.01 / 34.22 | 304.71 |
| 16384 | 13818 | 4600.7 | 3.0035 | 0.2881 | 100% | 87.44 | 0.02 / 34.97 | 306.65 |
| 32768 | 27679 | 4619.2 | 5.9921 | 0.2889 | 100% | 86.4 | 0.02 / 34.44 | 312.3 |
| 65536 | 55501 | 5156.2 | 10.764 | 0.2888 | 100% | 82.46 | 0.02 / 34.44 | 317.32 |

## 4. Hardware & Memory Limits
- **Peak GPU VRAM (In Use)**: 329.71 GiB (Alloc: 329.79 GiB)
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

### Perplexity & KL-Divergence: supported=True, PPL=1.0697, mean_NLL=0.06738, KL_vs_base=None, top1_agree=None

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
- **Long Output (Thinking OFF, cap 4096)**: 4096 tok (120.15 tok/s, finish=length), 16-gram repeat=0.0, max_consec_line=1 -> **PASS**
- **Long Output (Thinking ON, cap 4096)**: 4096 tok (107.58 tok/s, finish=length), 16-gram repeat=0.0024, max_consec_line=1 -> **PASS**

