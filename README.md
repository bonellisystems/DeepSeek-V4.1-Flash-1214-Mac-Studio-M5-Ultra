# Project Hyperion M5 (Codename — Private · Wave 1 Baseline)

> **Status:** Private **Wave 1 Pure Lossless Baseline** for official **`deepseek-ai/DeepSeek-V4.1-Flash-1214`** (`552B` MoE + `196.6B` Engram + `14.2B` 3-layer DSpark MTP + Vision) on a single **Apple Mac Studio M5 Ultra (`512 GiB` Unified Memory · `1.2 TB/s` LPDDR5X · 80-core Apple10 Metal 4.1 NAX · 36-core CPU)**.
>
> **Wave Policy:** Strictly **1 Wave number per `git push`** (`Wave 1`, `Wave 2`, ...); internal sub-iterations before a push use `Wave N-A` → `Wave N-Z`. Repo will be renamed once our optimized engine & pack are ready to go public.

---

## 1. Wave 1 Pure Lossless Baseline Summary (Before Optimizations, Excl. VulcanBench)

**Locked Baseline Stack (Zero Requantization Anywhere):**
- **Weights:** `hyperion--DeepSeek-V4.1-Flash-1214-lossless` built in **`0.6s`** via [scripts/dsv41_1214_lossless_pack.py](scripts/dsv41_1214_lossless_pack.py) (`+521 MiB` disk via APFS CoW clones; `CHECK PASS`: 355 FP8 grids expanded exact, 47,232 MXFP4 scales relabeled exact, 2 raw `94.56 GiB` FP8 Engram shards symlinked untouched for `0 GiB` GPU Engram wired RAM, `model-engram-proj.safetensors` extracted for the 8 tiny GPU Engram projections, 190/190 byte spot-checks identical).
- **Engine:** `ddalcu/mlx-serve 26.11.4` (`MLX 0.33.0`, Metal 4 NAX + PR #1785 `PrecompiledGraph` C/C++ API staged) + `nvfp4_ds41` plugin (with `fuse.zig` fix keeping `mxfp8_qmm=true` when Engram streams from SSD).
- **Baseline Launch Flags:** `NVFP4_DS41_PRECISION=lossless NVFP4_DS41_HEAD8=0 NVFP4_DS41_PF_INT8=0 NVFP4_DS41_ENGRAM_RESIDENT=0 NVFP4_DS41_ENGRAM_LRU_MB=16384 --no-vision --no-pld --max-concurrent 128 --warmup-full` (100% pure dense BF16 LM head, 100% exact MXFP8 trunk prefill, 100% honest copy-free DSpark MTP, `303.24 GiB` resident, `191.6 GiB` free RAM, **`0.00M` swap** across 6+ hours of sustained benchmarking).

### A. OpenLLMs Intelligence Index v1 (`--tier 1`, `1,108` Exact Items, Pure `d=1`, `--effort high`, `temp=1.0, top_p=1.0`, `c=8`)

Receipt: [results/baseline/iq_v1_high.json](results/baseline/iq_v1_high.json)

| Pillar | Items | Wave 1 Baseline (`d=1`) | Stderr | Wall / Comp `tok/s` | Telemetry (`leaks / empty / cut / err`) |
|---|---:|---:|---:|---:|---|
| **AIME 2025** | `30` | **`100.00%`** (`30/30`) | `±0.00%` | `6,946s` (`21.3 t/s`) | `0 / 0 / 0 / 0` |
| **HumanEval-164 Rush** | `164` | **`99.39%`** (`163/164`) | `±0.61%` | `629s` (`108.3 t/s`) | `0 / 0 / 0 / 0` |
| **IFEval Strict** | `200` | **`97.95%`** | `±1.83%` | `16,587s` (`20.6 t/s`) | `0 / 0 / 0 / 0` |
| **AIME 2026** | `30` | **`96.67%`** (`29/30`) | `±3.33%` | `6,862s` (`21.8 t/s`) | `0 / 1 / 1 / 0` *(1 cut at `20,480` cap)* |
| **GPQA Diamond** | `198` | **`88.89%`** (`176/198`) | `±2.24%` | `18,307s` (`43.4 t/s`) | `0 / 6 / 6 / 0` *(6 cut at `20,480` cap)* |
| **MMLU-Pro** | `200` | **`88.50%`** (`177/200`) | `±2.26%` | `16,201s` (`13.6 t/s`) | `0 / 0 / 0 / 0` |
| **BFCL v3 Tools** | `256` | **`81.64%`** (`209/256`) | `±2.42%` | `16,496s` (`3.9 t/s`) | `0 / 0 / 0 / 0` |
| **APPS-Competition (`tb=64K`)** | `30` | **`70.00%`** (`21/30`) | `±8.51%` | `8,956s` (`39.8 t/s`) | `0 / 9 / 9 / 0` *(9 cut at `20,480` cap)* |
| **Composite IQ v1 (7 Pillars)** | **`1,108`** | **`89.24 / 100`** | — | **`315.63 min`** (`2.50M` tok, `113.1 t/s`) | **`0` leaks · `0` errors · `0.00M` swap** |

> **Key Baseline Finding:** All `16` empty/truncated items (`9` APPS, `6` GPQA, `1` AIME 2026) hit the OpenAI request `--max-tokens 20480` ceiling mid-`</think>`. Raising `--max-tokens` to `65536` alone unlocks significant un-truncated `d=1` intelligence headroom on APPS, GPQA, and `60/60` AIME.

### B. Long-Context Prefill (`0K → 1M`), Warm TTFT, Decode & Recall (`standard_bench.py`)

Receipts: [results/baseline/standard_full.json](results/baseline/standard_full.json) · [results/baseline/standard_full.md](results/baseline/standard_full.md)

| Context Depth (Real Tokens) | Cold Prefill (`tok/s`) | Cold TTFT | Warm TTFT (Hit) | Decode (`tok/s`) | Peak VRAM |
|---:|---:|---:|---:|---:|---:|
| **`4K`** (`3,412t`) | `3,542.8` | `0.96s` | `290.8 ms` (`99%`) | `104.2` | `305.4 GiB` |
| **`8K`** (`6,845t`) | `4,304.0` | `1.59s` | `277.9 ms` (`100%`) | `105.2` | `306.1 GiB` |
| **`16K`** (`13,793t`) | `4,611.4` | `2.99s` | `281.2 ms` (`100%`) | `100.8` | `306.6 GiB` |
| **`32K`** (`27,654t`) | `4,771.5` | `5.80s` | `289.5 ms` (`100%`) | `98.1` | `308.9 GiB` |
| **`64K`** (`55,476t`) | **`5,198.0`** | `10.67s` | `293.4 ms` (`100%`) | `100.3` | `316.0 GiB` |
| **`128K`** (`110,799t`) | **`5,132.6`** | `21.59s` | `298.4 ms` (`100%`) | `96.5` | `320.0 GiB` |
| **`256K`** (`221,612t`) | **`5,108.5`** | `43.38s` | `322.4 ms` (`100%`) | `101.2` | `321.8 GiB` |
| **`512K`** (`443,621t`) | `4,655.0` | `95.30s` | **`355.1 ms`** (`100%`, `1.25M t/s`) | `97.5` | `329.6 GiB` |
| **`1M`** (`866,716t`) | **`4,062.9`** | `213.32s` | cache miss (`>2 GiB` cap) | **`91.6`** | **`327.0 GiB`** |

- **RULER Multi-Needle (`16K / 32K / 64K / 128K`):** **`16/16 (100%)`** Multi-Needle · **`4/4 (100%)`** QA · `12/12` near-AGG
- **Struct / Tools / Spot / 4K Stability:** **`12/12`** JSON · **`8/8`** Tools · **`12/12`** Spot · `4K` PASS (`rep16=0.0` OFF / `0.0024` ON) · Reference PPL = **`1.0697`** (`n=384`)

### C. Solo `c=1` 5-Workloads (`--no-pld` Copy-Free DSpark) & Tool Audit

Receipts: [results/baseline/c1_five_workloads.json](results/baseline/c1_five_workloads.json) · [results/baseline/tool_audit.json](results/baseline/tool_audit.json)

| Workload | Thinking OFF (`tok/s`) | Thinking ON `low` (`tok/s`) | Thinking ON `max` (`tok/s`) | Median TTFT | Validation |
|---|---:|---:|---:|---:|---|
| **Agentic** | `~139.8` *(wall-time; SSE batch emit)* | **`126.3`** | **`140.2`** | `21 ms` warm | `9/9` valid tools · `0` leaks |
| **Code** | **`114.4`** | `92.3` | `90.9` | `22 ms` | `0` leaks |
| **Chat** | `84.3` | **`87.1`** | `81.9` | `22 ms` | `0` leaks |
| **Prose** | `61.8` | **`70.0`** | `69.8` | `21 ms` | `0` leaks |
| **JSON** | `60.1` | `59.0` | `59.4` | `33 ms` | `9/9` valid JSON *(grammar disables DSpark)* |

- **`tool_audit.py --thinking-both`:** **`6/7 PASSED`**, **`0` DSML leaks** (OpenAI multi-turn OFF & ON, parallel tools, SSE streaming OFF & ON, Anthropic `/v1/messages`, named tool, and JSON schema all PASS; only `tool_choice="required"` failed with `n_calls=0`).

### D. Goodput SLO Concurrency Ladder (`bench_concurrency.py`) & Apple Silicon Thermals

Receipts: [results/baseline/concurrency_slo.json](results/baseline/concurrency_slo.json) · [results/baseline/thermal_summary.json](results/baseline/thermal_summary.json)

| Concurrency | ok / err | Aggregate `tok/s` | Per-Stream (`dec`) | p50 / p95 TTFT | SLO |
|---:|---:|---:|---:|---:|---|
| `c=1` | `1/1` (`0`) | `126.1` | `126.1` (`138.9`) | `0.19s / 0.19s` | PASS |
| `c=4` | `4/4` (`0`) | `150.6` | `37.7` (`40.6`) | `0.32s / 0.64s` | PASS |
| **`c=8`** | **`8/8` (`0`)** | **`166.9`** | **`20.9` (`22.7`)** | **`0.50s / 1.35s`** | **PASS (Baseline MAX SLO)** |
| `c=16` | `16/16` (`0`) | `147.3` | `9.2` (`10.3`) | `1.05s / 4.26s` | CLIFF/FAIL |
| `c>=24` | errors | — | — | — | `PluginForwardFailed` *(Wave 2 target)* |

- **4-Hour Sustained Thermal Proof (`13,924s` >50 W load):** `mean = 111.1 W` (`p50 = 104.9 W`, `p90 = 120.2 W`), **`mean GPUPH busy = 99.0%`**, peak `84.6 °C` HID die (`TVS1 49.2 °C`), fans peak `2,511 rpm` (`69.0%` of `3,625`), `1.17%` brief CLTM cap during 1M prefill burst (`215.4 W`), `NO_CLTM` throughout IQ eval, **`0.00M` swap**.

---

## 2. Early Wave 1-A Prefill & KLD Shootout (Reference Before Wave 2)

Receipts: [results/wave1_arm0_lossless_pf0.json](results/wave1_arm0_lossless_pf0.json) · [wave1_arm0b_lossless_head8_pf0.json](results/wave1_arm0b_lossless_head8_pf0.json) · [wave1_arm1_w8a8_headbf16_pf4.json](results/wave1_arm1_w8a8_headbf16_pf4.json) · [wave1_arm2_turbonax_hint8rf_pf5.json](results/wave1_arm2_turbonax_hint8rf_pf5.json) · [wave1_arm3_turbonax_hint8b256f_pf6.json](results/wave1_arm3_turbonax_hint8b256f_pf6.json) · [turbonax_m5u_dsv41_trunk_tune.log](results/turbonax_m5u_dsv41_trunk_tune.log)

| Arm (all `100%` exact MXFP4 experts + untouched FP8 SSD Engram) | `32K` PF | `64K` PF | `128K` PF | `16K` Steady PF | `128K` Decode | `16K` Mean / Max KL vs Arm 0 | Top-1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Arm 0 (`HEAD8=0`, `PF_INT8=0` Pure Lossless Baseline)** | `4,815.7` | `5,264.3` | `5,270.0` | `4,971.2` | `121.1` | `0.000000` (ref) | `6/6` |
| **Arm 0b (`HEAD8=1`, `PF_INT8=0`)** | `4,952.1` | `5,257.7` | `5,281.3` | `4,991.3` | **`133.8`** | **`0.000003` / `0.000016`** | **`6/6`** |
| **Arm 1 (`HEAD8=0`, `PF_INT8=4` stock `w8a8`)** | `5,659.4` | **`5,947.2`** | `5,929.8` | `5,503.3` | `130.8` | **`0.000061` / `0.000208`** | **`6/6`** |
| **Arm 2 (`HEAD8=0`, `PF_INT8=5` M5U TurboNAX `HINT8-RF`)** | **`5,812.6`** | `5,507.3` | **`5,936.2`** | **`5,550.6`** | `130.1` | `0.000506` / `0.002105` | **`6/6`** |
| **Arm 3 (`HEAD8=0`, `PF_INT8=6` M5U TurboNAX `HINT8-B256F`)** | `5,756.9` | `5,553.6` | `5,871.3` | `5,483.9` | `126.1` | `0.000371` / `0.002028` | **`6/6`** |

---

## 3. Top Wave 2 Engineering Targets Identified by Baseline Telemetry
1. **Fix `c >= 24` `PluginForwardFailed`** (`deepseek_v41: a batch is one host token per slot`) and enable **batched DSpark speculative decoding** (currently disabled whenever `c >= 2` -> huge `c=8..64` Goodput SLO upside!).
2. **Profile live prefill & decode with `metal-xray` + `cpu-xray`** and wire `mlx-serve` PR #1785 `PrecompiledGraph` into the decode/verify hot loop to eliminate CPU dispatch gaps.
3. **Grammar-guided DSpark** (unlock JSON `c=1` decode from plain `60.1 tok/s` -> `150+ tok/s`) + fix `tool_choice="required"` (`6/7 → 7/7` `tool_audit`).
4. **Lift 1M hot prefix cache cap** (`>2 GiB` default cap caused 1M warm cache miss while `191 GiB` RAM sat free!) and tune TurboNAX / `w8a8` prefill JIT warmup (`4K/8K` pre-warmed at boot).
5. **Un-truncate IQ cap (`--max-tokens 65536`)** to measure true un-truncated `d=1` ceiling (recovering the `16` cap-truncated items across APPS/GPQA/AIME26).

---

## Credits
- Model: [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) (MIT)
- Inference engine & `PrecompiledGraph` PR #1785: [`ddalcu/mlx-serve`](https://github.com/ddalcu/mlx-serve) · `nvfp4_ds41` plugin
- 260 TOPS M5 INT8 NAX kernel library: [`davidtai/turbonax`](https://github.com/davidtai/turbonax)
- Metal/CPU profiling toolkit: [`jasontitus/metal-xray`](https://github.com/jasontitus/metal-xray)
- Canonical benchmark suite: [`bonellisystems/openllms-bench`](https://github.com/bonellisystems/openllms-bench)
