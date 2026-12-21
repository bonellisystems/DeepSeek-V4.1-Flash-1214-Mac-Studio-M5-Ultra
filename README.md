# DeepSeek-V4.1-Flash-1214 (552B) on Single Apple Mac Studio M5 Ultra — Wave 4

![DeepSeek-V4.1-Flash-1214 Mac Studio M5 Ultra Wave 4 4K Retina Card](assets/hyperion-m5u-wave4-retina-4k.png)

## Canonical Benchmark Table (Thinking OFF & Effort `low`)

> **Checkpoint Provenance vs. Runtime Compute Precision (Wave 4 · Commit `2aee3de`):**
> - **Weights on Disk:** Official `deepseek-ai/DeepSeek-V4.1-Flash-1214` unmodified stock checkpoint (`hyperion--DeepSeek-V4.1-Flash-1214-lossless`: `0` fine-tuning, `0` abliteration; MXFP4 routed & 3-layer DSpark MTP experts, MXFP8 trunk/attention, untouched `188.83 GiB` FP8 NVMe-streamed Engram, stock `1214` Vision).
> - **Active Runtime Flags (Wave 4 Primary Speed Mode):** `ENGRAM_HOLD_LAYERS=1` (`101.4 GB` L1 held in unwired host RAM) + `ENGRAM_LRU_MB=32768` (L14 32 GiB S3-FIFO LRU) + `ENGRAM_KV_CACHE` over unwired L1, `HEAD8=1` + `HEAD8_RESCORE=1` (`RESCORE_MAX_ROWS=32`; `R > 32` uses direct exact BF16 NAX matmul), `CED_MIN_SKIP=4096` + `CED_PYRAMID=1`, `PF_IDX_PRUNE=1`, `LONG_TOPK=1024`, `PF_IDX_TOPK_SCHED="512,512,1536,1536,1536,1536,1024,1024"`, `DECODE_CB_OPS=0`, `BATCHED_ROUTER_TILED=0`, `DRAFT_ENGRAM_PREFETCH=0`, `PF_INT8=0`, `PF_W4A8_MOE=0`, `PF_ROUTER_BF16=0`, `NVFP4_DS41_DRAFT_ALPHA=0.7`, `MLX_SERVE_DRAFT_ALPHA=1.0`, `MLX_SERVE_SAMPLED_ADAPTIVE_DRAFT=0`, `PRECOMPILED_GRAPH=all`, `VISION_RESIDENT=1`, `MLX_SERVE_NVME_CACHE_COMPRESS=1`, `MLX_SERVE_HW_JPEG_DECODE=1`, `--no-pld`, `ulimit -n 16384`.
> - **Engine Binaries:** `ddalcu/mlx-serve 26.11.4` (`ReleaseFast`, `sha256 36e4832ef3c0a8263d451fb913e0ce046aebe22b3a0fc9e0d09b2f96e3ae4a9b`) + `nvfp4_ds41` (`ReleaseFast`, `sha256 922093ef776c385e55b1032557a277c2741e1faadb0aa6b355b54e4f77e6d4b8`).
> - **Verification & Fidelity Gate (vs. Same-Commit Pure-Precision Exact-Routing Gold):** `mean_prefix_kl = 0.001620` (`PASS < 0.002`; `0.000401` @ `4K`, `0.002839` @ `16K`), **`7/8` exact greedy texts**, **`8/8` first-token exact**, **`99.88%` token match rate**, and **`36/36` strict JSON byte-exact match vs. Pure Gold**. Because `mean_prefix_kl > 0.001`, we report measured fidelity directly alongside the same-commit Pure-Precision baseline below.
> - **Sampling:** Thinking OFF concurrency & prefill measured at greedy `T=0.0`; Effort `low` concurrency, prefill, and `high` Frontier IQ v2 measured at stock `T=1.0, top_p=1.0`.

### Speed, Concurrency & Long-Context (`4K → 1M`)

| Metric | Thinking OFF (`T=0.0`) | Effort `low` (`T=1.0` / `c=1` `T=0.0`) | Notes / Receipts (`results/wave4/`) |
|---|---:|---:|---|
| **`c=1` Prose** (`tok/s`) | `64.2` (`19.8 ms`) | **`75.2`** (`19.9 ms`) | 3-rep median (`74.9` `max`, `w4_c1_five_workloads.json`) |
| **`c=1` Code** (`tok/s`) | **`118.9`** (`20.5 ms`) | `105.0` (`21.2 ms`) | 3-rep median (`96.3` `max`, `0` leaks) |
| **`c=1` Chat** (`tok/s`) | `85.4` (`20.7 ms`) | **`90.1`** (`18.0 ms`) | 3-rep median (`85.2` `max`, `0` leaks) |
| **`c=1` JSON** (`tok/s`) | `88.2` (`55.6 ms`) | **`91.4`** (`55.5 ms`) | Grammar-DSpark (`85.8` `max`, `9/9` valid JSON) |
| **`c=1` Agentic** (`tok/s`) | `145.1` wall-eff (`386 ms` / 56t) | **`110.5`** (`21.5 ms`) | `130.7` `max` (`+9.0%` vs W3), `9/9` valid tools, **`7/7` `tool_audit`** |
| **`c=1` Concurrency** (agg `tok/s`) | **`132.7`** (`132.7`/u · `0.14s` p95) | **`119.5`** (`119.5`/u · `0.17s` p95) | `low` **`+21.8%` vs W3** (`98.1`) |
| **`c=4` Concurrency** (agg `tok/s`) | **`237.5`** (`59.4`/u · `0.18s` p95) | **`201.7`** (`50.4`/u · `0.22s` p95) | OFF `+8.2%` / `low` **`+17.1%`** vs W3 |
| **`c=8` Concurrency** (agg `tok/s`) | **`363.4`** (`45.4`/u · `0.26s` p95) | **`263.6`** (`33.0`/u · `0.28s` p95) | `2.18×` W1 OFF (`166.9`), `0` err |
| **`c=16` Concurrency** (agg `tok/s`) | `559.4` (`35.0`/u · `0.30s` p95) | `384.6` (`24.0`/u · `0.40s` p95) | `0` err (SLO PASS) |
| **`c=32` Concurrency** (agg `tok/s`) | **`890.8`** (`27.8`/u · `0.42s` p95) | **`594.1`** (`18.6`/u · `0.64s` p95) | OFF `+1.7%` / `low` **`+5.0%`** vs W3 |
| **`c=64` Concurrency** (agg `tok/s`) | **`1,161.9`** (`18.2`/u · `0.67s` p95) | `733.6` (`11.5`/u · `1.18s` p95) | OFF `+2.5%` vs W3 (`1,133.2`), **`+13.3%` vs Pure** |
| **`c=96` Concurrency** (agg `tok/s`) | `1,402.1` (`14.6`/u · `1.15s` p95) | **`941.5`** (`9.8`/u · `1.85s` p95) | `low` `+2.4%` vs W3 (`919.8`) |
| **`c=128` / Max Slots (`c=256`)** (agg `tok/s`) | `1,487.8` @ `c=128` (`1.53s`) · **`1,643.4`** @ `c=256` (`3.89s`) | `983.1` @ `c=128` (`2.52s`) · **`1,101.1`** @ `c=192` (`4.30s`) | **`256/256` OK (`0` err)**; `c=256` `low` `1,008.1` (`0` err) |
| **Peak Aggregate** (`tok/s`) | **`1,643.4`** (`c=256`, `3.89s` p95) | **`1,101.1`** (`c=192`, `4.30s` p95) | **NEW `low` peak (`+4.0%` vs W3)**; `9.85×` W1 OFF |
| **Max Goodput SLO** (`<2s` p95 & `≥15/u`) | **`c=88` · `1,340.6` (`15.23`/u · `0.97s` p95)** | **`c=40` · `670.3` (`16.76`/u · `0.57s` p95)** | **NEW `low` SLO record (`+6.7%` vs W3 `628.3`)**; OFF cliff `c=92` (`14.99`/u) |
| **Cold Prefill `4K`** (`tok/s`) | `2,011.0` (`1.70s`, `3,412t`) | `2,619.5` (`1.31s`, `3,433t`) | Warm TTFT `118.2 ms` OFF / `107.0 ms` `low` |
| **Cold Prefill `8K`** (`tok/s`) | `3,424.1` (`2.00s`, `6,845t`) | `4,896.6` (`1.41s`, `6,900t`) | Warm TTFT `107.2 ms` OFF / `112.5 ms` `low` |
| **Cold Prefill `16K`** (`tok/s`) | `4,184.1` (`3.30s`, `13,793t`) | **`5,294.5`** (`2.62s`, `13,857t`) | Warm TTFT `110.2 ms` OFF / `110.3 ms` `low` |
| **Cold Prefill `32K`** (`tok/s`) | `4,375.6` (`6.32s`, `27,654t`) | **`5,420.8`** (`5.10s`, `27,649t`) | Warm TTFT `116.6 ms` OFF / `111.4 ms` `low` |
| **Cold Prefill `64K`** (`tok/s`) | `5,005.5` (`11.08s`, `55,476t`) | **`5,415.4`** (`10.21s`, `55,293t`) | Warm TTFT `120.0 ms` OFF / `114.6 ms` `low` |
| **Cold Prefill `128K`** (`tok/s`) | `4,165.3` (`26.60s`, `110,799t`) | **`5,341.6`** (`20.78s`, `110,991t`) | Warm TTFT `117.2 ms` OFF / `117.4 ms` `low` |
| **Cold Prefill `256K`** (`tok/s`) | `4,417.6` (`50.17s`, `221,612t`) | `5,158.9` (`42.99s`, `221,799t`) | Warm TTFT `142.1 ms` OFF / `123.7 ms` `low` |
| **Cold Prefill `512K`** (`tok/s`) | `3,970.0` (`111.74s`, `443,621t`) | `4,284.0` (`103.57s`, `443,693t`) | Warm TTFT `149.7 ms` OFF / `13.09s` `low` |
| **Cold Prefill `1M`** (`tok/s`) | `3,465.5` (`256.20s`, `887,879t`) | `3,483.3` (`254.70s`, `887,176t`) | Warm `1M` TTFT: **`12.36s` OFF / `12.34s` `low`** *(regressed vs W3 `0.158s` — W5 fix target)* |
| **Decode @ `1M` Depth** (`tok/s`) | `63.18` (`887,879t` prompt) | **`97.73`** (`887,176t` prompt) | `low` **`+30.0%` vs W3 (`75.15`)**; `345.1–347.8 GiB` peak VRAM |

### Intelligence (UK AISI `inspect_ai` · 100% FRESH Wave 4 `2aee3de`) & Voxel World Building

| Benchmark | Result (`high` / `d=1`, `T=1.0`, `64K` cap) | Notes |
|---|---:|---|
| **Frontier IQ v2 Composite** (`--tier 2`, `1,638` items, 10 pillars) | **`89.15 / 100`** | **Fresh W4 (`w4_iq_v2.json`)** · **`+1.15 pp` vs W2 (`88.00`)** · `0` err · `0` DSML leaks · `200.7 comp tok/s` (`5.14M` tot tok) |
| **OpenLLMs IQ v1 Composite** (`--tier 1`, `1,108` items, 7 pillars) | **`92.20 / 100`** | **`+2.96 pp` vs W1 (`89.24`) / `+0.24` vs W2 (`91.96`)** · `0` err · `0` leaks |
| **AIME 2025 / AIME 2026** (`30 + 30`) | **`100.00% / 100.00%`** (**`60/60`**) | **`+1.66 pp` vs W2 (`59/60`)** · perfect `30/30` AIME25 & `30/30` AIME26, `0` cut |
| **HumanEval-164 Rush** (`164`) | **`99.39%`** (`163/164`) | **`+0.61 pp` vs W2/W3 (`98.78%`)**, `681.0s`, `145.0 comp tok/s` |
| **IFEval Strict** (`200`) | **`98.36%`** | **`+1.24 pp` vs W2 (`97.12%`)** · `97.5%` prompt-strict · `98.39%` inst-strict |
| **GPQA Diamond** (`198`) | **`93.94%`** (`186/198`) | **`+1.01 pp` vs W2 (`92.93%`)** · beats 4× DGX Spark (`91.92%`) |
| **APPS-Competition** (`30`) | **`83.33%`** (`25/30`) | `-3.34 pp` vs W2 (`86.67%`); `2` token-limit kills honestly counted `I` |
| **MMLU-Pro** (`200` stratified) | **`89.50%`** (`179/200`) | **`+0.50 pp` vs W2 (`89.00%`)** · 14 subjects, `0` err |
| **BFCL v3 Tools** (`256` stratified) | **`80.86%`** (`207/256`) | Exact match vs W2 · **`0` DSML leaks** · **`7/7` `tool_audit --thinking-both`** |
| **BBEH Extra Hard** (`230` v2) | **`80.43%`** (`185/230`) | `-1.74 pp` vs W2 (`82.17%`); `10/23` tasks at `100%`, `0` err |
| **LiveBench** (`150` v2) | **`92.40%`**\* | `100.0%` reasoning · `95.83%` language · `94.44%` IF · `93.0%` math · `78.73%` data (`\*`includes `openllms-bench@01e28c2` macOS `fork` fix for `AMPS_Hard`; raw W2 `80.77%`, offline-recovered W2 `92.77%`) |
| **MuSR Deductive** (`150` v2) | **`73.33%`** | Exact match vs W2 · `78.0%` MM · `62.0%` OP · `80.0%` TA |
| **Voxel Race — 8 Worlds** (`ciru-ai/voxel-race`) | **`7/8` OK (`7/8` GL) · `6m 23.3s`** | `thinking=none --no-tools`, **`376.5 t/s` pk** (`+12.7%` W3) / `232.6` avg, `89,148` out tok, `0.20 MB` HTML, `16.00M` swap (`+0.00M` Δ); lane 4 hit `16,384` tok cap |
| **Voxel Race — MAX SLO (`88 Worlds`)** | **`82/88` OK (`68/88` non-blank GL) · `26m 35.0s`** | `c=88` MAX SLO, `950.2 t/s` pk / `663.4` avg, **`1,058,163` out tok**, `2.50 MB` HTML, `16.00M` swap (`+0.00M` Δ); 6 lanes hit `16,384` tok cap; `14/14` interactive tour worlds (`0` JS errors) |

> **Wave 4 Verification, Torture & Apple Silicon Thermal Proof (`results/wave4/`):**
> - **Same-Commit Fidelity & `encoding.py` Parity:** Against `w4_kld128_pure_gold.json` (`2aee3de`), Wave 4 primary passes `< 0.002` with **`mean_prefix_kl = 0.001620`** (`0.000401` @ `4K`, `0.002839` @ `16K`, `p95 = 0.007086`, `max = 0.015436`, `top1 = 96.88%`, `top5 = 97.66%`), **`7/8` exact greedy texts**, **`8/8` first-token exact**, **`99.88%` token match rate**, and **`36/36` strict JSON byte-exact vs. Pure Gold**. `w4_encoding_parity.log`: `11/11` exact live token counts, `live_vision_prefix_cache` `198/214` reused, `live_premature_eos_guard` PASS. `tool_audit.py --thinking-both`: **`7/7 PASSED`** (`0` leaks).
> - **RULER `16K–128K` & Ugly-Diverse (`c=3, 17, 33, 60, 84, 120`):** `16/16 (100%)` multi-needle + `4/4` multi-hop QA, `ppl = 1.0767`, `6/6` JSON, `4/4` tools, `6/6` spot checks, `4096`-tok degeneration `rep16 = 0.0` PASS. Ugly-diverse: **`100%` OK across all 12 rungs (`0` errors, `0` DSML leaks, `0` empty, `15.56M` swap `+0.00M` Δ; `c=120`: `495.3` OFF / `492.2` `low` — beating W3 `485.3`/`470.2`)**; strict `slo_pass` flag was `false` (`max_slo=0` / `hard_fail=true` on ITL/ps threshold).
> - **`10,000`-Client Adversarial Chaos Torture (`c=128`, `seed=20261221`, `4h 05m`):** **`10,000 / 10,000 OK`** (`0` failed, `0` 5xx/crash, `0` cross-ticket bleeds, `0` schema/tool violations, `0` DSML leaks, `0` repetition/NaN fails, `0` `somaxconn` fails, `post_chaos_liveness_pass=true`, `peak_wired_gib=342.11 <= 380.0`, `22.74M` prompt tok @ `1,544.1 tok/s`, `p99 TTFT = 95.56s`). Honest strict-threshold flags: `zero_swap_usage=false` (`15.56M → 16.00M`, **`+0.44 MiB`**) and `zero_active_memory_leak=false` (`non_kv_active_delta = +938.63 MiB`, `kv_delta = +1,387.1 MiB`).
> - **Live Apple Silicon `IOReport`/`SMC`/`HID` Thermals:** `5.0h` Tier-2 IQ v2 (`31,541` samples, `98.87%` GPU busy): **`147.58 W` mean GPU** (`165.46 W` p90 pre-cap / `154.71 W` capped, `318.6 W` pd0r med / `358.3 W` pk), `88.02 °C` die, `2,513 rpm` fans, **`54.83%` CLTM `P8`**. `4.1h` `10K` Chaos (`12,796` samples, `99.25%` GPU busy): **`165.91 W` mean GPU** (`204.36 W` p90 pre-cap / `176.76 W` capped, `371.8 W` pk), `87.78 °C` die, `2,510 rpm` fans, **`77.18%` CLTM `P8`**.

---

## Wave 3 vs. Wave 4 Comparison Card (4K Retina)

![Wave 3 vs Wave 4 Comparison 4K Retina Card](assets/hyperion-m5u-wave3-vs-wave4-comparison-4k.png)

## 88-World MAX SLO Voxel Race (`c=88` Matrix · Single Desktop Cube · 552B MoE)

![88-World Voxel Race Contact Sheet Wave 4](assets/voxel-race/hyperion-dsv41-1214-w4-88w-maxslo-contact-sheet-2k.jpg)

---

## Dual-Mode Same-Commit Verification (`2aee3de`: Pure-Precision Gold vs. Wave 4 Primary)

| Metric (`OFF`, `T=0.0`) | Pure-Precision Gold (`HEAD8=0, CED=off, PRUNE=0`) | Wave 4 Primary Speed Mode | Delta / Proof |
|---|---:|---:|---|
| **`4K` Cold Prefill** (`3,412t`) | `1,811.0 tok/s` (`1.88s`) | **`2,011.0 tok/s`** (`1.70s`) | **`+11.0%`** |
| **`16K` Cold Prefill** (`13,793t`) | `2,386.4 tok/s` (`5.78s`) | **`4,184.1 tok/s`** (`3.30s`) | **`+75.3%`** (`low` `5,294.5` = `2.22×`) |
| **`64K` Cold Prefill** (`55,476t`) | `2,662.2 tok/s` (`20.84s`) | **`5,005.5 tok/s`** (`11.08s`) | **`+88.0%`** (`low` `5,415.4` = `2.03×`) |
| **`c=1` / `c=64` / `c=88` OFF** | `126.5` / `1,025.3` (`0.93s`) / `1,346.9` (`1.05s`) | **`132.7`** / **`1,161.9`** (`0.67s`) / `1,340.6` (`0.97s`) | `+4.9%` `c=1` · **`+13.3%` `c=64`** · `-8%` p95 `c=88` |
| **KLD-128 vs. Pure Gold** | Reference (`0.000000`) | **`0.001620`** (`0.000401` @ `4K`, `0.002839` @ `16K`) | **`PASS < 0.002`** (`96.88%` top-1, `97.66%` top-5) |
| **8-Prompt Greedy / 36-Turn JSON** | Reference (`8/8` / `36/36`) | **`7/8` exact · `8/8` 1st-tok · `99.88%` · `36/36` JSON** | 1-token diff on `g02_math_proof` pos 128 |

## Wave 1 → Wave 3 → Wave 4 Progression

| Metric | Wave 1 Baseline | Wave 3 (`465ecb0`) | Wave 4 (`2aee3de`) | Delta (vs W3 · vs W1) |
|---|---:|---:|---:|---|
| **MAX Goodput SLO (OFF)** | `c=8` · `166.9` (`1.35s`) | `c=92` · `1,383.5` (`1.07s`) | `c=88` · `1,340.6` (`0.97s`) | `-3.1%` · **`8.03×` W1** |
| **MAX Goodput SLO (`low`, `T=1.0`)** | Crashed `c>=24` | `c=40` · `628.3` (`0.52s`) | **`c=40` · `670.3` (`0.57s`)** | **`+6.7%` ★** |
| **Peak Aggregate (`OFF` / `low`)** | `166.9` OFF | `1,679.1` / `1,058.9` | `1,643.4` / **`1,101.1`** | `-2.1%` / **`+4.0%` ★** · **`9.85×` W1** |
| **`c=1` `low` (`bench_concurrency`)** | — | `98.1 tok/s` | **`119.5 tok/s`** | **`+21.8%` ★** |
| **Decode @ `1M` Depth (`low`)** | — | `75.15 tok/s` | **`97.73 tok/s`** | **`+30.0%` ★** |
| **Frontier IQ v2 (10P, `1,638` items)** | — | `88.00` `[W2 carry]` / `85.27` FG | **`89.15` [W4 fresh]** | **`+1.15 pp` vs W2 ★** |
| **OpenLLMs IQ v1 (7P, `1,108` items)** | `89.24` | `91.96` `[W2 carry]` | **`92.20` [W4 fresh]** | **`+0.24 pp` · `+2.96 pp` W1** |
| **AIME 25+26 (`60`) / GPQA (`198`)** | `98.34%` / `88.89%` | `98.34%` / `92.93%` `[W2]` | **`100.00% (60/60)` / `93.94%`** | **`+1.66 pp` / `+1.01 pp` ★** |
| **HumanEval-164 / IFEval Strict** | `99.39%` / `97.95%` | `98.78%` [W3] / `97.12%` [W2] | **`99.39%` / `98.36%`** | **`+0.61 pp` / `+1.24 pp` ★** |
| **1M Warm Cache TTFT** | `215.85s` (miss) | **`0.158s`** | `12.36s` | *Regression (W5 target)* |

---

## Reproducible Wave 4 Launch Command

- **`mlx-serve` (`ReleaseFast`):** `sha256 36e4832ef3c0a8263d451fb913e0ce046aebe22b3a0fc9e0d09b2f96e3ae4a9b`
- **`nvfp4_ds41.dylib` plugin:** `sha256 922093ef776c385e55b1032557a277c2741e1faadb0aa6b355b54e4f77e6d4b8`

```bash
ulimit -n 16384
./scripts/launch_dsv41_wave4.sh
```

To run the **Same-Commit Pure-Precision Exact-Routing Gold** baseline:
```bash
ulimit -n 16384
NVFP4_DS41_HEAD8=0 NVFP4_DS41_HEAD8_RESCORE=0 \
NVFP4_DS41_CED_MIN_SKIP=999999999 NVFP4_DS41_CED_PYRAMID=0 \
NVFP4_DS41_PF_IDX_PRUNE=0 NVFP4_DS41_LONG_TOPK=0 \
NVFP4_DS41_PF_IDX_TOPK_SCHED=off NVFP4_DS41_PF_INT8=0 \
NVFP4_DS41_PF_W4A8_MOE=0 NVFP4_DS41_PF_ROUTER_BF16=0 \
./scripts/launch_dsv41_wave4.sh
```

## Credits
- Model: [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) (MIT)
- Inference engine & `PrecompiledGraph` PR #1785: [`ddalcu/mlx-serve`](https://github.com/ddalcu/mlx-serve) · `nvfp4_ds41` plugin
- 260 TOPS M5 INT8 NAX kernel library: [`davidtai/turbonax`](https://github.com/davidtai/turbonax)
- Metal/CPU profiling toolkit: [`jasontitus/metal-xray`](https://github.com/jasontitus/metal-xray)
- Canonical benchmark suite & `openllms-card/v3` standard: [`bonellisystems/openllms-bench`](https://github.com/bonellisystems/openllms-bench)
- Parallel 3D WebGL agent harness: [`ciru-ai/voxel-race`](https://github.com/ciru-ai/voxel-race)
