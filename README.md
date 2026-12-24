# DeepSeek-V4.1-Flash-1214 (552B) on Single Apple Mac Studio M5 Ultra — Wave 5

![DeepSeek-V4.1-Flash-1214 Mac Studio M5 Ultra Wave 5 4K Retina Card](assets/hyperion-m5u-wave5-retina-4k.png)

## Canonical Benchmark Table (Thinking OFF & Effort `low`)

> **Checkpoint Provenance vs. Runtime Compute Precision (Wave 5 · Commit `638b6d9` · Wave 5.1 Stability Hotfix):**
> - **Weights on Disk:** Official `deepseek-ai/DeepSeek-V4.1-Flash-1214` unmodified stock checkpoint (`hyperion--DeepSeek-V4.1-Flash-1214-lossless`: `0` fine-tuning, `0` abliteration; MXFP4 routed & 3-layer DSpark MTP experts, MXFP8 trunk/attention, untouched `188.83 GiB` FP8 NVMe-streamed Engram, stock `1214` Vision).
> - **Active Runtime Flags (Wave 5 Primary Speed Mode):** `PREFIX_CACHE_MEM=24GB`, `PREFIX_CACHE_ENTRIES=64`, `ENGRAM_HOLD_LAYERS=1` (`101.4 GB` L1 held in unwired host RAM), `ENGRAM_LRU_MB=49152` (L14 48 GiB S3-FIFO LRU), `ENGRAM_KVC_MB=8192` (`8,175 MB` Engram KVC over unwired L1), `HEAD8=1` + `HEAD8_RESCORE=1`, `CED_MIN_SKIP=4096` + `CED_PYRAMID=1`, `PF_IDX_PRUNE=0` *(changed from W4 `1` → faster `128K`/`1M` & lower VRAM)*, `LONG_TOPK=1024`, `PF_IDX_TOPK_SCHED="512,512,1536,1536,1536,1536,1024,1024"`, `DECODE_CB_OPS=0`, `BATCHED_ROUTER_TILED=0`, `DRAFT_ENGRAM_PREFETCH=0`, `BATCH_MOE_SMALLM=0`, `BATCH_DSPARK_B4=0`, `BATCH_MARKOV=0`, `PF_INT8=0`, `PF_W4A8_MOE=0`, `PF_W4A8_GATE_UP_ONLY=0`, `PF_IDX_I8=0`, `FLASH_I8=0`, `PF_ROUTER_BF16=0`, `NVFP4_DS41_DRAFT_ALPHA=0.7`, `MLX_SERVE_DRAFT_ALPHA=1.0`, `MLX_SERVE_SAMPLED_ADAPTIVE_DRAFT=0`, `PRECOMPILED_GRAPH=all`, `VISION_RESIDENT=1`, `MLX_SERVE_NVME_CACHE_COMPRESS=1`, `MLX_SERVE_HW_JPEG_DECODE=1`, `--no-pld`, `ulimit -n 16384`.
> - **Engine Binaries:** `ddalcu/mlx-serve` (`aae21a1`, `ReleaseFast`, `sha256 745d766582b634ef71ad539e335467377fffa98283f18af850f6e42c0c83070a`, adds `drainNvmeSpill()` graceful `SIGTERM` exit fix) + `nvfp4_ds41` (`6fd0ddb`, `ReleaseFast`, `sha256 fe4b270928683d3daf4ae6ae9e2aadcb2db5ed4493ef8404b7e0edb5680f9820`, restores `max_batched_rows=256`, tunable `ENGRAM_KVC_MB=8192`).
> - **Verification & Fidelity Gate (vs. Same-Commit Pure-Precision Exact-Routing Gold):** `mean_prefix_kl = 0.001613` (`PASS <= 0.002000`; `0.000401` @ `4K`, `0.002825` @ `16K`, `med = 0.000686`, `p95 = 0.006243`, `max = 0.014191`), **`7/8` exact greedy texts**, **`8/8` first-token exact**, **`99.88%` token match rate**, and **`36/36` strict JSON byte-exact match vs. Pure Gold**. Because `mean_prefix_kl > 0.001`, we report measured fidelity directly alongside the same-commit Pure-Precision baseline below.
> - **Sampling:** Thinking OFF concurrency & prefill measured at greedy `T=0.0`; Effort `low` concurrency, prefill, and `high` Frontier IQ v2 measured at stock `T=1.0, top_p=1.0`.

### Speed, Concurrency & Long-Context (`4K → 1M`)

| Metric | Thinking OFF (`T=0.0`) | Effort `low` (`T=1.0` / `c=1` `T=0.0`) | Notes / Receipts (`results/wave5/`) |
|---|---:|---:|---|
| **`c=1` Prose** (`tok/s`) | `64.0` (`20.2 ms`) | `71.8` (`18.3 ms`) | 3-rep median (`70.2` `max`, `w5_c1_five_workloads.json`) |
| **`c=1` Code** (`tok/s`) | **`120.2`** (`20.6 ms`) | `104.5` (`20.7 ms`) | 3-rep median (`+1.1%` OFF vs W4; `96.2` `max`) |
| **`c=1` Chat** (`tok/s`) | **`93.6`** (`20.8 ms`) | `88.7` (`21.4 ms`) | 3-rep median (`+9.6%` OFF vs W4; `92.7` `max`) |
| **`c=1` JSON** (`tok/s`) | `85.1` (`56.1 ms`) | **`95.3`** (`55.2 ms`) | Grammar-DSpark (`+4.3%` `low` vs W4; `85.5` `max`) |
| **`c=1` Agentic** (`tok/s`) | `144.4` wall-eff (`387.7 ms` / 56t) | **`124.4`** (`21.4 ms`) | **`+12.6%` `low` vs W4** (`123.1` `max`), **`7/7` `tool_audit`** |
| **`c=1` Concurrency** (agg `tok/s`) | `128.4` (`128.4`/u · `0.159s` p95) | `109.4` (`109.4`/u · `0.198s` p95) | `0` err (`w5_concurrency_off_t0.json` / `low_t1.json`) |
| **`c=4` Concurrency** (agg `tok/s`) | **`244.2`** (`61.05`/u · `0.125s` p95) | **`208.8`** (`52.20`/u · `0.225s` p95) | OFF `+2.8%` / `low` `+3.5%` vs W4 |
| **`c=8` Concurrency** (agg `tok/s`) | `360.5` (`45.06`/u · `0.204s` p95) | **`300.7`** (`37.59`/u · `0.284s` p95) | `low` **`+14.1%` vs W4** (`263.6`), `0` err |
| **`c=16` Concurrency** (agg `tok/s`) | `550.0` (`34.38`/u · `0.263s` p95) | `384.9` (`24.06`/u · `0.383s` p95) | `0` err (SLO PASS) |
| **`c=32` Concurrency** (agg `tok/s`) | `800.7` (`25.02`/u · `0.339s` p95) | `572.7` (`17.90`/u · `0.584s` p95) | `0` err (SLO PASS) |
| **`c=64` Concurrency** (agg `tok/s`) | `1,105.6` (`17.27`/u · `0.583s` p95) | **`788.8`** (`12.32`/u · `0.405s` p95) | `low` **`+7.5%` & `2.9×` lower p95 vs W4** |
| **`c=96` Concurrency** (agg `tok/s`) | **`1,415.7`** (`14.75`/u · `0.618s` p95) | **`966.1`** (`10.06`/u · `0.939s` p95) | OFF cliff `c=96` (`-46%` p95 vs W4 `1.149s`) |
| **`c=128` / Max Slots (`c=256`)** (agg `tok/s`) | **`1,498.7`** @ `c=128` (`1.020s`) · **`1,652.3`** @ `c=256` (`3.436s`) | **`1,028.4`** @ `c=128` (`1.779s`) · **`1,113.5`** @ `c=192` (`3.599s`) | **`256/256` OK (`0` err)**; `-12%..-16%` lower peak p95 |
| **Peak Aggregate** (`tok/s`) | **`1,652.3`** (`c=256`, `3.436s` p95) | **`1,113.5`** (`c=192`, `3.599s` p95) | **`9.90×` W1 OFF**; `low` `+1.1%` vs W4 |
| **Max Goodput SLO** (`<2s` p95 & `≥15/u`) | **`c=92` · `1,397.1` (`15.19`/u · `0.558s` p95)** | **`c=40` · `640.9` (`16.02`/u · `0.522s` p95)**\* | **OFF `+4.2%` & `-42.6%` p95 vs W4**; `low` cliff `c=44` |
| **Cold Prefill `4K`** (`tok/s`) | `1,820.3` (`1.87s`, `3,412t`) | `2,578.0` (`1.33s`, `3,433t`) | Warm TTFT `110.1 ms` OFF / `100.8 ms` `low` |
| **Cold Prefill `8K`** (`tok/s`) | `3,390.7` (`2.02s`, `6,845t`) | `4,894.5` (`1.41s`, `6,900t`) | Warm TTFT `99.9 ms` OFF / `105.6 ms` `low` |
| **Cold Prefill `16K`** (`tok/s`) | `3,843.5` (`3.59s`, `13,793t`) | `5,286.7` (`2.62s`, `13,857t`) | Warm TTFT `103.8 ms` OFF / `103.2 ms` `low` |
| **Cold Prefill `32K`** (`tok/s`) | `4,192.9` (`6.60s`, `27,654t`) | **`5,442.1`** (`5.08s`, `27,649t`) | Warm TTFT `111.0 ms` OFF / `105.6 ms` `low` |
| **Cold Prefill `64K`** (`tok/s`) | `4,854.9` (`11.43s`, `55,476t`) | `5,406.1` (`10.23s`, `55,293t`) | Warm TTFT `113.5 ms` OFF / `108.0 ms` `low` |
| **Cold Prefill `128K`** (`tok/s`) | **`4,849.4`** (`22.85s`, `110,799t`) | `5,312.1` (`20.89s`, `110,991t`) | OFF **`+16.4%` vs W4** (`4,165.3`); warm `113.5/112.7 ms` |
| **Cold Prefill `256K`** (`tok/s`) | **`4,709.5`** (`47.06s`, `221,612t`) | `5,113.2` (`43.38s`, `221,799t`) | OFF **`+6.6%` vs W4**; warm `133.4/124.1 ms` |
| **Cold Prefill `512K`** (`tok/s`) | **`4,506.2`** (`98.45s`, `443,621t`) | **`4,771.5`** (`92.99s`, `443,693t`) | **`+13.5%` OFF / `+11.4%` `low`**; warm **`156.1/160.3 ms`** |
| **Cold Prefill `1M`** (`tok/s`) | **`4,069.7`** (`218.17s`, `887,879t`) | **`4,188.4`** (`211.82s`, `887,176t`) | **`+17.4%` / `+20.2%` cold**; warm **`225.6 ms` OFF (`54.8×`!) / `265.5 ms` `low` (`46.5×`!)** |
| **Decode @ `1M` Depth** (`tok/s`) | **`77.67`** (`887,879t` prompt) | `74.29` (`887,176t` prompt) | OFF **`+23.0%` vs W4**; `low` `-24.0%` vs W4 (`97.73`); `341.1/351.9 GiB` VRAM |

*\*Canonical `w5_concurrency_low_t1.json` is reported above (`MAX SLO c=40 / 640.9`). A separate run on the same binary (`w5b2_conc_low.json`) reached `c=48 / 740.4` (`15.42/u, 0.297s p95`); we do not blend ladders.*

### Intelligence (UK AISI `inspect_ai` · 100% FRESH Wave 5 `638b6d9`) & Voxel World Building

| Benchmark | Result (`high` / `d=1`, `T=1.0`, `64K` cap) | Notes |
|---|---:|---|
| **Frontier IQ v2 Composite** (`--tier 2`, `1,638` items, 10 pillars) | **`89.28 / 100`** | **Fresh W5 (`w5_iq_v2.json`) · NEW RECORD (`+0.13 pp` vs W4 `89.15`)** · `0` err · `0` DSML leaks · `150.2 comp tok/s` (`5.21M` tot tok) |
| **OpenLLMs IQ v1 Composite** (`--tier 1`, `1,108` items, 7 pillars) | **`91.91 / 100`** | `-0.29 pp` vs W4 (`92.20`) · `+2.67 pp` vs W1 (`89.24`) · `0` err · `0` leaks |
| **AIME 2025 / AIME 2026** (`30 + 30`) | **`100.00% / 100.00%`** (**`60/60`**) | Perfect `30/30` AIME25 & `30/30` AIME26 (`26.9 / 20.5` comp `tok/s`) |
| **HumanEval-164 Rush** (`164`) | **`98.78%`** (`162/164`) | `673.0s`, **`156.9 comp tok/s` (`+8.2%` vs W4 `145.0`)** |
| **IFEval Strict** (`200`) | **`98.15%`** | `97.0%` prompt-strict · `98.07%` inst-strict (`98.5%` / `99.04%` loose) |
| **GPQA Diamond** (`198`) | **`92.42%`** (`183/198`) | `-1.52 pp` vs W4 (`93.94%`), `0` err |
| **APPS-Competition** (`30`) | **`83.33%`** (`25/30`) | Flat vs W4 (`83.33%`), `0` err |
| **MMLU-Pro** (`200` stratified) | **`91.00%`** (`182/200`) | **`+1.50 pp` vs W4 (`89.50%`)** · 14 subjects, `0` err |
| **BFCL v3 Tools** (`256` stratified) | **`79.69%`** (`204/256`) | **`0` DSML leaks** · **`7/7` `tool_audit --thinking-both`** |
| **BBEH Extra Hard** (`230` v2) | **`83.04%`** (`191/230`) | **`+2.61 pp` vs W4 (`80.43%`)**, `0` err |
| **LiveBench** (`150` v2) | **`92.39%`** | `100.0%` reasoning · `100.0%` language · `93.0%` math · `91.11%` IF · `81.17%` data |
| **MuSR Deductive** (`150` v2) | **`74.00%`** (`111/150`) | **`+0.67 pp` vs W4 (`73.33%`)** · `76.0%` MM · `62.0%` OP · `84.0%` TA |
| **Voxel Race — 8 Worlds** (`ciru-ai/voxel-race`) | **`8/8` OK (`7/8` GL) · `6m 09.7s`** | `thinking=none --no-tools`, `367.0 t/s` pk / **`250.1` avg (`+7.5%` W4)**, `92,472` out tok, `0.25 MB` HTML, **`0.00M` swap** (`0` cap hits) |
| **Voxel Race — MAX SLO (`92 Worlds`)** | **`90/92` OK (`80/92` rich GL) · `23m 50.1s`** | `c=92` MAX SLO, **`1,396.9 t/s` pk (`+47.0%`!) / `729.0` avg (`+9.9%`!)**, `1,042,604` out tok, `2.74 MB` HTML, **`0.00M` swap** (`+12` rich GL vs W4; `14/14` tour worlds `0` JS err) |

> **Wave 5 Verification, Torture & Apple Silicon Thermal Proof (`results/wave5/`):**
> - **Same-Commit Fidelity (`638b6d9`):** Against `w5_kld128_pure_gold.json`, Wave 5 primary passes `<= 0.002000` with **`mean_prefix_kl = 0.001613`** (`0.000401` @ `4K`, `0.002825` @ `16K`, `p95 = 0.006243`, `max = 0.014191`, `top1 = 96.09%`, `top5 = 97.66%`), **`7/8` exact greedy texts**, **`8/8` first-token exact**, **`99.88%` token match rate**, and **`36/36` strict JSON byte-exact vs. Pure Gold**. `tool_audit.py --thinking-both`: **`7/7 PASSED`** (`0` leaks).
> - **13-Arm INT8 NAX Prefill Audit (Dead End Kept Default OFF):** Every tested INT8 activation-quantized prefill arm amplified through DeepSeek-V4.1's 40-layer discrete top-6/384 MoE router & sparse indexer (`mean_KL = 0.00975..0.0276` vs `0.00333` baseline on 16K). All remain opt-in only (`PF_INT8=0`, `PF_W4A8_MOE=0`, `PF_W4A8_GATE_UP_ONLY=0`, `PF_IDX_I8=0`, `FLASH_I8=0`).
> - **RULER `16K–128K` & Ugly-Diverse (`c=3, 17, 33, 60, 84, 120`):** `16/16 (100%)` multi-needle + `4/4` multi-hop QA, `ppl = 1.0767`, `6/6` JSON, `4/4` tools, `6/6` spot checks, `4096`-tok degeneration `rep16 = 0.0` PASS. Ugly-diverse: **`verdict = PASS`** (up from Wave 4 `FAIL`), `100%` OK (`0` err, `0` leaks, `0.00M` swap; `c=120`: `491.6` OFF / `493.3` `low`).
> - **`10,000`-Client Adversarial Chaos Torture (`c=128`, `seed=20261223`, `3h 37m`):** **`10,000 / 10,000 OK`** (`28.4 min` faster than W4; `0` failed, `0` 5xx/crash, `0` canary bleeds, `0` schema/tool violations, `0` DSML leaks, `0` repetition/NaN fails, `post_chaos_liveness_pass=true`, `peak_active = 347.20 GB`, `23.34M` prompt tok @ **`1,792.7 tok/s` `+16.1%`**, `439,803` comp tok @ **`33.78 tok/s` `+22.5%`**, `p50 TTFT = 12.61s` **`-39%`**, `p99 TTFT = 84.04s`). **`zero_swap_usage = PASS` (`0.00M → 0.00M`, `+0.00 MiB`!)**. Honest strict-threshold note: `zero_active_memory_leak = false` (`non_kv_active_delta = +6,635.5 MiB`, `kv_delta = +5,033.4 MiB` from 24G PC / 48G LRU / 8G KVC warm-up).
> - **Live Apple Silicon `IOReport`/`SMC`/`HID` Thermals & Clean `SIGTERM`:** `7.09h` Tier-2 IQ v2 (`51,345` samples, `99.65%` GPU busy): **`142.68 W` mean GPU** (`318.4 W` pd0r med / `350.8 W` pk), **`86.26 °C` die**, `2,513 rpm` fans, **`39.61%` CLTM `P8`** (cooler than W4 `54.83%` / `88.02 °C`). `3.55h` `10K` Chaos (`25,736` samples, `99.49%` GPU busy): **`173.70 W` mean GPU** (`325.2 W` pd0r med / `368.5 W` pk), `87.78 °C` die, `2,513 rpm` fans, **`69.79%` CLTM `P8`** (down from W4 `77.18%`). Graceful `SIGTERM` (`drainNvmeSpill()`): **`0` `MlxError`** across all 6 consecutive phase exits.

---

## Wave 4 vs. Wave 5 Comparison Card (4K Retina)

![Wave 4 vs Wave 5 Comparison 4K Retina Card](assets/hyperion-m5u-wave4-vs-wave5-comparison-4k.png)

## 92-World MAX SLO Voxel Race (`c=92` Matrix · Single Desktop Cube · 552B MoE)

![92-World Voxel Race Contact Sheet Wave 5](assets/voxel-race/hyperion-dsv41-1214-w5-92w-maxslo-contact-sheet-2k.jpg)

---

## Dual-Mode Same-Commit Verification (`638b6d9`: Pure-Precision Gold vs. Wave 5 Primary)

| Metric (`OFF`, `T=0.0`) | Pure-Precision Gold (`HEAD8=0, CED=off, PRUNE=0`) | Wave 5 Primary Speed Mode | Delta / Proof |
|---|---:|---:|---|
| **`4K` Cold Prefill** (`3,412t`) | `1,812.3 tok/s` (`1.88s`) | **`1,820.3 tok/s`** (`1.87s`) | `+0.4%` |
| **`16K` Cold Prefill** (`13,793t`) | `2,281.6 tok/s` (`6.05s`) | **`3,843.5 tok/s`** (`3.59s`) | **`+68.5%`** (`low` `5,286.7` = `2.32×`) |
| **`64K` Cold Prefill** (`55,476t`) | `2,634.5 tok/s` (`21.06s`) | **`4,854.9 tok/s`** (`11.43s`) | **`+84.3%`** (`low` `5,406.1` = `2.05×`) |
| **`c=1` / `c=64` / `c=88` / `c=92` OFF** | `126.9` / `1,061.4` (`0.91s`) / `1,368.9` (`0.70s`) / `1,403.7` (`0.61s`) | **`128.4`** / **`1,105.6`** (`0.58s`) / **`1,371.3`** (`0.54s`) / `1,397.1` (`0.56s`) | `-36%` p95 `c=64` · **`-8%` p95 `c=92`** |
| **KLD-128 vs. Pure Gold** | Reference (`0.000000`) | **`0.001613`** (`0.000401` @ `4K`, `0.002825` @ `16K`) | **`PASS <= 0.002`** (`96.09%` top-1, `97.66%` top-5) |
| **8-Prompt Greedy / 36-Turn JSON** | Reference (`8/8` / `36/36`) | **`7/8` exact · `8/8` 1st-tok · `99.88%` · `36/36` JSON** | 1-token diff on `g02_math_proof` pos 128 |

## Wave 1 → Wave 4 → Wave 5 Progression

| Metric | Wave 1 Baseline | Wave 4 (`2aee3de`) | Wave 5 (`638b6d9`) | Delta (vs W4 · vs W1) |
|---|---:|---:|---:|---|
| **MAX Goodput SLO (OFF)** | `c=8` · `166.9` (`1.35s`) | `c=88` · `1,340.6` (`0.97s`) | **`c=92` · `1,397.1` (`0.56s`)** | **`+4.2%` (`-42.6%` p95) · `8.37×` W1** |
| **MAX Goodput SLO (`low`, `T=1.0`)** | Crashed `c>=24` | **`c=40` · `670.3` (`0.57s`)** | `c=40` · `640.9` (`0.52s`)\* | `-4.4%` (`-8.4%` p95) |
| **Peak Aggregate (`OFF` / `low`)** | `166.9` OFF | `1,643.4` / `1,101.1` | **`1,652.3` / `1,113.5`** | **`+0.5%` / `+1.1%` · `9.90×` W1** |
| **Cold Prefill `1M` (`OFF` / `low`)** | `4,062.9` OFF | `3,465.5` / `3,483.3` | **`4,069.7` / `4,188.4`** | **`+17.4%` / `+20.2%` ★** |
| **`1M` Warm Cache TTFT** | `215.85s` (miss) | `12.36s` / `12.34s` | **`0.226s` / `0.266s`** | **`54.8×` / `46.5×` faster · `957×` W1 ★** |
| **Frontier IQ v2 (10P, `1,638` items)** | — | `89.15` [W4 fresh] | **`89.28` [W5 fresh]** | **`+0.13 pp` ★ NEW RECORD** |
| **OpenLLMs IQ v1 (7P, `1,108` items)** | `89.24` | **`92.20`** [W4 fresh] | `91.91` [W5 fresh] | `-0.29 pp` · **`+2.67 pp` W1** |
| **MMLU-Pro / BBEH-230 / MuSR-150** | `88.50%` / — / — | `89.50%` / `80.43%` / `73.33%` | **`91.00%` / `83.04%` / `74.00%`** | **`+1.50` / `+2.61` / `+0.67 pp` ★** |
| **Voxel MAX SLO** | — | `82/88` (`68` GL, `950` pk) | **`90/92` (`80` GL, `1,397` pk)** | **`+47.0%` pk · `+12` rich GL ★** |
| **10K Chaos Swap Delta / Wall** | — | `+0.44M` / `4h 05m` | **`0.00M` / `3h 37m`** | **`PASS` swap · `-28.4 min` ★** |

---

## Reproducible Wave 5 Launch Command

- **`mlx-serve` (`aae21a1`, `ReleaseFast`):** `sha256 745d766582b634ef71ad539e335467377fffa98283f18af850f6e42c0c83070a`
- **`nvfp4_ds41.dylib` (`6fd0ddb`, `ReleaseFast`):** `sha256 fe4b270928683d3daf4ae6ae9e2aadcb2db5ed4493ef8404b7e0edb5680f9820`

```bash
ulimit -n 16384
./scripts/launch_dsv41_wave5_b.sh
```

### Wave 5.1 Multi-Turn Stability & Clean File-Backed Engram Hotfix

- **`mlx-serve` (`de5c50d`, `ReleaseFast`):** `sha256 18220ecc5331f9857b6d6ab6e129ed2a0ab4c522b720d58b999690005b128fab` — releases `owns_decode_state` slots immediately at finish instead of retaining them in `Bound.seqs` (eliminates the `~1.43 GB/turn` wired GPU `State` leak on multi-turn `temp > 0` sessions).
- **`nvfp4_ds41.dylib` (`2838d4f`, `ReleaseFast`):** `sha256 9b85154864d7b290d4889717b276f3856aeaabc0e76a35763e561a9c793d0d81` — holds `ENGRAM_HOLD_LAYERS=1` (`101.4 GB` L1) in clean read-only file-backed shared `mmap` (`Table.holdFileMapped`) instead of dirty `MAP_ANONYMOUS` + `pread`, preventing VM-compressor / `low-swap` Jetsam kills under pressure.
- **Updated launch defaults (`scripts/launch_dsv41_wave5_b.sh`):** `PREFIX_CACHE_MEM=24GB`, `ENGRAM_LRU_MB=24576`, `ENGRAM_KVC_MB=4096`.
- **Reproducible patches:** [`patches/mlx-serve-wave5.patch`](patches/mlx-serve-wave5.patch) and [`patches/communityserve-nvfp4-ds41-wave5.patch`](patches/communityserve-nvfp4-ds41-wave5.patch).
- **Live verification ([`results/wave5/w5_multiturn_leak_fix_verify.json`](results/wave5/w5_multiturn_leak_fix_verify.json)):** 10-turn growing `temp=1.0, top_p=1.0` tool-enabled session (`10,028 → 12,225` tok, `9/9` prefix-cache hits) held **`+0 B` per-turn `live_kv_bytes` growth** (`12,347,392 B` fixed one-time `shell_slot` warmup state), **`102.02 GiB` clean file-backed `mmap`**, **`2.56–2.90 GiB` anonymous RAM**, **`0.16 GiB` compressor**, and **`0.00 MB` swap delta** (`89.0–95.0 t/s` turns 1–2, `77.95 t/s` avg). *(Wave 5 benchmark rows above remain anchored to their original verified Wave 5 SHAs `aae21a1` / `6fd0ddb`; full Wave 5.1 provenance is recorded in `results/wave5/w5_build_manifest.json`.)*

To run the **Same-Commit Pure-Precision Exact-Routing Gold** baseline:
```bash
ulimit -n 16384
NVFP4_DS41_HEAD8=0 NVFP4_DS41_HEAD8_RESCORE=0 \
NVFP4_DS41_CED_MIN_SKIP=999999999 NVFP4_DS41_CED_PYRAMID=0 \
NVFP4_DS41_PF_IDX_PRUNE=0 NVFP4_DS41_LONG_TOPK=0 \
NVFP4_DS41_PF_IDX_TOPK_SCHED=off NVFP4_DS41_PF_INT8=0 \
NVFP4_DS41_PF_W4A8_MOE=0 NVFP4_DS41_PF_W4A8_GATE_UP_ONLY=0 \
NVFP4_DS41_PF_IDX_I8=0 NVFP4_DS41_FLASH_I8=0 NVFP4_DS41_PF_ROUTER_BF16=0 \
./scripts/launch_dsv41_wave5_b.sh
```

## Credits
- Model: [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) (MIT)
- Inference engine & `PrecompiledGraph` PR #1785: [`ddalcu/mlx-serve`](https://github.com/ddalcu/mlx-serve) · `nvfp4_ds41` plugin
- 260 TOPS M5 INT8 NAX kernel library: [`davidtai/turbonax`](https://github.com/davidtai/turbonax)
- Metal/CPU profiling toolkit: [`jasontitus/metal-xray`](https://github.com/jasontitus/metal-xray)
- Canonical benchmark suite & `openllms-card/v3` standard: [`bonellisystems/openllms-bench`](https://github.com/bonellisystems/openllms-bench)
- Parallel 3D WebGL agent harness: [`ciru-ai/voxel-race`](https://github.com/ciru-ai/voxel-race)
