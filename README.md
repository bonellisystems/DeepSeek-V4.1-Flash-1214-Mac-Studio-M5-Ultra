# Project Hyperion M5 — Official `DeepSeek-V4.1-Flash-1214` (552B) on Single Apple Mac Studio M5 Ultra (Wave 2)

![DeepSeek-V4.1-Flash-1214 Mac Studio M5 Ultra Wave 2 Retina Card](assets/hyperion-m5u-wave2-retina-card.png)

## Canonical Benchmark Table (Thinking OFF & Effort `low`)

> **Pack & Sampling Fingerprint (Wave 2 Zero-Loss Champion — `0` Requantization of Trunk/MoE/Engram):** Official `deepseek-ai/DeepSeek-V4.1-Flash-1214` pure lossless pack (`hyperion--DeepSeek-V4.1-Flash-1214-lossless`: exact MXFP4 routed + 3-layer DSpark MTP experts, exact MXFP8 trunk/attention, untouched `188.83 GiB` FP8 NVMe-streamed Engram behind a 64-shard `48 GiB` S3-FIFO + CLOCK RAM cache with async prefetch, `HEAD8=1` LM head certified **`mean_KL = 0.000598 <= 0.002` PASS** on 128 high-entropy natural positions, `PF_INT8=0`, `PF_W4A8_MOE=0`, `PRECOMPILED_GRAPH=all`, `DRAFT_ALPHA=0.7` GPU Gumbel-coupled verification, `6,400 MB` 1M hot prefix cache, `--no-pld` copy-free DSpark, **`318.3 GiB` peak wired RAM**, `~183 GiB` OS headroom, **`0.00M` swap**). Thinking OFF concurrency & prefill measured at greedy `T=0.0`; Effort `low` concurrency, prefill, and `high` Frontier IQ v2 measured at stock `T=1.0, top_p=1.0`. Engine: `ddalcu/mlx-serve 26.11.4` (`ReleaseFast`, `3,786/3,786` tests) + `nvfp4_ds41` (`sha256 d7eb93834c85`).

### Speed, Concurrency & Long-Context (`16K → 1M`)

| Metric | Thinking OFF (`T=0.0`) | Effort `low` (`T=1.0` / `c=1` `T=0.0`) | Notes / Comparison |
|---|---:|---:|---|
| **`c=1` Prose** (`tok/s`) | `65.5` | `72.2` | 3-rep median (`78.2` `max`, `18–20 ms` warm TTFT) |
| **`c=1` Code** (`tok/s`) | **`118.6`** | `98.0` | 3-rep median (`99.1` `max`, `21 ms` warm TTFT) |
| **`c=1` Chat** (`tok/s`) | **`85.1`** | `83.3` | 3-rep median (`87.7` `max`, `19–22 ms` warm TTFT) |
| **`c=1` JSON** (`tok/s`) | `90.4` | **`92.3`** | Grammar-DSpark (`+54%` vs W1, `82.8` `max`, `0` leaks) |
| **`c=1` Agentic** (`tok/s`) | `~146` (`382 ms` wall / 56t) | **`118.2`** | `104.4` `max`, `9/9` valid tools, **`7/7` `tool_audit`** |
| **`c=1` Concurrency** (agg `tok/s`) | `127.7` (`127.7`/u · `0.20s` p95) | `110.5` (`110.5`/u · `0.30s` p95) | `141.7` / `127.0` dec (SLO PASS) |
| **`c=4` Concurrency** (agg `tok/s`) | `184.0` (`46.0`/u · `0.25s` p95) | `168.5` (`42.1`/u · `0.36s` p95) | `48.6` / `48.5` dec (SLO PASS) |
| **`c=8` Concurrency** (agg `tok/s`) | `346.2` (`43.3`/u · `0.20s` p95) | `248.3` (`31.0`/u · `0.43s` p95) | `2.07×` W1 OFF (`166.9`) · `6.65×` lower p95 TTFT |
| **`c=16` Concurrency** (agg `tok/s`) | `550.9` (`34.4`/u · `0.26s` p95) | `400.7` (`25.0`/u · `0.38s` p95) | `3.74×` W1 OFF; `low` `+35.5%` & `4.2×` lower p95 vs W1-G |
| **`c=32` Concurrency** (agg `tok/s`) | `820.9` (`25.7`/u · `0.39s` p95) | **`545.1`** (`17.0`/u · `0.56s` p95) | W1 crashed at `c>=24`; `low` `5.7×` lower p95 vs W1-G |
| **`c=64` Concurrency** (agg `tok/s`) | `1,189.1` (`18.6`/u · `0.69s` p95) | `707.2` (`11.1`/u · `1.00s` p95) | OFF `c=72` `1,213.4` · `c=80` `1,316.4` (`0.83s`) |
| **`c=96` Concurrency** (agg `tok/s`) | `1,381.7` (`14.4`/u · `1.04s` p95) | **`876.9`** (`9.1`/u · `1.83s` p95) | `low` Peak (`+50.3%`, `6.7×` faster TTFT vs W1-G) |
| **`c=128` / Max Slots** (agg `tok/s`) | **`1,500.2`** (`11.7`/u · `1.42s` p95) | `822.0` (`6.4`/u · `2.43s` p95) | `128/128` OK (`0` err, `0` `pread` samples, `0.00M` swap) |
| **Peak Aggregate** (`tok/s`) | **`1,500.2`** (`c=128`, `1.42s` p95) | **`876.9`** (`c=96`, `1.83s` p95) | **`8.99×`** W1 (`166.9`), `318.3 GiB` wired, `0.00M` swap |
| **Max Goodput SLO** (`<2s` p95 & `≥15/u`) | **`c=88` · `1,335.3` (`15.17`/u · `0.95s` p95)** | **`c=36` · `550.2` (`15.28`/u · `1.02s` p95)** | **`11×` streams / `8.00×` Goodput vs W1 (`c=8 @ 166.9`)** |
| **Cold Prefill `16K`** (`tok/s`) | `5,151.7` (`2.68s`, `13,793t`) | `4,935.7` (`2.81s`, `13,857t`; `5,247.2` `T=0`) | Warm TTFT `271.4–271.8 ms` (`100%` hit) |
| **Cold Prefill `32K`** (`tok/s`) | `4,916.5` (`5.62s`, `27,654t`) | `5,477.7` (`5.05s`, `27,649t`; `5,621.7` `T=0`) | Warm TTFT `270.1–279.8 ms` (`100%` hit) |
| **Cold Prefill `64K`** (`tok/s`) | **`5,599.5`** (`9.91s`, `55,476t`) | **`5,556.8`** (`9.95s`, `55,293t`; **`5,628.1`** `T=0`) | Warm TTFT `269.5–277.1 ms` (`100%` hit) |
| **Cold Prefill `128K`** (`tok/s`) | **`5,569.9`** (`19.89s`, `110,799t`) | **`5,430.2`** (`20.44s`, `110,991t`) | Warm TTFT `279.0–284.9 ms` (`100%` hit, `397K t/s`) |
| **Cold Prefill `256K`** (`tok/s`) | **`5,378.1`** (`41.21s`, `221,612t`) | **`5,113.3`** (`43.38s`, `221,799t`) | Warm TTFT `287.3–303.0 ms` (`100%` hit, `771K t/s`) |
| **Cold Prefill `512K`** (`tok/s`) | **`4,879.6`** (`90.91s`, `443,621t`) | `4,282.4` (`103.61s`, `443,693t`) | Warm TTFT `320.8–330.2 ms` (`100%` hit, `1.38M t/s`) |
| **Cold Prefill `1M`** (`tok/s`) | **`4,089.9`** (`217.1s`, `887,879t`) | **`3,763.1`** (`235.8s`, `887,176t`) | **Warm `1M` TTFT: `365.2 ms` OFF (`2.43M t/s`, `590×` vs W1!) / `461.0 ms` `low` (`1.92M t/s`)** |
| **Decode @ `1M` Depth** (`tok/s`) | **`98.5`** (`887,879t` prompt) | **`82.2`** (`887,176t` prompt) | `335.5–339.2 GiB` peak VRAM, `0.00M` swap |

### Intelligence (UK AISI `inspect_ai`) & Voxel World Building

| Benchmark | Result (`high` / `d=1`, `T=1.0`, `64K` cap) | Notes |
|---|---:|---|
| **Frontier IQ v2 Composite** (`1,638` items, 10 pillars) | **`88.00 / 100`** | **`0` errors · `0` DSML leaks · `0` token-limit kills · `0.00M` swap** (`4.73M` tok) |
| **OpenLLMs IQ v1 Composite** (`1,108` items, 7 pillars) | **`91.96 / 100`** | **`+2.72 pts`** vs Wave 1 (`89.24`); `0` errors · `0` leaks |
| **AIME 2025 / AIME 2026** (`30 + 30`) | **`96.67% / 100.00%`** (`59/60`, **`98.34%`**) | `29/30` AIME25 · **`30/30 (100%)` AIME26**, `0` cut, `0` err |
| **HumanEval-164 Rush** (`164`) | **`98.78%`** (`162/164`) | **`250.0s`** (`235.3` comp `tok/s` — **`2.52×`** faster than W1 `629s`!) |
| **IFEval Strict** (`200`) | **`97.12%`** | `96.5%` prompt-strict · `0` cut · `0` err |
| **GPQA Diamond** (`198`) | **`92.93%`** (`184/198`) | **`+4.04 pp`** vs W1 (`88.89%`) · beats 4× DGX Spark (`91.92%`) |
| **APPS-Competition** (`30`) | **`86.67%`** (`26/30`) | **`+16.67 pp`** vs W1 (`70.00%`, un-truncated `--max-tokens 65536`) |
| **MMLU-Pro** (`200` stratified) | **`89.00%`** (`178/200`) | `+0.50 pp` vs W1 (`88.50%`), 14 subjects, `0` err |
| **BFCL v3 Tools** (`256` stratified) | **`80.86%`** (`207/256`) | **`0` DSML leaks** · `7/7` `tool_audit --thinking-both` |
| **BBEH Extra Hard** (`230` v2) | **`82.17%`** | Frontier IQ v2 (23 BIG-Bench Extra Hard tasks, `0` err) |
| **LiveBench** (`150` v2) | **`80.77%`** | Contamination-free 5-domain (`0` err, `lxml` installed) |
| **MuSR Deductive** (`150` v2) | **`73.33%`** | `78.0%` Murder Mysteries · `60.0%` Object Placements · `82.0%` Team Allocation |
| **Voxel Race — 8 Worlds** (`ciru-ai/voxel-race`) | **`8/8` built (`6/8` WebGL) · `6m 45.1s`** | `thinking=none --no-tools T=1.0`, **`348 t/s` pk / `241 t/s` avg**, `97,549` out tok, `0.00M` swap |
| **Voxel Race — MAX SLO (`88 Worlds`)** | **`88/88` built (`70/88` WebGL) · `27m 01.0s`** | `11×8` matrix (`c=88` MAX SLO), **`1,231.2 t/s` pk / `645.3 t/s` avg**, **`1.05M` out tok**, `2.72 MB` HTML, `0.00M` swap |

> **Wave 2 Verification, Torture & Apple Silicon Thermal Proof (`0.00M` swap):**
> - **Zero-Loss Gate (`kld_natural_128.py`):** **`mean_KL = 0.000598 <= 0.002000` PASS** (`median = 0.000338`, `p95 = 0.001888`, `top1 = 96.88%` [`100%` math & tools], `top5 = 99.22%`, `H = 2.54 nats`) · `PPL = 1.0698` · `tool_audit --thinking-both` **`7/7 PASS`** (`0` leaks) · RULER `16K–128K` **`16/16 (100%)`** MN + `4/4` QA · `12/12` JSON · `8/8` Tools · `12/12` Spot · `4K` PASS.
> - **Ugly-Concurrency Diverse-Expert (`bench_ugly_diverse.py`, `c=3, 17, 33, 60, 84, 120`, 128 distinct prompts across 8 domains):** **`100% PASS`** (`0` errors, `0` leaks, `310.4 GiB` wired, `479.0 t/s` OFF / `438.8 t/s` `low` at `c=120`).
> - **`10,000`-Client Adversarial Chaos Torture (`tests/chaos_10k.py`, `c=128`, `2h 03m`):** **`10,000 / 10,000 PASS`**, ALL **`11/11` formal invariants PASS** (`1,680` jagged `1..64K`, `2,240` Ticket-ID KV isolation with `0` bleeds, `1,064` FIN/RST disconnects, `1,395` UTF-8/DSML injections, `1,711` strict JSON/tools, `1,078` repeat traps, `832` `somaxconn` floods; `318.3 GiB` peak wired, **`-41.8 MiB` non-KV active delta = zero leak**, `0.00M` swap).
> - **Live Apple Silicon `IOReport`/`SMC`/`HID` Thermals:** During the **7.0h Frontier IQ v2 run (`25,060s` @ `98.6%` GPU busy)**, GPU averaged `139.2 W` (`308 W` system `PD0R`), peak `85.9 °C` HID die (`2,514 rpm` fans = `69%`), with only **`0.14%` CLTM cap**. During the **2.0h `10,000`-client 99.6%-busy chaos torture (`7,248s`)**, GPU ran `195.2 W` p90 pre-cap / `171.7 W` capped (`159.1 W` mean, `319.3 W` system), `85.6 °C` HID die (`93.1 °C` TVDG), `2,513 rpm` fans, `58.4%` CLTM P10 with zero lockouts and `0.00M` swap.

---

## 88-World MAX SLO Voxel Race (`11×8` Matrix · Single Desktop Cube · 552B MoE)

![88-World Voxel Race Contact Sheet](assets/voxel-race/hyperion-dsv41-1214-w2-88w-maxslo-contact-sheet-2k.jpg)

---

## Wave 2 Engineering Breakthroughs (Wave 1 → Wave 2 Progression)

| Metric | Wave 1 Baseline | Wave 2 Champion | Gain |
|---|---:|---:|---:|
| **MAX Goodput SLO (Thinking OFF)** | `c=8` · `166.9 tok/s` (`1.35s` p95) | **`c=88` · `1,335.3 tok/s` (`0.95s` p95)** | **`11.0×` streams · `8.00×` Goodput** |
| **MAX Goodput SLO (Effort `low`, `T=1.0`)** | Crashed `c>=24` | **`c=36` · `550.2 tok/s` (`1.02s` p95)** | **`2.25×` streams · `+86%` vs W1-G** |
| **Peak Aggregate (`c=128` OFF / `c=96` `low`)** | `166.9 tok/s` | **`1,500.2` OFF / `876.9` `low`** | **`8.99×` peak** |
| **Warm `1M` Prefix Cache TTFT** | `215.85s` (cache miss) | **`365.2 ms` (`100%` hit · `2.43M tok/s`)** | **`590×` faster** |
| **Cold `1M` Prefill (`888K` real tok)** | `4,062.9 tok/s` | **`4,089.9 tok/s`** (`+14.5%` / `-25.5s` vs W1-G) | **`5.15×` exact 1M indexer (`224 TF`)** |
| **Solo `c=1` JSON (`Grammar-DSpark`)** | `60.1 tok/s` | **`90.4` OFF / `92.3` `low`** | **`+54%`** |
| **OpenLLMs IQ v1 Composite (`1,108` items)** | `89.24 / 100` (`16` cut @ 20K) | **`91.96 / 100`** (`0` err, `64K` un-cut) | **`+2.72 pts` (`+16.7pp` APPS, `+4.0pp` GPQA)** |
| **Frontier IQ v2 Composite (`1,638` items)** | — | **`88.00 / 100`** (`0` err, `0` leaks) | **`82.2%` BBEH · `80.8%` LiveBench · `73.3%` MuSR** |
| **HumanEval-164 Rush Wall Time** | `629s` (`108.3 t/s`) | **`250.0s` (`235.3 t/s`)** | **`2.52×` faster** |
| **Peak Wired RAM (`XNU Safety Law`)** | `327.0 GiB` (W1-G: `434–458 GiB`) | **`318.3 GiB`** (`183 GiB` free, `0.00M` swap) | **`-124 GiB` wired vs W1-G** |
| **`tool_audit --thinking-both`** | `6/7` (`tool_choice=required` fail) | **`7/7 PASS` (`0` leaks)** | **100% pass** |

### What Shipped in Wave 2 (4 Parallel Megacook Branches, `0` Regressions)
1. **Slab-Backed `RingSlab` + 1-Dispatch Fused `DSV41_ATTN_BATCHED` (`nvfp4_ds41/src/ds41/decode/attn.zig`, `kernels/dec_attn_tile.metal`):** Collapses `15,360 → 80` Metal launches/round, eliminates `61.2 GB/rd` partial traffic + `2.0 GB/rd` `sc.concat`, stays inside Apple10's `<= 16.0 KiB` TGEM occupancy cliff (`12.31 KiB`), and cuts `B=128, K=512` 40-layer attention from **`165.46 → 50.39 ms` (`3.28×` faster, `-115.07 ms/rd`, `0-ULP` exact)** while keeping sequential solo `red[NSG]` reduction for `0.000598` KLD-128 parity.
2. **5.15× Exact `INT8` NAX `1M` Streaming Indexer + 2.10× Radix `topk` + Low-`M_e` `A2` MoE (`pf_idx_score.metal`, `idx_nax.zig`, `topk.metal`, `gather.zig`, `flash_plan.zig`):** Exact `4-SG` `16.0 KiB` `INT8` NAX on `fp4_ue8m0` mantissas hits **`218–224 TFLOPS`** (`0.000e0` max diff, `0/32,768` L2 flips, `0/131,072` cand-2048 flips!), paired with a `12.15 KiB` 10-bit radix `topk.metal` (`2.10×` faster at 1M), `flash_plan.hgn=2` (`10.0 KiB`, `+8.3%`), and `scanTiles` `TileSlot` hoisting (`-40` launches/rd).
3. **Batched GPU `gumbel_reject_batch.metal` + Shared-Prefix `adopt_slot` Fix (`mlx-serve` `dspark.zig`, `driver.zig`, `plugin.zig`):** `5.3 KiB` TGEM Metal kernel replaces the `3.65 GB/rd` dense `f32` vocab materialization storm in stochastic DSpark verification (**`~22×` faster at `rows=768`: `2.563 ms` vs `~55–63 ms`**, 50,000-trial proof `KL < 0.0005` with `DRAFT_ALPHA=0.7`), lifting Effort `low` (`T=1.0`) MAX Goodput SLO `2.25×` (`c=16 → c=36`, `+86.1%` Goodput) and `c=96` peak `+50.3%` (`6.7×` lower p95 TTFT). Fixed shared-prefix `adopt_slot` via CoW `dsv41.cloneState` (`0` `group_prefill_declines`).
4. **64-Shard `48 GiB` S3-FIFO + CLOCK SSD Engram + Async Prefetch (`engram.zig`, `engram_decode.zig`, `drafter.zig`):** Eliminates `c=4..128` `edec` LRU bypass, coalesces 4 KiB scale reads per worker, and prefetches next-round Engram rows asynchronously behind Metal compute — cutting live `c=128` CPU `pread` samples from **`11,064 → 0`** (`91%+` GPU-bound!) while slashing wired RAM **`-124 GiB`** vs GPU-resident L1 (`442 → 318 GiB`, keeping `183 GiB` XNU OS headroom).
5. **Host & Scheduler Foundations (`mlx-serve 26.11.4`, `3,786/3,786` tests):** DSML `forcedToolOpener` (`7/7` `tool_audit`), `ToolForce` + DSpark compatibility, Grammar-Validated DSpark (`+54%` JSON), `forward_group` batched short-prompt prefill, PR #1785 `PrecompiledGraph` (`allow_fusion=false`), `6,400 MB` auto-sized 1M hot prefix cache (`365 ms` warm 1M), and `MAX_BATCH_ROWS=2048` zero-serial-overflow scheduling.

---

## Reproducible Champion Launch Command (Wave 2)

```bash
ulimit -n 16384
NVFP4_DS41_ENGRAM_RESIDENT=0 \
NVFP4_DS41_ENGRAM_LRU_MB=49152 \
NVFP4_DS41_PRECISION=lossless \
NVFP4_DS41_HEAD8=1 \
NVFP4_DS41_PF_INT8=0 \
NVFP4_DS41_PF_W4A8_MOE=0 \
NVFP4_DS41_PRECOMPILED_GRAPH=all \
NVFP4_DS41_DRAFT_ALPHA=0.7 \
TNX_GEMM_NO_DEAD_TG=1 \
~/tools/mlx-serve/zig-out/bin/mlx-serve \
  --serve --host 127.0.0.1 --port 8080 \
  --model ~/models/hyperion--DeepSeek-V4.1-Flash-1214-lossless \
  --no-vision --no-pld --max-concurrent 256 --warmup-full
```

---

## Credits
- Model: [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) (MIT)
- Inference engine & `PrecompiledGraph` PR #1785: [`ddalcu/mlx-serve`](https://github.com/ddalcu/mlx-serve) · `nvfp4_ds41` plugin
- 260 TOPS M5 INT8 NAX kernel library: [`davidtai/turbonax`](https://github.com/davidtai/turbonax)
- Metal/CPU profiling toolkit: [`jasontitus/metal-xray`](https://github.com/jasontitus/metal-xray)
- Canonical benchmark suite & `openllms-card/v3` standard: [`bonellisystems/openllms-bench`](https://github.com/bonellisystems/openllms-bench)
- Parallel 3D WebGL agent harness: [`ciru-ai/voxel-race`](https://github.com/ciru-ai/voxel-race)
