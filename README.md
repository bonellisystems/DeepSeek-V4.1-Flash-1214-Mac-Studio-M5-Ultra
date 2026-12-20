# DeepSeek-V4.1-Flash-1214 (552B) on Single Apple Mac Studio M5 Ultra — Wave 3

> [!WARNING]
> **Wave 4 Staging Artifacts (`scripts/launch_dsv41_wave4.sh`, `scripts/dspark_self_distill.py`, `bench/adaptive_iq_proxy.py`, and Wave 4 tests) are BETA — NOT BENCHMARKED YET.** They have only passed unit/GPU tests and a short functional smoke check; full benchmark verification is pending. All verified performance and intelligence numbers below are from **Wave 3**.

![DeepSeek-V4.1-Flash-1214 Mac Studio M5 Ultra Wave 3 4K Retina Card](assets/hyperion-m5u-wave3-retina-4k.png)

## Canonical Benchmark Table (Thinking OFF & Effort `low`)

> **Pack & Sampling Fingerprint (Wave 3 Zero-Loss Champion — `0` Requantization of Trunk/MoE/Engram):** Official `deepseek-ai/DeepSeek-V4.1-Flash-1214` pure lossless pack (`hyperion--DeepSeek-V4.1-Flash-1214-lossless`: exact MXFP4 routed + 3-layer DSpark MTP experts, exact MXFP8 trunk/attention, untouched `188.83 GiB` FP8 NVMe-streamed Engram behind a 64-shard `48 GiB` S3-FIFO + CLOCK RAM cache with async prefetch, `HEAD8=1` LM head, `PF_INT8=0`, `PF_W4A8_MOE=0`, `PRECOMPILED_GRAPH=all`, `DRAFT_ALPHA=0.7` GPU Gumbel-coupled verification, `CED=256` replay + zero-rewind `sliceSnap` `6,400 MB` 1M hot prefix cache, `--no-pld` copy-free DSpark, **`320.0 GiB` peak wired RAM**, `~178 GiB` OS headroom, **`0.00M` swap delta**). Wave 3 KLD-128 is bit-identical (`0.000000` mean/max KL vs W3 lossless) and halves true exact `CED=0` KL error vs Wave 2 (`0.011753 → 0.005900`, `3.2×` lower max KL). Thinking OFF concurrency & prefill measured at greedy `T=0.0`; Effort `low` concurrency, prefill, and `high` IQ measured at stock `T=1.0, top_p=1.0`. Engine: `ddalcu/mlx-serve 26.11.4` (`ReleaseFast`, `sha256 8585a7089a0e`) + `nvfp4_ds41` (`sha256 c61d9196b430`).

### Speed, Concurrency & Long-Context (`16K → 1M`)

| Metric | Thinking OFF (`T=0.0`) | Effort `low` (`T=1.0` / `c=1` `T=0.0`) | Notes / Comparison |
|---|---:|---:|---|
| **`c=1` Prose** (`tok/s`) | `65.8` | **`73.3`** | 3-rep median (`70.5` `max`, `18–20 ms` warm TTFT) |
| **`c=1` Code** (`tok/s`) | **`118.9`** | **`112.8`** | **`+15.1%` `low`** vs W2 (`98.0`), beats Ciru RCS beta.34 (`109.0/107.6`) |
| **`c=1` Chat** (`tok/s`) | `86.4` | **`90.3`** | **`+8.4%` `low`** vs W2 (`83.3`), `90.8` `max`, `18–19 ms` warm TTFT |
| **`c=1` JSON** (`tok/s`) | **`91.6`** | `90.2` | Grammar-DSpark (`87.3` `max`, `9/9` valid JSON, `0` leaks) |
| **`c=1` Agentic** (`tok/s`) | `~148` (`378 ms` wall / 56t) | **`126.1`** | **`+6.7%` `low` / `+14.8%` `max` (`119.9`)**, `9/9` valid tools, **`7/7` `tool_audit`** |
| **`c=1` Concurrency** (agg `tok/s`) | **`131.7`** (`131.7`/u · `0.13s` p95) | `98.1` (`98.1`/u · `0.17s` p95) | `141.1` / `105.1` dec (SLO PASS) |
| **`c=2` Concurrency** (agg `tok/s`) | **`138.5`** (`69.3`/u · `0.29s` p95) | **`118.6`** (`59.3`/u · `0.36s` p95) | `74.0` / `63.4` dec (SLO PASS) |
| **`c=4` Concurrency** (agg `tok/s`) | **`219.5`** (`54.9`/u · `0.29s` p95) | **`172.2`** (`43.0`/u · `0.23s` p95) | OFF **`+19.3%`** vs W2 (`184.0`) (SLO PASS) |
| **`c=8` Concurrency** (agg `tok/s`) | **`359.1`** (`44.9`/u · `0.20s` p95) | **`253.7`** (`31.7`/u · `0.43s` p95) | `2.15×` W1 OFF (`166.9`) · `6.75×` lower p95 TTFT |
| **`c=16` Concurrency** (agg `tok/s`) | **`582.3`** (`36.4`/u · `0.26s` p95) | **`418.7`** (`26.2`/u · `0.35s` p95) | OFF `+5.7%` / `low` `+4.5%` vs W2 (SLO PASS) |
| **`c=32` Concurrency** (agg `tok/s`) | **`875.9`** (`27.4`/u · `0.36s` p95) | **`565.6`** (`17.7`/u · `0.55s` p95) | OFF **`+6.7%`** / `low` `+3.8%` vs W2 (SLO PASS) |
| **`c=64` Concurrency** (agg `tok/s`) | `1,133.2` (`17.7`/u · `0.70s` p95) | **`752.5`** (`11.8`/u · `1.13s` p95) | `low` **`+6.4%`** vs W2 (`707.2`); OFF `c=84` `1,354.9` (`0.94s`) |
| **`c=96` Concurrency** (agg `tok/s`) | **`1,416.1`** (`14.8`/u · `1.11s` p95) | **`919.8`** (`9.6`/u · `1.77s` p95) | OFF `+2.5%` / `low` `+4.9%` vs W2 |
| **`c=128` / Max Slots (`c=256`)** (agg `tok/s`) | **`1,514.5`** @ `c=128` (`1.38s`) · **`1,679.1`** @ `c=256` (`2.99s`) | **`986.9`** @ `c=128` (`2.39s`) · **`1,058.9`** @ `c=192` (`3.75s`) | `256/256` OK (`0` err); `low` `c=128` **`+20.1%`** vs W2 (`822.0`) |
| **Peak Aggregate** (`tok/s`) | **`1,679.1`** (`c=256`, `2.99s` p95) | **`1,058.9`** (`c=192`, `3.75s` p95) | **`+11.9%` OFF / `+20.8%` `low` vs W2** (`10.06×` W1 `166.9`) |
| **Max Goodput SLO** (`<2s` p95 & `≥15/u`) | **`c=92` · `1,383.5` (`15.04`/u · `1.07s` p95)** | **`c=40` · `628.3` (`15.71`/u · `0.52s` p95)** | `low` **`+14.2%` Goodput & `2.0×` lower p95 TTFT** vs W2; final `8585a708` spot `c=92` OFF: **`1,393.2` @ `0.96s`** |
| **Cold Prefill `4K`** (`tok/s`) | `3,650.4` (`0.93s`, `3,412t`) | **`4,203.1`** (`0.82s`, `3,435t`) | Warm TTFT **`105.3–114.0 ms`** (`2.4×` faster than W2 `273 ms`!) |
| **Cold Prefill `8K`** (`tok/s`) | `4,631.2` (`1.48s`, `6,845t`) | **`4,760.4`** (`1.45s`, `6,902t`) | Warm TTFT **`102.6–110.8 ms`** (`2.6×` faster than W2 `265 ms`!) |
| **Cold Prefill `16K`** (`tok/s`) | `4,741.3` (`2.91s`, `13,793t`) | **`5,293.9`** (`2.62s`, `13,859t`) | Warm TTFT **`107.3–108.0 ms`** (`2.5×` faster than W2 `271 ms`!) |
| **Cold Prefill `32K`** (`tok/s`) | `5,399.6` (`5.12s`, `27,654t`) | **`5,575.9`** (`4.96s`, `27,651t`) | Warm TTFT **`106.1–110.9 ms`** (`100%` hit) |
| **Cold Prefill `64K`** (`tok/s`) | `5,500.4` (`10.09s`, `55,476t`) | **`5,652.0`** (`9.78s`, `55,295t`) | **New all-time cold prefill peak** · warm **`107.8–114.8 ms`** (`100%` hit) |
| **Cold Prefill `128K`** (`tok/s`) | `5,408.2` (`20.49s`, `110,799t`) | **`5,567.3`** (`19.94s`, `110,993t`) | Warm TTFT **`114.3–114.5 ms`** (`970K t/s`, `100%` hit) |
| **Cold Prefill `256K`** (`tok/s`) | `5,241.7` (`42.28s`, `221,612t`) | **`5,390.8`** (`41.14s`, `221,801t`) | Warm TTFT **`122.6–125.3 ms`** (`1.81M t/s`, `100%` hit) |
| **Cold Prefill `512K`** (`tok/s`) | `4,745.6` (`93.48s`, `443,621t`) | `4,521.6` (`98.13s`, `443,695t`) | Warm TTFT **`135.6–135.9 ms`** (`3.27M t/s`, `100%` hit) |
| **Cold Prefill `1M`** (`tok/s`) | `3,819.5` (`232.5s`, `887,879t`) | `3,640.3` (`243.7s`, `887,178t`) | **Warm `1M` TTFT: `158.1 ms` OFF (`5.62M t/s`, `2.31×` W2 / `1,365×` W1!) / `272.8 ms` `low` (`3.25M t/s`, `1.69×` W2!)** |
| **Decode @ `1M` Depth** (`tok/s`) | **`97.5`** (`887,879t` prompt) | **`75.2`** (`887,178t` prompt) | `337.2–345.9 GiB` peak VRAM, `0.00M` swap |

### Intelligence (UK AISI `inspect_ai`) & Voxel World Building

| Benchmark | Result (`high` / `d=1`, `T=1.0`, `64K` cap) | Notes |
|---|---:|---|
| **Wave 3 Fast Gate Composite** (`--tier fast`, `443` items, 4 pillars) | **`85.27 / 100`** | **Fresh W3 live run** (`0` err · `0` DSML leaks · `0` harness TokenLimit kills · `0.00M` swap · `1.48M` tok) |
| **Frontier IQ v2 Composite** (`--tier 2`, `1,638` items, 10 pillars) | **`88.00 / 100`** `[W2 lossless carry]` | Full 10-pillar baseline (`0` err · `0` leaks · `4.73M` tok); W3 bit-identical (`0.000000` KL) & `2×` lower exact `CED=0` KL |
| **OpenLLMs IQ v1 Composite** (`--tier 1`, `1,108` items, 7 pillars) | **`91.96 / 100`** `[W2 lossless carry]` | `+2.72 pts` vs W1 (`89.24`); `0` err · `0` leaks |
| **AIME 2025 / AIME 2026** (`30 + 30`) | **`96.67% / 100.00%`** (`59/60`, **`98.34%`**) `[W2]` | `29/30` AIME25 · **`30/30 (100%)` AIME26**, `0` cut, `0` err |
| **HumanEval-164 Rush** (`164`) | **`98.78%`** (`162/164`) **[W3 live]** | Exact match vs W2 (`367.0s` @ `c=24`, `0` err, `0` leaks) |
| **IFEval Strict** (`200`) | **`97.12%`** `[W2 lossless carry]` | `96.5%` prompt-strict · `0` cut · `0` err |
| **GPQA Diamond** (`198`) | **`92.93%`** (`184/198`) `[W2 lossless carry]` | Beats 4× DGX Spark (`91.92%`) |
| **APPS-Competition** (`30`) | **`86.67%`** (`26/30`) `[W2 lossless carry]` | Un-truncated `--max-tokens 65536` |
| **MMLU-Pro** (`200` stratified) | **`89.00%`** (`178/200`) `[W2 lossless carry]` | 14 subjects, `0` err |
| **BFCL v3 Tools** (`256` v2 / `64` fast) | **`80.86%`** (`207/256` `[W2]`) · **`76.56%`** (`49/64` **[W3]**) | **`0` DSML leaks** · **`7/7` `tool_audit --thinking-both`** |
| **BBEH Extra Hard** (`115` fast / `230` v2) | **`84.35%`** **[W3 live 115]** (`82.17%` `[W2 230]`) | **`+2.18 pp`** vs W2 (`15/23` tasks at `100%`, `0` err) |
| **LiveBench** (`100` fast / `150` v2) | **`81.37%`** **[W3 live 100]** (`80.77%` `[W2 150]`) | **`+0.60 pp`** vs W2 (**`100.0%` reasoning · `95.0%` IF**, `0` err) |
| **MuSR Deductive** (`150` v2) | **`73.33%`** `[W2 lossless carry]` | `78.0%` Murder Mysteries · `60.0%` Object Placements · `82.0%` Team Allocation |
| **Voxel Race — 8 Worlds** (`ciru-ai/voxel-race`) | **`8/8` built (`5/8` WebGL) · `6m 56.6s`** **[W3]** | `thinking=none --no-tools T=1.0`, `334 t/s` pk / `221.2 t/s` avg, `92,166` out tok, `0.00M` swap |
| **Voxel Race — MAX SLO (`92 Worlds`)** | **`92/92` built (`78/92 = 84.8%` WebGL) · `25m 49.7s`** **[W3]** | `c=92` MAX SLO (**`71s` faster than W2's 88w!**), **`1,305.8 t/s` pk / `699.9 t/s` avg**, **`1.08M` out tok**, `2.78 MB` HTML, `0.00M` swap |

> **Wave 3 Verification, Torture & Apple Silicon Thermal Proof:**
> - **Zero-Loss & Exact `CED=0` Proof (`kld_natural_128.py` + `standard_bench.py`):** `kld128_wave3_final` vs `kld128_wave3_lossless` is **`mean_KL = 0.000000`, `max_KL = 0.000000`, `top1 = 100.00%`, `top5 = 100.00%` (bit-identical)**. Against the 16-probe exact `CED=0` oracle (`kld16_exact_ced0.json`), Wave 3's `CED=256` replay **halved** true exact KL error vs Wave 2's `CED=128` (`0.011753 → 0.005900`, `3.2×` lower max KL `0.0522 → 0.0162`). Wave 3 RULER `16K–128K` **`16/16 (100%)`** multi-needle + `4/4` multi-hop QA, **`PPL = 1.0698`** (exact match to W2), `6/6` JSON, `4/4` Tools, `6/6` Spot, `4096`-tok degeneration `rep16 = 0.0` PASS, and `tool_audit --thinking-both` **`7/7 PASS`** (`0` DSML leaks).
> - **Ugly-Concurrency Diverse-Expert (`bench_ugly_diverse.py`, `c=3, 17, 33, 60, 84, 120`, 128 distinct prompts / 8 domains):** **`100% PASS`** (`hard_fail=False`, `0` errors, `0` leaks, `312.4 GiB` max wired, `0.00M` swap; `c=120`: **`485.3`** OFF / **`470.2`** `low` [`+7.2%` vs W2 `438.8`]).
> - **`10,000`-Client Adversarial Chaos Torture (`tests/chaos_10k.py`, `c=128`, `--seed 20261217`, `2h 42m`):** **`10,000 / 10,000 OK`** (`0` failed, `0` 5xx/crash, `0` KV bleeds across `2,201` Ticket-ID checks, `0` schema violations across `1,824` JSON/tool calls, `0` DSML leaks, `0` `somaxconn` fails across `832` burst floods, `0` saved replays, **`0` `[admission] held`** — down from `1,143`!). Processed **`22.76M` prompt tokens @ `2,338.2 tok/s`** (`+22.8%` vs W2 `1,903.7`), while cutting overall **`p99` TTFT `3.29×`** (`253.0s → 76.8s`) and `kv_isolation_ticket` **`p99` `3.64×`** (`278.0s → 76.4s`). Peak wired RAM **`320.0 GiB`** (`<= 380 GiB`, `~178 GiB` OS headroom), `+450.9 MiB <= 512 MiB` active delta, **`0.00M` swap growth** (macOS reclaimed `8.00 MiB` of pre-existing idle OS swap from earlier `zig build test`: `23.56M → 15.56M`, `delta_mb = 0.0`).
> - **Live Apple Silicon `IOReport`/`SMC`/`HID` Thermals:** During the **2.0h Wave 3 IQ Fast Gate (`7,007s` @ `98.88%` GPU busy)**, GPU averaged `134.6 W` (`157.8 W` p90 pre-cap, `308.6 W` system median / `363.9 W` pk), peak `86.26 °C` HID die (`94.94 °C` TVDG), `2,512 rpm` fans (`69%`), `10.92%` CLTM P9. During the **2.7h `10,000`-client `99.68%`-busy chaos torture (`9,561s`)**, GPU sustained **`174.5 W` mean (`215.0 W` p90 pre-cap / `183.8 W` capped, `335.9 W` system median / `374.0 W` pk)**, `87.62 °C` HID die (`96.75 °C` TVDG), `2,512 rpm` fans, **`48.6%` CLTM P9** (less throttling than W2's `58.4%` P10 despite `+15.4 W` higher mean GPU draw).

---

## 92-World MAX SLO Voxel Race (`c=92` Matrix · Single Desktop Cube · 552B MoE)

![92-World Voxel Race Contact Sheet](assets/voxel-race/hyperion-dsv41-1214-w3-92w-maxslo-contact-sheet-2k.jpg)

---

## Wave 3 Engineering Breakthroughs (Wave 1 → Wave 2 → Wave 3 Progression)

| Metric | Wave 1 Baseline | Wave 2 Champion | Wave 3 Champion | W1 → W3 / W2 → W3 Gain |
|---|---:|---:|---:|---:|
| **MAX Goodput SLO (Thinking OFF)** | `c=8` · `166.9` (`1.35s`) | `c=88` · `1,335.3` (`0.95s`) | **`c=92` · `1,383.5` (`1.07s`)** *(spot `1,393.2` @ `0.96s`)* | **`11.5×` streams · `8.29×` W1 (`+3.6%` W2)** |
| **MAX Goodput SLO (Effort `low`, `T=1.0`)** | Crashed `c>=24` | `c=36` · `550.2` (`1.02s`) | **`c=40` · `628.3` (`0.52s`)** | **`+14.2%` Goodput & `2.0×` lower p95 vs W2** |
| **Peak Aggregate (OFF / `low`)** | `166.9` OFF | `1,500.2` / `876.9` | **`1,679.1` (`c=256`) / `1,058.9` (`c=192`)** | **`10.06×` W1 · `+11.9%` OFF / `+20.8%` `low` vs W2** |
| **Warm `1M` Prefix Cache TTFT** | `215.85s` (miss) | `365.2 ms` (`2.43M/s`) | **`158.1 ms` OFF (`5.62M/s`) · `272.8 ms` `low`** | **`1,365×` W1 · `2.31×` faster vs W2** |
| **Peak Cold Prefill (`64K`)** | `5,450` | `5,628.1` | **`5,652.0 tok/s` (`9.78s`)** | **New all-time cold peak** |
| **Solo `c=1` `Code` (`low`) / `Agentic` (`low`/`max`)** | `82.1` / `62.4` | `98.0` / `118.2` / `104.4` | **`112.8` / `126.1` / `119.9`** | **`+15.1%` Code `low` · `+14.8%` Agentic `max`** |
| **BBEH Extra Hard / LiveBench** | — | `82.17%` / `80.77%` (`230`/`150`) | **`84.35%` / `81.37%`** (`115`/`100` Fast Gate) | **`+2.18 pp` BBEH · `+0.60 pp` LiveBench** |
| **92w MAX SLO Voxel Race** | — | `88w` in `27m 01s` (`1,231` pk) | **`92w` in `25m 50s` (`1,305.8` pk, `78/92` GL)** | **+4 worlds, `71s` faster, `+6.1%` peak** |
| **`10K` Chaos `p99` TTFT & Admission Holds** | — | `253.0s` p99 (`278.0s` ticket) | **`76.8s` p99 (`76.4s` ticket) · `0` holds** | **`3.29×` lower p99 (`3.64×` ticket) · `1,143→0` holds** |
| **Peak Wired RAM (`XNU Safety Law`)** | `327.0 GiB` | `318.3 GiB` | **`320.0 GiB`** (`178 GiB` free, `0.00M` Δswap) | **XNU-safe with `256` active slots** |

### What Shipped in Wave 3 (4 Parallel Megacook Branches + 2 Chaos-Caught Scheduler Fixes)
1. **`256`-Slot Iterative Batched Prefill + Zero-Copy `verify_group_packed` (`mlx-serve` `run.zig`, `prefill_rows.zig`, `step.zig`, `dspark.zig`):** Lifted `MAX_BATCH_ROWS` `128 → 256` and `GROUP_MAX_TOKENS` `8192 → 16384`, replaced recursive `Group.arrive` with O(1)-stack two-phase `prefillGroupedIterative` (`stage()` + `flush()`), added zero-copy `verify_group_packed`, and fixed sampled group draft collapse — pushing OFF peak aggregate to **`1,679.1 tok/s` (`c=256`, `+11.9%`)**, Effort `low` MAX SLO to **`c=40 @ 628.3 tok/s` (`+14.2%`, `2.0×` lower p95 TTFT)**, and Effort `low` peak to **`1,058.9 tok/s` (`c=192`, `+20.8%`)**.
2. **`158.1 ms` Warm `1M` Prefix Cache (`2.31×` Faster) & `CED=256` Replay (`nvfp4_ds41/src/ds41/deepseek_v41.zig`):** Decoupled `SNAP_SLICE_SLACK = 128` (`ring_cap = 272`) and tracked exact `win_floor`/`ring_hi` across snapshots so `sliceSnap` restores `1M` cached contexts without rewind (**`365.2 → 158.1 ms` OFF = `5.62M tok/s`**, **`461.0 → 272.8 ms` `low` = `3.25M tok/s`**). Replaying `CED=256` rows into decoder/DSpark rings halved true exact `CED=0` KL error vs Wave 2 (`0.011753 → 0.005900`) and lifted `BBEH Extra Hard` `+2.18 pp` (`84.35%`) and `LiveBench` `+0.60 pp` (`81.37%`).
3. **`<= 16.0 KiB` Apple10 Solo Attention + GPU Batched Sampled Markov (`dec_attn_tile.metal`, `attn_dec_body.metal`, `markov_step.metal`, `markov.zig`):** Cut solo `dec_attn_tile` static TGEM `22.98 → 12.74 KiB` and `attn_split`/`attn_decode` `16.45 → 4.16 KiB` (`0-ULP` exact, restoring `2-TG/core` Apple10 occupancy), upgraded batched attention to exact `0+1+...+7` sequential order, and added GPU batched sampled Markov (`KL=0.000000`), jumping `c=1` `Code` `low` **`+15.1%`** (`98.0 → 112.8 tok/s`), `Agentic` `max` **`+14.8%`** (`104.4 → 119.9`), and `Chat` `low` **`+8.4%`** (`83.3 → 90.3`).
4. **16× Batched Lossless MXFP8 `wo_a` + `<= 16.0 KiB` `BK=32` MoE + Inline Tile-Scan (`deepseek_v41.zig`, `gather.zig`, `pf_route_scan.metal`, `moe_act.metal`):** Enabled `16`-span (`M=4096`) `wo_a` batching on pure lossless MXFP8 (`0-ULP` exact), locked `stagedPlan` to `BK=32` (`10.0 KiB <= 16.0 KiB` TGEM across every `M_e`), added inline `pf_route_scan` tile emission, and vectorized `bfloat4` `moe_act` — hitting **`5,652.0 tok/s` cold prefill @ 64K**.
5. **Chaos-Caught `PromiseLedger` Leak Fix + 3-Tier `selectTickPrefills` Scheduler (`mlx-serve` `runtime/loop.zig`, `finish.zig`, `admission/pending.zig`, `step.zig`):** Torturing Wave 3 at `c=128` caught and permanently fixed (with 5 new unit tests) two real upstream scheduler bugs: (a) decode-cancel & boundary-finish `PromiseLedger` leaks plus `N×` grouped prefill over-billing (`1,143 → 0` `[admission] held` stalls), and (b) monolithic `COLD_PREFILL_TICK_CAP = 16` FIFO slicing (`~450K`-token ticks) starving `1K–4K` non-streaming tickets. Replacing blind FIFO slicing with 3-tier `selectTickPrefills` (`COLD_PREFILL_TICK_TOKENS = 16384`, `MEDIUM_TAIL_LIMIT = 8192`, `30s`/`120s` anti-starvation) drove `10,000/10,000 OK` (`0` errors) while slashing `p99` TTFT **`3.29×`** (`253.0s → 76.8s`) and raising chaos prompt throughput `+22.8%` (`2,338.2 tok/s`).

---

## Reproducible Champion Launch Command (Wave 3)

- **`mlx-serve` (`ReleaseFast`):** `sha256 8585a7089a0e6ff279f446ccba27481540a7f6247e7968da92a1842157e5f4c4`
- **`nvfp4_ds41.dylib` plugin:** `sha256 c61d9196b430132cfb4b74051deff29307cbb72e6b5d9fcd01b7ad912d3cbda7`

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

## Wave 4 Staging Artifacts (BETA — Not Benchmarked Yet)

> [!CAUTION]
> **Status: BETA / Unbenchmarked.** The Wave 4 files currently on `main` (`scripts/launch_dsv41_wave4.sh`, `scripts/dspark_self_distill.py`, `bench/adaptive_iq_proxy.py`, `tests/test_encoding_parity.py`, `tests/test_adaptive_iq_proxy.py`, `tests/test_dspark_self_distill.py`) were pushed prior to running the full benchmark suite. Do **not** treat them as benchmarked or production-verified; use the **Wave 3** launch command above for verified results until Wave 4 benchmarks are completed.

## Credits
- Model: [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) (MIT)
- Inference engine & `PrecompiledGraph` PR #1785: [`ddalcu/mlx-serve`](https://github.com/ddalcu/mlx-serve) · `nvfp4_ds41` plugin
- 260 TOPS M5 INT8 NAX kernel library: [`davidtai/turbonax`](https://github.com/davidtai/turbonax)
- Metal/CPU profiling toolkit: [`jasontitus/metal-xray`](https://github.com/jasontitus/metal-xray)
- Canonical benchmark suite & `openllms-card/v3` standard: [`bonellisystems/openllms-bench`](https://github.com/bonellisystems/openllms-bench)
- Parallel 3D WebGL agent harness: [`ciru-ai/voxel-race`](https://github.com/ciru-ai/voxel-race)
