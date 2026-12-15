# Project Hyperion M5 (Codename — Private Wave 1)

> **Status:** Private Wave 1 exploration & engine shootout for **`DeepSeek-V4.1-Flash-1214`** (`552B` MoE + `196.6B` Engram + `14.2B` 3-layer DSpark MTP + Vision) on a single **Apple Mac Studio M5 Ultra (`512 GiB` Unified Memory · `1.2 TB/s` LPDDR5X · 80-core Apple10 Metal 4.1 NAX · 36-core CPU)**. Repo will be renamed once our winning engine & lossless pack are locked and ready to go public.

---

## 1. Architecture Delta: `1017` → `1214` (Verified Ground Truth)

- **`config.json` & `tokenizer_config.json`:** **100% byte-identical** to `deepseek-ai/DeepSeek-V4.1-Flash-1017` (`40` layers = `20` encoder + `20` decoder, `384` routed experts `top-6` + `1` shared expert, CSA2/SWA + sparse indexers, `4`-stream mHC, `L01`/`L14` Engram tables, `1,048,576` context, `3`-layer DSpark MTP).
- **Tensor index (`model.safetensors.index.json`):** Exact same `96,085` tensor keys (`0` added, `0` removed), **all `48 / 48` safetensors shards updated** (verified via HuggingFace LFS SHA256 OIDs — including both `94.56 GiB` FP8 Engram tables `model-00047/48`, so `1017` Engram tables cannot be reused).
- **Prompting & Tooling:** `1214` ships an official `chat_template.jinja` (`16,969` bytes) and updated `encoding/encoding.py` (`+5.9 KB`) adding native **parallel tool calling** and stronger long-horizon coding/computer-use trajectories (`Terminal-Bench 4.1: 39.2 → 61.1`, `Terminal-Bench Science: 11.3 → 46.5`, `OSWorld V2.1: 74.9 → 83.3`, ~1/3 fewer agent steps).

---

## 2. Lossless Weight Audit for 512 GiB Apple M5 Ultra

On a `512 GiB` M5 Ultra, **Engram (`188.83 GiB` FP8)** streams directly from internal APFS NVMe / page cache (`0 GiB` GPU wired RAM), leaving **`~288 GiB` resident GPU weights** and **`~210 GiB` free unified RAM** for `524K–1M` KV cache, high-concurrency slots, and OS headroom.

| Candidate Weight Pack | Disk / Resident GPU | Routed Experts (`557B`) | Trunk & Attention (`6B`) | Engram (`196.6B`) | DSpark MTP + Vision | Lossless Assessment |
|---|---:|---|---|---|---|---|
| **`deepseek-ai/DeepSeek-V4.1-Flash-1214`** *(Official Source)* | `475.26 GiB` / `~286 GiB` | **Exact native MXFP4** (`0.0000` KL) | **Exact native FP8** (`0.0000` KL) | **Exact native FP8** (`0.0000` KL) | **Exact native** | **GOLD-STANDARD SOURCE (0 re-quantization).** Base for both TensorFold (`efp4-p8-h8` / `efp4-g4s8-h8`) AND `mlx-serve` (`nvfp4_ds41` lossless + `HINT8-RF` prefill copy). |
| **`mlx-community/DeepSeek-V4.1-Flash-1214-oQ4e-ngram-mtp`** *(Ready Now)* | `476.76 GiB` / `~316 GiB` | **Exact native MXFP4** (0 re-quant) | **Exact native MXFP8** (0 re-quant) | **Exact native FP8** (0 re-quant) | **Exact native** | **BEST PRE-BUILT READY-TO-RUN 100% LOSSLESS MLX PACK.** Verified on M5 Ultra 512 GiB (`36s` load, 4 parallel tool calls, `183K` ctx @ `3,950 t/s`). |
| **`OpensourceWTF/DeepSeek-V4.1-Flash-1214-HINT8`** *(DavidTai — Upload In Progress)* | `~475 GiB` (`+2.57G` HINT8) / `~327 GiB` | **Exact native MXFP4** | **Exact MXFP8** decode + **`HINT8-RF`** (`>=1024` tok prefill on 260 TOPS NAX, `+0.000557` KLD vs f32 ctrl; opt-out `PRECISION=lossless`) | Pending FP8 or MXFP4 | **Exact native** | **Upload & `nvfp4_ds41` PR still in progress** as of `2026-12-15`. We can build the exact same `HINT8-RF` prefill strategy locally from the official source using `davidtai/turbonax`! |
| **`LibertAIDAI/DeepSeek-V4.1-Flash-1214-NVFP4`** *(Ready Now)* | `399.55 GiB` / `~302 GiB` | **Bit-exact MXFP4→NVFP4** | **Exact native FP8** | **Lossy MXFP4** (`cos 0.9934`) | **Exact native** | Saves `76 GiB` disk, but **Engram is lossy** (`cos 0.9934`) — runner-up behind true FP8-Engram packs. |
| **`TensorFold/DeepSeek-V4.1-Flash-1214-TFQ-Ultra-4.60bpw`** *(Skip)* | `498.10 GiB` / `308.9 GiB` | **Lossy `TFP6`** (`KL 0.0305`, `95.62%` Top-1, `+0.40%` PPL) | Exact | Exact FP8 | Exact | **Skip for lossless:** larger on disk & GPU than native MXFP4 while adding `0.0305` KL loss. |

---

## 3. Wave 1 Engine Shootout & M5 Ultra NAX Lessons

### Key Lessons from `turbonax`, `mlx-serve` PR #1785 & `metal-xray`
1. **260 TOPS INT8 NAX vs 130.6 TFLOPS BF16/FP8/FP4 (`davidtai/turbonax`):** On Apple M5 Ultra, `INT8 × INT8` NAX delivers **2× the hardware compute ceiling** of BF16/FP8/FP4. DavidTai's `HINT8-RF` strategy keeps **100% exact MXFP4/MXFP8** for decode/verify and stores a tiny **`2.57 GiB` Hadamard-rotated INT8 copy** of layers `0..19` trunk matrices (`wq_a+wkv`, `wq_b`, `wo_b`, `shared_gate_up`, `shared_down`) used **only in prefill `>= 1,024` tokens** (`+0.000557` KLD vs f32-attn control, `96.06%` vs `96.20%` top-1!).
2. **Eliminate Host CPU Dispatch Bubbles (`ddalcu/mlx-serve` PR #1785):** `PrecompiledGraph` replay + persistent output buffer pool + lazy CB chaining + BFS wavefront barrier scheduler cuts MLX CPU graph overhead from tens of ms to `0.7–1.7 ms`, driving Apple `xctrace` GPU utilization to **`99.04%`**.
3. **Hardware Profiling First (`jasontitus/metal-xray` + `cpu-xray`):** Zero-Xcode Metal dispatch profiling (`dispatch-profile`) + CPU profiling from Wave 1 Day 1 so every optimization targets a measured hardware bottleneck.

### Wave 1 Head-to-Head Engine Contenders (Same `1214` Lossless Weights)
- **Branch A — `ddalcu/mlx-serve` (+ PR #1785 `PrecompiledGraph` + `davidtai/turbonax` + `CommunityServe/plugins/nvfp4_ds41`):** Zero-Python Zig server, native OpenAI + Anthropic API, GPU Gumbel-Max DSpark (`#1665`), direct `oQ4e-ngram-mtp` & `nvfp4_ds41` support, direct `turbonax` `HINT8-RF` NAX integration.
- **Branch B — `bonellisystems/TensorFold` (`m5-merge` + Wave 1 `1214` Parallel-Tool + `HINT8-RF` NAX Prefill Upgrade):** Proven **`23/23` VulcanBench v4 & `90.77` IQ** on M5 Ultra `1017`, `5,350 tok/s` `131K` cold prefill, `1,054 tok/s` @ `128u`, zero MLX graph overhead, native GPU Gumbel-Coupled DSpark (`α=0.7`), and `R5-A@300` recurrent-depth looping + Nighttime Dreaming — upgraded with `turbonax`-inspired `260 TOPS` `HINT8-RF` INT8 NAX trunk prefill kernels & `1214` parallel tool calling.

### Wave 1 Verification Gates (Zero Intelligence Loss)
- Full-vocab KL / top-1 parity gate vs native FP8/MXFP4 reference (`0` silent drift)
- Parallel tool-calling & strict JSON/Anthropic `/v1/messages` audit (`tool_audit.py --thinking-both`, `0` DSML leaks)
- `bench_qwen4_51`-style fast parity + multi-needle `4K → 1M` + `openllms-bench` concurrency SLO cliff & `openllms-card/v2` Retina Card
- Apple Silicon `IOReport` + `SMC` thermal proof + `0.00M` swap + `metal-xray` dispatch timeline

## Credits
- Model: [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) (MIT)
- INT8 NAX kernel architecture & `PrecompiledGraph` reference: [`davidtai/turbonax`](https://github.com/davidtai/turbonax) · [`ddalcu/mlx-serve`](https://github.com/ddalcu/mlx-serve) (PR #1785)
- Metal/CPU profiling toolkit: [`jasontitus/metal-xray`](https://github.com/jasontitus/metal-xray)
- Native Metal 4.1 engine lineage: [`bonellisystems/TensorFold`](https://github.com/bonellisystems/TensorFold)
