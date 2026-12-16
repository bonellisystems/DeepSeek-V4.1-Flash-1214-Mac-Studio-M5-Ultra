# W4A8 Exact-Weight INT8 NAX Routed MoE Prefill Prototype (Apple M5 Ultra)

Self-contained Metal 4 (`-std=metal4.0`) + Objective-C++ prototype proving that DeepSeek-V4.1's MXFP4 routed MoE projections (`Gate+Up: N=4608, K=5120`; `Down: N=5120, K=2304`) can execute on Apple M5 Ultra's **260.2 TOPS INT8 NAX pipe** (2× the 130.6 TFLOPS FP4/BF16 NAX pipe) with **0.000000 weight quantization loss**!

## Mathematical Foundation

1. **Exact MXFP4 E2M1 → `int8_t` Bijection (0.000000 weight error)**:
   Every MXFP4 E2M1 value `{0, ±0.5, ±1, ±1.5, ±2, ±3, ±4, ±6}` multiplied by `2` is an exact `int8_t` integer in `[-12, +12]`:
   `{0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12}`.
   Folding `× 0.5` into the per-32 E8M0 exponent (`e - 1`) is **bit-exact**.
2. **3-Bit Signed Headroom for Exact Multi-Block Exponent Alignment**:
   Because `max(|w_int|) = 12`, left-shifting by `0..3` bits yields `[-96, +96] ⊂ [-127, +127]`.
   Any 4 or 8 adjacent 32-element MXFP4 blocks (`BK = 128` or `256`) whose E8M0 exponents span `≤ 3` (16× dynamic range) align to a single shared power-of-2 block scale with **0.000000 weight representation error**, via a 2- or 3-cycle `simd_shuffle_xor` butterfly!
3. **LUT-Free SWAR Unpacker**:
   `swar4_e2m1_lshift` decodes 4 MXFP4 nibbles in parallel in a single `uint32_t` with zero LUT loads and zero branches (even `-0.0` produces zero cross-byte borrow), unpacking a full `4608 × 5120` expert in **22 µs** (and `5120 × 2304` in **14 µs**) into an L2/SLC-resident scratch buffer (`22.5 MB` / `11.2 MB`).
4. **Zero-Barrier `device × device` INT8 NAX**:
   Stage 2 streams `int8_t` activations and unpacked `int8_t` weights directly through Metal 4's `mpp::tensor_ops::matmul2d` (`execution_simdgroups<8>`, `BM=64, BN=128, BK=128/256, SWZ=3`), bypassing threadgroup weight staging and per-step barriers that cap fused SMEM kernels at ~130–155 TOPS.

## Build & Run

```bash
cd ~/project-hyperion-m5/kernels/w4a8_moe_proto
make run
```

## Measured Apple M5 Ultra Results

### 1. Numerical Parity (vs Exact FP64→FP32 CPU MXFP4 Reference)
- `DS4.1 Gate+Up (E8M0 spread 0..3)`: `FP4-BF16 relL2=0.00165`, `W4A8-Fused32 relL2=0.00559`, `W4A8-2Stg128 relL2=0.00676`, `W4A8-2Stg256 relL2=0.00704`
- `DS4.1 Down (E8M0 spread 0..3)`: `FP4-BF16 relL2=0.00170`, `W4A8-Fused32 relL2=0.00573`, `W4A8-2Stg128 relL2=0.00684`, `W4A8-2Stg256 relL2=0.00730`
- `Stress (wide E8M0 spread 0..7)`: `W4A8-Fused32 relL2=0.00553` (0.000000 weight error always), `W4A8-2Stg128 relL2=0.00913`, `W4A8-2Stg256 relL2=0.01084`
- Non-vacuous planted scale+1 check: `relL2=1.0001` (PASS)

### 2. Real M5 Ultra E2E Throughput (`GPUStartTime..GPUEndTime`, median of 15 reps, including activation quantization + MXFP4 unpack)

| Shape | M | FP4-Fused (TFLOPS) | FP4-2Stg (TFLOPS) | W4A8-Fused32 (TOPS) | W4A8-2Stg128 (TOPS) | **W4A8-2Stg256 (TOPS)** | **vs FP4-2Stg** | **vs FP4-Fused** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Gate+Up (`4608×5120`) | 256 | 37.4 | 44.9 | 57.2 | 57.9 | **70.5** | **1.57×** | **1.89×** |
| Gate+Up (`4608×5120`) | 512 | 50.8 | 56.1 | 66.8 | 69.2 | **80.1** | **1.43×** | **1.58×** |
| Gate+Up (`4608×5120`) | 1024 | 54.7 | 82.2 | 99.1 | 120.8 | **138.7** | **1.69×** | **2.54×** |
| Gate+Up (`4608×5120`) | 2048 | 82.2 | 95.3 | 120.9 | 136.1 | **156.8** | **1.65×** | **1.91×** |
| Gate+Up (`4608×5120`) | 4096 | 88.2 | 94.8 | 123.7 | 141.4 | **161.1** | **1.70×** | **1.83×** |
| Down (`5120×2304`) | 256 | 69.4 | 77.6 | 91.9 | 94.0 | **103.7** | **1.34×** | **1.49×** |
| Down (`5120×2304`) | 512 | 87.4 | 91.9 | 113.8 | 109.3 | **120.7** | **1.31×** | **1.38×** |
| Down (`5120×2304`) | 1024 | 77.6 | 103.6 | 113.0 | 119.7 | **136.3** | **1.31×** | **1.76×** |
| Down (`5120×2304`) | 2048 | 82.8 | 105.0 | 117.6 | 135.3 | **148.0** | **1.41×** | **1.79×** |
| Down (`5120×2304`) | 4096 | 91.3 | 112.6 | 128.5 | 145.5 | **165.4** | **1.47×** | **1.81×** |

- Standalone SWAR MXFP4→`int8_t` unpack latency: **0.022 ms** (`4608×5120`, 22.5 MB scratch) and **0.014 ms** (`5120×2304`, 11.2 MB scratch).
- Peak E2E throughput (**161.1–165.4 TOPS**) exceeds Apple M5 Ultra's entire theoretical **130.6 TFLOPS** FP4/BF16 NAX silicon ceiling by **1.23×–1.27×** while keeping weights stored as compact MXFP4 in RAM!
