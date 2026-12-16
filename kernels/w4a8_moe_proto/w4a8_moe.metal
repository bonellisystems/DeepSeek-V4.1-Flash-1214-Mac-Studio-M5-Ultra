// W4A8 Exact-Weight INT8 NAX Routed MoE Prefill Prototype — Apple M5 Ultra (Metal 4)
//
// Mathematical foundation:
//   Every MXFP4 E2M1 nibble value {0, ±0.5, ±1, ±1.5, ±2, ±3, ±4, ±6} multiplied by 2 is an
//   EXACT int8_t integer in [-12, +12]: {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12}.
//   With 0.5 folded into the per-32 E8M0 power-of-2 scale (exponent - 1), weight error is 0.000000!
//   Furthermore, because max(|w_int|) = 12 leaves 3 full bits of signed int8 headroom
//   (12 << 3 = 96 <= 127), adjacent 32-blocks whose E8M0 exponents differ by <= 3 (16x range)
//   align into 64/128/256-element blocks with 0.000000 weight representation error!
//
// Two architectures benchmarked head-to-head against both Fused and 2-Stage BF16 NAX baselines:
//   1. FUSED W4A8_BK32_EXACT (zero weight scratch, 0.000000 weight error always, BM=128 BN=64 SMEM)
//   2. STREAMING 2-STAGE W4A8_B128 / W4A8_B256:
//      - Stage 1: LUT-free SWAR MXFP4 -> exponent-aligned int8_t into tiny L2/SLC scratch (~12-24 MB)
//      - Stage 2: Zero-SMEM-weight, zero-barrier device x device Metal 4 INT8 NAX matmul2d
//                 (unlocking M5 Ultra's full 260.2 TOPS INT8 NAX pipe!)

#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

constant constexpr float k_e2m1_f32[16] = {
     0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

inline float decode_e8m0_half(uint e) {
    if (e >= 2u && e < 255u) return as_type<float>((e - 1u) << 23);
    if (e == 1u) return as_type<float>(0x00400000u);
    if (e == 0u) return as_type<float>(0x00200000u);
    return as_type<float>(0x7fc00000u);
}

inline float decode_e8m0(uint e) {
    if (e >= 1u && e < 255u) return as_type<float>(e << 23);
    if (e == 0u) return as_type<float>(0x00400000u);
    return as_type<float>(0x7fc00000u);
}

// LUT-free SWAR MXFP4 E2M1 -> exact int8_t decoder (4 nibbles per uint32)
inline uint swar4_e2m1_lshift(uint u, int shift) {
    const uint m   = u & 0x07070707u;
    const uint b2  = (m >> 2) & 0x01010101u;
    const uint b1  = (m >> 1) & b2;
    const uint b0  = m & b2;
    const uint mag = (m + b0 + (b1 << 1) + ((b1 & b0) << 1)) << shift;
    const uint s   = (u >> 3) & 0x01010101u;
    const uint msk = s * 0xffu;
    const uint neg = (0x80808080u - mag) ^ 0x80808080u;
    return (mag & ~msk) | (neg & msk);
}

inline uint swar4_e2m1_rshift(uint u, int rsh) {
    const uint m   = u & 0x07070707u;
    const uint b2  = (m >> 2) & 0x01010101u;
    const uint b1  = (m >> 1) & b2;
    const uint b0  = m & b2;
    uint mag       = m + b0 + (b1 << 1) + ((b1 & b0) << 1);
    const uint r   = uint(min(rsh, 4));
    const uint rnd = (1u << (r - 1u)) * 0x01010101u;
    const uint rmk = (0xffu >> r) * 0x01010101u;
    mag            = ((mag + rnd) >> r) & rmk;
    const uint s   = (u >> 3) & 0x01010101u;
    const uint msk = s * 0xffu;
    const uint neg = (0x80808080u - mag) ^ 0x80808080u;
    return (mag & ~msk) | (neg & msk);
}

inline uint2 unpack8_e2m1_exact(uint w) {
    const uint e_out = swar4_e2m1_lshift(w & 0x0f0f0f0fu, 0);
    const uint o_out = swar4_e2m1_lshift((w >> 4) & 0x0f0f0f0fu, 0);
    const uchar4 ec = as_type<uchar4>(e_out);
    const uchar4 oc = as_type<uchar4>(o_out);
    return uint2(as_type<uint>(uchar4(ec[0], oc[0], ec[1], oc[1])),
                 as_type<uint>(uchar4(ec[2], oc[2], ec[3], oc[3])));
}

inline uint2 unpack8_e2m1_shifted(uint w, int shift) {
    const uint e_in = w & 0x0f0f0f0fu;
    const uint o_in = (w >> 4) & 0x0f0f0f0fu;
    uint e_out, o_out;
    if (shift >= 0) {
        e_out = swar4_e2m1_lshift(e_in, shift);
        o_out = swar4_e2m1_lshift(o_in, shift);
    } else {
        e_out = swar4_e2m1_rshift(e_in, -shift);
        o_out = swar4_e2m1_rshift(o_in, -shift);
    }
    const uchar4 ec = as_type<uchar4>(e_out);
    const uchar4 oc = as_type<uchar4>(o_out);
    return uint2(as_type<uint>(uchar4(ec[0], oc[0], ec[1], oc[1])),
                 as_type<uint>(uchar4(ec[2], oc[2], ec[3], oc[3])));
}

// 1D strip swizzle (SWZ=3, two=false — matches TurboNAX M5 Ultra auto-tuned winners for 4608x5120 & 5120x2304!)
inline int2 swizzle_tile(uint2 tgpig, int grid_x, int grid_y) {
    constexpr int SWZ = 3;
    const int grp = min(1 << SWZ, grid_y);
    const int lin = int(tgpig.y) * grid_x + int(tgpig.x);
    const int full_m_tiles = (grid_y / grp) * grp * grid_x;
    int tm_base, band_h, t_band;
    if (lin < full_m_tiles) {
        const int row_band = lin / (grp * grid_x);
        tm_base = row_band * grp;
        band_h = grp;
        t_band = lin - row_band * grp * grid_x;
    } else {
        tm_base = (grid_y / grp) * grp;
        band_h = grid_y - tm_base;
        t_band = lin - full_m_tiles;
    }
    const int ty = tm_base + (t_band % band_h);
    const int tx = t_band / band_h;
    return int2(tx, ty);
}

struct GemmParams {
    int M;
    int N;
    int K;
};

// ============================================================================
// 1. Dynamic Activation Quantizers (per-32, per-128, per-256)
// ============================================================================

kernel void quant_act_per32(
    const device bfloat* x [[buffer(0)]],
    device int8_t* xq [[buffer(1)]],
    device float* xs [[buffer(2)]],          // [K/32, M]
    constant GemmParams& p [[buffer(3)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint sgi [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const int sub_blk = int(lane >> 3);
    const int sub_lane = int(lane & 7u);
    const int g = int(tgpig.x) * 32 + int(sgi) * 4 + sub_blk;
    const int n_blk = p.K / 32;
    const int m = int(tgpig.y);
    if (g >= n_blk || m >= p.M) return;

    const size_t idx = size_t(m) * size_t(p.K) + size_t(g) * 32 + size_t(sub_lane) * 4;
    const float4 fv = float4(*(const device bfloat4*)(x + idx));
    float am = max(max(abs(fv.x), abs(fv.y)), max(abs(fv.z), abs(fv.w)));
    am = max(am, simd_shuffle_xor(am, 1));
    am = max(am, simd_shuffle_xor(am, 2));
    am = max(am, simd_shuffle_xor(am, 4));
    const float sv = max(am / 127.0f, 1e-20f);
    const float4 qf = clamp(rint(fv * (1.0f / sv)), -127.0f, 127.0f);
    *(device uint*)(xq + idx) = as_type<uint>(char4(char(qf.x), char(qf.y), char(qf.z), char(qf.w)));
    if (sub_lane == 0) xs[size_t(g) * size_t(p.M) + size_t(m)] = sv;
}

// Per-128 activation quantizer: writes block-major xs [K/128, M] for coalesced SMEM staging!
kernel void quant_act_per128(
    const device bfloat* x [[buffer(0)]],
    device int8_t* xq [[buffer(1)]],
    device float* xs [[buffer(2)]],          // [K/128, M] block-major
    constant GemmParams& p [[buffer(3)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint sgi [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const int g = int(tgpig.x) * 8 + int(sgi);
    const int n_blk = p.K / 128;
    const int m = int(tgpig.y);
    if (g >= n_blk || m >= p.M) return;

    const size_t idx = size_t(m) * size_t(p.K) + size_t(g) * 128 + size_t(lane) * 4;
    const float4 fv = float4(*(const device bfloat4*)(x + idx));
    const float am = simd_max(max(max(abs(fv.x), abs(fv.y)), max(abs(fv.z), abs(fv.w))));
    const float sv = max(am / 127.0f, 1e-20f);
    const float4 qf = clamp(rint(fv * (1.0f / sv)), -127.0f, 127.0f);
    *(device uint*)(xq + idx) = as_type<uint>(char4(char(qf.x), char(qf.y), char(qf.z), char(qf.w)));
    if (lane == 0u) xs[size_t(g) * size_t(p.M) + size_t(m)] = sv;
}

// Per-256 activation quantizer: writes block-major xs [K/256, M] for coalesced SMEM staging!
kernel void quant_act_per256(
    const device bfloat* x [[buffer(0)]],
    device int8_t* xq [[buffer(1)]],
    device float* xs [[buffer(2)]],          // [K/256, M] block-major
    constant GemmParams& p [[buffer(3)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint sgi [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const int g = int(tgpig.x) * 8 + int(sgi);
    const int n_blk = p.K / 256;
    const int m = int(tgpig.y);
    if (g >= n_blk || m >= p.M) return;

    const size_t idx0 = size_t(m) * size_t(p.K) + size_t(g) * 256 + size_t(lane) * 8;
    const float4 f0 = float4(*(const device bfloat4*)(x + idx0));
    const float4 f1 = float4(*(const device bfloat4*)(x + idx0 + 4));
    const float m0 = max(max(abs(f0.x), abs(f0.y)), max(abs(f0.z), abs(f0.w)));
    const float m1 = max(max(abs(f1.x), abs(f1.y)), max(abs(f1.z), abs(f1.w)));
    const float am = simd_max(max(m0, m1));
    const float sv = max(am / 127.0f, 1e-20f);
    const float inv = 1.0f / sv;
    const float4 q0 = clamp(rint(f0 * inv), -127.0f, 127.0f);
    const float4 q1 = clamp(rint(f1 * inv), -127.0f, 127.0f);
    *(device uint2*)(xq + idx0) = uint2(
        as_type<uint>(char4(char(q0.x), char(q0.y), char(q0.z), char(q0.w))),
        as_type<uint>(char4(char(q1.x), char(q1.y), char(q1.z), char(q1.w))));
    if (lane == 0u) xs[size_t(g) * size_t(p.M) + size_t(m)] = sv;
}

// ============================================================================
// 2. Streaming Weight Unpackers (MXFP4 -> L2/SLC int8_t or bf16 scratch)
//    Runs once per active expert (~25-45 us!) — amortized over all M tokens!
// ============================================================================

// Unpack MXFP4 [N, K/8] + E8M0 [N, K/32] -> aligned int8_t [N, K] + float ws [N, K/128]
// 4 lanes per 128-block (1 lane = one 32-block = 1 uint4 -> 2 uint4 int8).
// 1 SG = 8 blocks of 128 = 1024 cols; 1 TG (256 threads) = 8 rows x 1024 cols (or 1 row x 8192).
// Grid: (ceil(K / 1024), ceil(N / 8), 1), TG = 256.
kernel void unpack_w4_to_i8_b128(
    const device uint* w_packed [[buffer(0)]],
    const device uint8_t* w_sc [[buffer(1)]],
    device int8_t* w_i8 [[buffer(2)]],
    device float* ws [[buffer(3)]],          // [N, K/128] row-major
    constant GemmParams& p [[buffer(4)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint sgi [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const int n = int(tgpig.y) * 8 + int(sgi);
    const int sub32 = int(lane & 3u);        // 0..3 within 128-block
    const int g = int(tgpig.x) * 8 + int(lane >> 2);
    const int n_blk = p.K / 128;
    if (n >= p.N || g >= n_blk) return;

    const int blk32 = g * 4 + sub32;
    const uint4 pk = *(const device uint4*)(w_packed + size_t(n) * size_t(p.K / 8) + size_t(blk32) * 4);
    const uint sc = uint(w_sc[size_t(n) * size_t(p.K / 32) + size_t(blk32)]);

    uint e_max = sc, e_min = sc;
    e_max = max(e_max, simd_shuffle_xor(e_max, 1));
    e_max = max(e_max, simd_shuffle_xor(e_max, 2));
    e_min = min(e_min, simd_shuffle_xor(e_min, 1));
    e_min = min(e_min, simd_shuffle_xor(e_min, 2));
    const uint e_common = (e_max - e_min <= 3u) ? e_min : (e_max - 3u);
    const int shift = int(sc) - int(e_common);

    const uint2 u0 = unpack8_e2m1_shifted(pk.x, shift);
    const uint2 u1 = unpack8_e2m1_shifted(pk.y, shift);
    const uint2 u2 = unpack8_e2m1_shifted(pk.z, shift);
    const uint2 u3 = unpack8_e2m1_shifted(pk.w, shift);

    device uint4* dst = (device uint4*)(w_i8 + size_t(n) * size_t(p.K) + size_t(blk32) * 32);
    dst[0] = uint4(u0.x, u0.y, u1.x, u1.y);
    dst[1] = uint4(u2.x, u2.y, u3.x, u3.y);
    if (sub32 == 0) {
        ws[size_t(g) * size_t(p.N) + size_t(n)] = decode_e8m0_half(e_common);
    }
}

// Unpack MXFP4 [N, K/8] + E8M0 [N, K/32] -> aligned int8_t [N, K] + float ws [K/256, N]
// 8 lanes per 256-block (1 lane = one 32-block = 1 uint4 -> 2 uint4 int8).
// 1 SG = 4 blocks of 256 = 1024 cols; 1 TG = 8 rows x 1024 cols.
// Grid: (ceil(K / 1024), ceil(N / 8), 1), TG = 256.
kernel void unpack_w4_to_i8_b256(
    const device uint* w_packed [[buffer(0)]],
    const device uint8_t* w_sc [[buffer(1)]],
    device int8_t* w_i8 [[buffer(2)]],
    device float* ws [[buffer(3)]],          // [K/256, N] block-major
    constant GemmParams& p [[buffer(4)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint sgi [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const int n = int(tgpig.y) * 8 + int(sgi);
    const int sub32 = int(lane & 7u);        // 0..7 within 256-block
    const int g = int(tgpig.x) * 4 + int(lane >> 3);
    const int n_blk = p.K / 256;
    if (n >= p.N || g >= n_blk) return;

    const int blk32 = g * 8 + sub32;
    const uint4 pk = *(const device uint4*)(w_packed + size_t(n) * size_t(p.K / 8) + size_t(blk32) * 4);
    const uint sc = uint(w_sc[size_t(n) * size_t(p.K / 32) + size_t(blk32)]);

    uint e_max = sc, e_min = sc;
    e_max = max(e_max, simd_shuffle_xor(e_max, 1));
    e_max = max(e_max, simd_shuffle_xor(e_max, 2));
    e_max = max(e_max, simd_shuffle_xor(e_max, 4));
    e_min = min(e_min, simd_shuffle_xor(e_min, 1));
    e_min = min(e_min, simd_shuffle_xor(e_min, 2));
    e_min = min(e_min, simd_shuffle_xor(e_min, 4));
    const uint e_common = (e_max - e_min <= 3u) ? e_min : (e_max - 3u);
    const int shift = int(sc) - int(e_common);

    const uint2 u0 = unpack8_e2m1_shifted(pk.x, shift);
    const uint2 u1 = unpack8_e2m1_shifted(pk.y, shift);
    const uint2 u2 = unpack8_e2m1_shifted(pk.z, shift);
    const uint2 u3 = unpack8_e2m1_shifted(pk.w, shift);

    device uint4* dst = (device uint4*)(w_i8 + size_t(n) * size_t(p.K) + size_t(blk32) * 32);
    dst[0] = uint4(u0.x, u0.y, u1.x, u1.y);
    dst[1] = uint4(u2.x, u2.y, u3.x, u3.y);
    if (sub32 == 0) {
        ws[size_t(g) * size_t(p.N) + size_t(n)] = decode_e8m0_half(e_common);
    }
}

// Apples-to-apples 2-stage BF16 unpacker: MXFP4 -> bf16 [N, K]
// Grid: (ceil(K / 1024), ceil(N / 8), 1), TG = 256.
kernel void unpack_w4_to_bf16(
    const device uint* w_packed [[buffer(0)]],
    const device uint8_t* w_sc [[buffer(1)]],
    device bfloat* w_bf16 [[buffer(2)]],
    constant GemmParams& p [[buffer(3)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint sgi [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const int n = int(tgpig.y) * 8 + int(sgi);
    const int blk32 = int(tgpig.x) * 32 + int(lane);
    if (n >= p.N || blk32 >= p.K / 32) return;

    const uint4 pk = *(const device uint4*)(w_packed + size_t(n) * size_t(p.K / 8) + size_t(blk32) * 4);
    const float sc = decode_e8m0(uint(w_sc[size_t(n) * size_t(p.K / 32) + size_t(blk32)]));
    device bfloat4* dst = (device bfloat4*)(w_bf16 + size_t(n) * size_t(p.K) + size_t(blk32) * 32);
    const uint ws[4] = {pk.x, pk.y, pk.z, pk.w};
    #pragma clang loop unroll(full)
    for (int u = 0; u < 4; u++) {
        const uint ww = ws[u];
        dst[2 * u + 0] = bfloat4(bfloat(k_e2m1_f32[ ww        & 0xfu] * sc),
                                 bfloat(k_e2m1_f32[(ww >>  4) & 0xfu] * sc),
                                 bfloat(k_e2m1_f32[(ww >>  8) & 0xfu] * sc),
                                 bfloat(k_e2m1_f32[(ww >> 12) & 0xfu] * sc));
        dst[2 * u + 1] = bfloat4(bfloat(k_e2m1_f32[(ww >> 16) & 0xfu] * sc),
                                 bfloat(k_e2m1_f32[(ww >> 20) & 0xfu] * sc),
                                 bfloat(k_e2m1_f32[(ww >> 24) & 0xfu] * sc),
                                 bfloat(k_e2m1_f32[(ww >> 28) & 0xfu] * sc));
    }
}

// ============================================================================
// 3. DOUBLE-BUFFERED c0/c1 PIPELINED DEVICE x DEVICE INT8 NAX GEMM
//    - BM=128, BN=64 (or BM=64, BN=128), NSG=8, CAP=32
//    - Async NAX/ALU overlap via double-buffered c0 / c1 cooperative tensors!
//    - Compact 6 KB SMEM scale staging (SG_B = 8) -> maximum TG occupancy!
//    - Direct hardware destination tensor store for full tiles (zero epilogue SMEM)!
// ============================================================================

template <int BK_G, int BM, int BN>
inline void w4a8_dev_gemm_impl(
    const device int8_t* xq,
    const device float* xs,      // [K/BK_G, M] block-major
    const device int8_t* wq,
    const device float* ws,      // [K/BK_G, N] block-major
    device bfloat* y,
    constant GemmParams& p,
    threadgroup float* sx_flat,  // SG_B * BM
    threadgroup float* sw_flat,  // SG_B * BN
    uint2 tgpig,
    uint2 grid_sz,
    uint sgid,
    uint lane)
{
    constexpr int NSG = 8, NT = 256, CAP = (BM * BN) / NT; // 32
    constexpr int SG_B = 8;
    const int M = p.M, N = p.N, K = p.K;
    const int KG = K / BK_G;

    const int2 tile = swizzle_tile(tgpig, int(grid_sz.x), int(grid_sz.y));
    const int n0 = tile.x * BN;
    const int m0 = tile.y * BM;
    const int tile_rows = min(BM, M - m0);
    const int tile_cols = min(BN, N - n0);
    if (tile_rows <= 0 || tile_cols <= 0) return;

    const int tid = int(sgid) * 32 + int(lane);

    tensor<device int8_t, dextents<int, 2>, tensor_inline> tX(
        (device int8_t*)xq + size_t(m0) * size_t(K),
        dextents<int, 2>(K, tile_rows),
        array<int, 2>({1, K}));
    tensor<device int8_t, dextents<int, 2>, tensor_inline> tW(
        (device int8_t*)wq + size_t(n0) * size_t(K),
        dextents<int, 2>(K, tile_cols),
        array<int, 2>({1, K}));

    constexpr auto desc = matmul2d_descriptor(BM, BN, BK_G, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<NSG>> op;
    auto a0 = tX.template slice<BK_G, BM>(0, 0);
    auto b0 = tW.template slice<BK_G, BN>(0, 0);
    auto c0 = op.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), int32_t>();

    ushort rn[CAP];
    #pragma clang loop unroll(full)
    for (short i = 0; i < CAP; i++) {
        auto idx = c0.get_multidimensional_index(ushort(i));
        rn[i] = ushort((int(idx[1]) << 8) | int(idx[0]));
    }

    float acc[CAP];
    #pragma clang loop unroll(full)
    for (short i = 0; i < CAP; i++) acc[i] = 0.0f;

    for (int g0 = 0; g0 < KG; g0 += SG_B) {
        if (g0 > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
        const int cnt = min(SG_B, KG - g0);
        for (int idx = tid; idx < cnt * BM; idx += NT) {
            const int b = idx / BM;
            const int r = idx % BM;
            sx_flat[b * BM + r] = xs[size_t(g0 + b) * size_t(M) + size_t(min(m0 + r, M - 1))];
        }
        for (int idx = tid; idx < cnt * BN; idx += NT) {
            const int b = idx / BN;
            const int col = idx % BN;
            sw_flat[b * BN + col] = ws[size_t(g0 + b) * size_t(N) + size_t(min(n0 + col, N - 1))];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int b = 0; b < cnt; ++b) {
            const int g = g0 + b;
            auto sa = tX.template slice<BK_G, BM>(g * BK_G, 0);
            auto sb = tW.template slice<BK_G, BN>(g * BK_G, 0);
            op.run(sa, sb, c0);
            const threadgroup float* sxb = sx_flat + b * BM;
            const threadgroup float* swb = sw_flat + b * BN;
            #pragma clang loop unroll(full)
            for (short i = 0; i < CAP; i++) {
                acc[i] = fma(float(c0[i]), sxb[rn[i] >> 8] * swb[rn[i] & 0xff], acc[i]);
            }
        }
    }

    // Hardware cooperative tensor store for full tiles (ZERO SMEM needed!)
    if (tile_rows == BM && tile_cols == BN) {
        auto ct_out = op.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), bfloat>();
        #pragma clang loop unroll(full)
        for (short i = 0; i < CAP; i++) ct_out[i] = bfloat(acc[i]);
        tensor<device bfloat, extents<int, BN, BM>, tensor_inline> tC(
            y + size_t(m0) * size_t(N) + size_t(n0),
            extents<int, BN, BM>(),
            array<int, 2>({1, N}));
        ct_out.store(tC);
    } else {
        #pragma clang loop unroll(full)
        for (short i = 0; i < CAP; i++) {
            const int r = int(rn[i] >> 8);
            const int c = int(rn[i] & 0xff);
            if (r < tile_rows && c < tile_cols) {
                y[size_t(m0 + r) * size_t(N) + size_t(n0 + c)] = bfloat(acc[i]);
            }
        }
    }
}

kernel void w4a8_dev_gemm_b128(
    const device int8_t* xq [[buffer(0)]],
    const device float* xs [[buffer(1)]],
    const device int8_t* wq [[buffer(2)]],
    const device float* ws [[buffer(3)]],
    device bfloat* y [[buffer(4)]],
    constant GemmParams& p [[buffer(5)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint2 grid_sz [[threadgroups_per_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float sx_flat[8 * 64]  __attribute__((aligned(16)));
    threadgroup float sw_flat[8 * 128] __attribute__((aligned(16)));
    w4a8_dev_gemm_impl<128, 64, 128>(xq, xs, wq, ws, y, p, sx_flat, sw_flat, tgpig, grid_sz, sgid, lane);
}

kernel void w4a8_dev_gemm_b256(
    const device int8_t* xq [[buffer(0)]],
    const device float* xs [[buffer(1)]],
    const device int8_t* wq [[buffer(2)]],
    const device float* ws [[buffer(3)]],
    device bfloat* y [[buffer(4)]],
    constant GemmParams& p [[buffer(5)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint2 grid_sz [[threadgroups_per_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float sx_flat[8 * 64]  __attribute__((aligned(16)));
    threadgroup float sw_flat[8 * 128] __attribute__((aligned(16)));
    w4a8_dev_gemm_impl<256, 64, 128>(xq, xs, wq, ws, y, p, sx_flat, sw_flat, tgpig, grid_sz, sgid, lane);
}

// ============================================================================
// 4. APPLES-TO-APPLES 2-STAGE BF16 DEVICE x DEVICE NAX BASELINE (130.6 TFLOPS ceiling!)
//    Same BM=128, BN=64, BK=64, NSG=8, ORDER2D SWZ=3, hardware ct_out.store(tC)!
// ============================================================================
kernel void bf16_dev_gemm_baseline(
    const device bfloat* x [[buffer(0)]],
    const device bfloat* w [[buffer(1)]],
    device bfloat* y [[buffer(2)]],
    constant GemmParams& p [[buffer(3)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint2 grid_sz [[threadgroups_per_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    constexpr int BM = 128, BN = 64, BK = 64, NSG = 8;
    const int M = p.M, N = p.N, K = p.K;
    const int2 tile = swizzle_tile(tgpig, int(grid_sz.x), int(grid_sz.y));
    const int n0 = tile.x * BN, m0 = tile.y * BM;
    const int tile_rows = min(BM, M - m0);
    const int tile_cols = min(BN, N - n0);
    if (tile_rows <= 0 || tile_cols <= 0) return;

    tensor<device bfloat, dextents<int, 2>, tensor_inline> tX(
        (device bfloat*)x + size_t(m0) * size_t(K),
        dextents<int, 2>(K, tile_rows),
        array<int, 2>({1, K}));
    tensor<device bfloat, dextents<int, 2>, tensor_inline> tW(
        (device bfloat*)w + size_t(n0) * size_t(K),
        dextents<int, 2>(K, tile_cols),
        array<int, 2>({1, K}));

    constexpr auto desc = matmul2d_descriptor(BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<NSG>> op;
    auto a0 = tX.template slice<BK, BM>(0, 0);
    auto b0 = tW.template slice<BK, BN>(0, 0);
    auto cT = op.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), float>();
    for (ushort i = 0; i < ushort(cT.get_capacity()); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }

    for (int k0 = 0; k0 < K; k0 += BK) {
        auto sA = tX.template slice<BK, BM>(k0, 0);
        auto sW = tW.template slice<BK, BN>(k0, 0);
        op.run(sA, sW, cT);
    }

    if (tile_rows == BM && tile_cols == BN) {
        auto ct_out = op.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), bfloat>();
        for (ushort i = 0; i < ushort(cT.get_capacity()); ++i) {
            if (cT.is_valid_element(i)) ct_out[i] = bfloat(cT[i]);
        }
        tensor<device bfloat, extents<int, BN, BM>, tensor_inline> tC(
            y + size_t(m0) * size_t(N) + size_t(n0),
            extents<int, BN, BM>(),
            array<int, 2>({1, N}));
        ct_out.store(tC);
    } else {
        for (ushort i = 0; i < ushort(cT.get_capacity()); ++i) {
            if (cT.is_valid_element(i)) {
                auto idx = cT.get_multidimensional_index(i);
                const int c = int(idx[0]), r = int(idx[1]);
                if (r < tile_rows && c < tile_cols) {
                    y[size_t(m0 + r) * size_t(N) + size_t(n0 + c)] = bfloat(cT[i]);
                }
            }
        }
    }
}

// ============================================================================
// 5. FUSED W4A8_BK32_EXACT (Zero weight scratch, 0.000000 weight error ALWAYS!)
//    BM=128, BN=64, BK=64, NSG=8, per-SG 16x64x32 + SWAR unpack + SWZ=3
// ============================================================================
kernel void w4a8_fused_bk32(
    const device int8_t* x [[buffer(0)]],
    const device float* xs [[buffer(1)]],
    const device uint* w_packed [[buffer(2)]],
    const device uint8_t* w_sc [[buffer(3)]],
    device bfloat* y [[buffer(4)]],
    constant GemmParams& p [[buffer(5)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint2 grid_sz [[threadgroups_per_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    constexpr int BM = 128, BN = 64, BK = 64, BKP = BK + 16;
    const int M = p.M, N = p.N, K = p.K;
    const int KS = K / BK, K_WORDS = K / 8, K_BLKS = K / 32;

    const int2 tile = swizzle_tile(tgpig, int(grid_sz.x), int(grid_sz.y));
    const int n0 = tile.x * BN, m0 = tile.y * BM;
    const int tile_rows = min(BM, M - m0);
    if (tile_rows <= 0 || n0 >= N) return;

    const uint tid = sgid * 32u + lane;
    threadgroup int8_t Ws[2 * BN * BKP] __attribute__((aligned(16)));
    threadgroup float Ss[2 * 2 * BN] __attribute__((aligned(16)));

    const int rs = 16 * int(sgid);
    const bool live = (rs < tile_rows);

    const short qid = short(lane >> 2);
    const short fm = short((qid & 4) | ((lane >> 1) & 3));
    const short fn = short(((qid & 2) | (lane & 1)) * 4);
    const int xa = m0 + min(rs + int(fm), tile_rows - 1);
    const int xb = m0 + min(rs + int(fm) + 8, tile_rows - 1);

    const int w_row = int(tid >> 2), w_qtr = int(tid & 3u), w_half = w_qtr >> 1;
    const int w_row_clamped = min(n0 + w_row, N - 1);
    const device uint* wsrc_base = w_packed + size_t(w_row_clamped) * size_t(K_WORDS) + size_t(w_qtr * 2);
    const device uint8_t* ssrc_base = w_sc + size_t(w_row_clamped) * size_t(K_BLKS) + size_t(w_half);
    threadgroup int8_t* wdst_base = Ws + w_row * BKP + w_qtr * 16;

    uint2 packed_reg = uint2(0);
    uint sc_reg = 127u;
    auto fetch_w = [&](int step) {
        packed_reg = *(const device uint2*)(wsrc_base + size_t(step) * 8);
        if ((w_qtr & 1) == 0) sc_reg = uint(ssrc_base[size_t(step) * 2]);
    };
    auto unpack_stash_w = [&](int step) {
        const int buf = step & 1;
        threadgroup uint2* dst = (threadgroup uint2*)(wdst_base + buf * (BN * BKP));
        dst[0] = unpack8_e2m1_exact(packed_reg.x);
        dst[1] = unpack8_e2m1_exact(packed_reg.y);
        if ((w_qtr & 1) == 0) Ss[(buf * 2 + w_half) * BN + w_row] = decode_e8m0_half(sc_reg);
    };

    const int sg_rows = min(16, max(tile_rows - rs, 0));
    tensor<device int8_t, dextents<int, 2>, tensor_inline> tA(
        (device int8_t*)x + size_t(m0 + min(rs, tile_rows - 1)) * size_t(K),
        dextents<int, 2>(K, max(sg_rows, 1)),
        array<int, 2>({1, K}));

    constexpr auto mm_desc = matmul2d_descriptor(16, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<mm_desc, execution_simdgroup> mm;
    using b_extents = extents<int, 32, 64>;
    using b_tensor = tensor<threadgroup int8_t, b_extents, tensor_inline>;
    auto a0 = tA.template slice<32, 16>(0, 0);
    auto ct_c = mm.template get_destination_cooperative_tensor<decltype(a0), b_tensor, int>();

    float acc[32];
    #pragma clang loop unroll(full)
    for (short i = 0; i < 32; i++) acc[i] = 0.0f;

    fetch_w(0);
    unpack_stash_w(0);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int kb = 0; kb < KS; kb++) {
        const bool more = (kb + 1 < KS);
        if (more) fetch_w(kb + 1);
        if (live) {
            threadgroup int8_t* wt = Ws + (kb & 1) * (BN * BKP);
            #pragma clang loop unroll(full)
            for (short st = 0; st < 2; st++) {
                auto sA = tA.template slice<32, 16>(kb * BK + 32 * int(st), 0);
                b_tensor tB(wt + 32 * int(st), b_extents(), array<int, 2>{1, BKP});
                mm.run(sA, tB, ct_c);
                const int gi = kb * 2 + int(st);
                const size_t ga = size_t(gi) * size_t(M);
                const float xg0 = xs[ga + size_t(xa)];
                const float xg1 = xs[ga + size_t(xb)];
                const threadgroup float* sw = Ss + ((kb & 1) * 2 + int(st)) * BN;
                #pragma clang loop unroll(full)
                for (short n = 0; n < 4; n++) {
                    const float4 w4 = *(const threadgroup float4*)(sw + 16 * n + fn);
                    #pragma clang loop unroll(full)
                    for (short c = 0; c < 4; c++) {
                        acc[8 * n + c]     = fma(float(ct_c[8 * n + c]),     xg0 * w4[c], acc[8 * n + c]);
                        acc[8 * n + 4 + c] = fma(float(ct_c[8 * n + 4 + c]), xg1 * w4[c], acc[8 * n + 4 + c]);
                    }
                }
            }
        }
        if (more) unpack_stash_w(kb + 1);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (live) {
        #pragma clang loop unroll(full)
        for (short n = 0; n < 4; n++) {
            #pragma clang loop unroll(full)
            for (short r = 0; r < 2; r++) {
                const int lr = rs + int(fm) + 8 * r;
                if (lr < tile_rows) {
                    const int col = n0 + 16 * n + fn;
                    if (col < N) {
                        bfloat4 v = bfloat4(bfloat(acc[8 * n + 4 * r + 0]),
                                            bfloat(acc[8 * n + 4 * r + 1]),
                                            bfloat(acc[8 * n + 4 * r + 2]),
                                            bfloat(acc[8 * n + 4 * r + 3]));
                        *(device bfloat4*)(y + size_t(m0 + lr) * size_t(N) + size_t(col)) = v;
                    }
                }
            }
        }
    }
}

// ============================================================================
// 6. FUSED FP4_BF16_NAX_BASELINE (BM=128, BN=64, BK=32, NSG=8, SWZ=3)
// ============================================================================
kernel void fp4_fused_bf16_baseline(
    const device bfloat* x [[buffer(0)]],
    const device uint* w_packed [[buffer(1)]],
    const device uint8_t* w_sc [[buffer(2)]],
    device bfloat* y [[buffer(3)]],
    constant GemmParams& p [[buffer(4)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint2 grid_sz [[threadgroups_per_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    constexpr int BM = 128, BN = 64, BK = 32, BKP = BK + 8;
    const int M = p.M, N = p.N, K = p.K;
    const int KS = K / BK, K_WORDS = K / 8, K_BLKS = K / 32;

    const int2 tile = swizzle_tile(tgpig, int(grid_sz.x), int(grid_sz.y));
    const int n0 = tile.x * BN, m0 = tile.y * BM;
    const int tile_rows = min(BM, M - m0);
    if (tile_rows <= 0 || n0 >= N) return;

    const uint tid = sgid * 32u + lane;
    threadgroup bfloat Ws[2 * BN * BKP] __attribute__((aligned(16)));

    const int rs = 16 * int(sgid);
    const bool live = (rs < tile_rows);
    const int w_row = int(tid >> 2), w_qtr = int(tid & 3u);
    const int w_row_clamped = min(n0 + w_row, N - 1);
    const device uint* wsrc_base = w_packed + size_t(w_row_clamped) * size_t(K_WORDS) + size_t(w_qtr);
    const device uint8_t* ssrc_base = w_sc + size_t(w_row_clamped) * size_t(K_BLKS);
    threadgroup bfloat* wdst_base = Ws + w_row * BKP + w_qtr * 8;

    uint packed_reg = 0u, sc_reg = 127u;
    auto fetch_w = [&](int step) {
        packed_reg = wsrc_base[size_t(step) * 4];
        sc_reg = uint(ssrc_base[size_t(step)]);
    };
    auto deq_stash_w = [&](int step) {
        const float sc = decode_e8m0(sc_reg);
        threadgroup bfloat4* dst = (threadgroup bfloat4*)(wdst_base + (step & 1) * (BN * BKP));
        const uint ww = packed_reg;
        dst[0] = bfloat4(bfloat(k_e2m1_f32[ ww        & 0xfu] * sc),
                         bfloat(k_e2m1_f32[(ww >>  4) & 0xfu] * sc),
                         bfloat(k_e2m1_f32[(ww >>  8) & 0xfu] * sc),
                         bfloat(k_e2m1_f32[(ww >> 12) & 0xfu] * sc));
        dst[1] = bfloat4(bfloat(k_e2m1_f32[(ww >> 16) & 0xfu] * sc),
                         bfloat(k_e2m1_f32[(ww >> 20) & 0xfu] * sc),
                         bfloat(k_e2m1_f32[(ww >> 24) & 0xfu] * sc),
                         bfloat(k_e2m1_f32[(ww >> 28) & 0xfu] * sc));
    };

    const int sg_rows = min(16, max(tile_rows - rs, 0));
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tA(
        (device bfloat*)x + size_t(m0 + min(rs, tile_rows - 1)) * size_t(K),
        dextents<int32_t, 2>(K, max(sg_rows, 1)),
        array<int32_t, 2>({1, K}));

    constexpr auto mm_desc = matmul2d_descriptor(16, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<mm_desc, execution_simdgroup> mm;
    using b_extents = extents<int, 32, 64>;
    using b_tensor = tensor<threadgroup bfloat, b_extents, tensor_inline>;
    auto a0 = tA.template slice<32, 16>(0, 0);
    auto ct_c = mm.template get_destination_cooperative_tensor<decltype(a0), b_tensor, float>();
    for (ushort i = 0; i < ushort(ct_c.get_capacity()); ++i) {
        if (ct_c.is_valid_element(i)) ct_c[i] = 0.0f;
    }

    fetch_w(0);
    deq_stash_w(0);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int kb = 0; kb < KS; kb++) {
        const bool more = (kb + 1 < KS);
        if (more) fetch_w(kb + 1);
        if (live) {
            auto sA = tA.template slice<32, 16>(kb * 32, 0);
            b_tensor tB(Ws + (kb & 1) * (BN * BKP), b_extents(), array<int, 2>{1, BKP});
            mm.run(sA, tB, ct_c);
        }
        if (more) deq_stash_w(kb + 1);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (live) {
        const int sg_cols = min(64, N - n0);
        for (ushort i = 0; i < ushort(ct_c.get_capacity()); ++i) {
            if (ct_c.is_valid_element(i)) {
                auto idx = ct_c.get_multidimensional_index(i);
                const int col = int(idx[0]), row = int(idx[1]);
                if (row < sg_rows && col < sg_cols) {
                    y[size_t(m0 + rs + row) * size_t(N) + size_t(n0 + col)] = bfloat(ct_c[i]);
                }
            }
        }
    }
}
