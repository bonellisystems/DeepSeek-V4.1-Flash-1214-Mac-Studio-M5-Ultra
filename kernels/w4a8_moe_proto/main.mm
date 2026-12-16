// Standalone Metal 4 M5 Ultra Parity + Roofline TOPS Harness for W4A8 Exact-Weight INT8 NAX Routed MoE Prefill.
// Benchmarks DeepSeek-V4.1's exact MoE shapes:
//   - Gate+Up: N = 4608, K = 5120
//   - Down:    N = 5120, K = 2304
// across M in {256, 512, 1024, 2048, 4096} tokens/expert.
//
// Compares ALL kernels 100% end-to-end (including activation quantization & MXFP4 unpacking inside the timed GPU CB):
//   1. FP4-Fused:    Fused MXFP4->BF16 SMEM + BF16 NAX
//   2. FP4-2Stg:     Streaming MXFP4->BF16 unpack + zero-barrier BF16 device x device NAX (~120 TFLOPS ceiling)
//   3. W4A8-Fused32: Zero-scratch exact per-32 W4A8 INT8 NAX (0.000000 weight error always)
//   4. W4A8-2Stg128: Streaming SWAR MXFP4->int8 (per-128 aligned) + zero-barrier INT8 device x device NAX
//   5. W4A8-2Stg256: Streaming SWAR MXFP4->int8 (per-256 aligned) + zero-barrier INT8 device x device NAX

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

struct GemmParams {
    int32_t M;
    int32_t N;
    int32_t K;
};

static constexpr float kE2M1[16] = {
     0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

static inline uint16_t f32_to_bf16(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return uint16_t(u >> 16);
}

static inline float bf16_to_f32(uint16_t b) {
    uint32_t u = uint32_t(b) << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

static inline float decode_e8m0_cpu(uint8_t e) {
    if (e >= 1 && e < 255) {
        uint32_t u = uint32_t(e) << 23;
        float f;
        memcpy(&f, &u, 4);
        return f;
    }
    if (e == 0) {
        uint32_t u = 0x00400000u;
        float f;
        memcpy(&f, &u, 4);
        return f;
    }
    return NAN;
}

struct ParityMetrics {
    double rel_l2;
    double max_abs;
    double cos_sim;
};

static ParityMetrics compare_bf16_vs_ref(const uint16_t* got_bf16, const float* ref_f32, size_t count) {
    double se = 0.0, ref_sq = 0.0, got_sq = 0.0, dot = 0.0, max_abs = 0.0;
    for (size_t i = 0; i < count; ++i) {
        double g = double(bf16_to_f32(got_bf16[i]));
        double r = double(ref_f32[i]);
        double d = g - r;
        se += d * d;
        ref_sq += r * r;
        got_sq += g * g;
        dot += g * r;
        max_abs = std::max(max_abs, std::abs(d));
    }
    double rel_l2 = std::sqrt(se / std::max(ref_sq, 1e-30));
    double cos_sim = dot / std::max(std::sqrt(ref_sq * got_sq), 1e-30);
    return {rel_l2, max_abs, cos_sim};
}

static void cpu_mxfp4_ref(
    const uint16_t* x_bf16,
    const uint32_t* w_packed,
    const uint8_t* w_sc,
    float* out_f32,
    int M_check, int N_check, int N_stride, int K)
{
    const int k_words = K / 8;
    const int k_blks = K / 32;
    for (int m = 0; m < M_check; ++m) {
        const uint16_t* xr = x_bf16 + size_t(m) * size_t(K);
        for (int n = 0; n < N_check; ++n) {
            const uint32_t* wr = w_packed + size_t(n) * size_t(k_words);
            const uint8_t* sr = w_sc + size_t(n) * size_t(k_blks);
            double acc = 0.0;
            for (int g = 0; g < k_blks; ++g) {
                double sc = double(decode_e8m0_cpu(sr[g]));
                double blk_dot = 0.0;
                for (int wj = 0; wj < 4; ++wj) {
                    uint32_t word = wr[g * 4 + wj];
                    int k0 = g * 32 + wj * 8;
                    for (int nib = 0; nib < 8; ++nib) {
                        uint32_t code = (word >> (nib * 4)) & 0xfu;
                        blk_dot += double(bf16_to_f32(xr[k0 + nib])) * double(kE2M1[code]);
                    }
                }
                acc += blk_dot * sc;
            }
            out_f32[size_t(m) * size_t(N_stride) + size_t(n)] = float(acc);
        }
    }
}

static id<MTLComputePipelineState> make_pso(id<MTLDevice> dev, id<MTLLibrary> lib, const char* name) {
    NSError* err = nil;
    id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name]];
    if (!fn) {
        fprintf(stderr, "ERROR: Metal function '%s' not found\n", name);
        exit(1);
    }
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
    if (!pso || err) {
        fprintf(stderr, "ERROR: Failed to create PSO for '%s': %s\n", name,
                err ? err.localizedDescription.UTF8String : "unknown");
        exit(1);
    }
    return pso;
}

template <typename EncodeFn>
static double bench_gpu_median_ms(id<MTLCommandQueue> q, int warmup, int reps, EncodeFn encode) {
    for (int i = 0; i < warmup; ++i) {
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [q commandBuffer];
            encode(cb);
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.error) {
                fprintf(stderr, "GPU error during warmup: %s\n", cb.error.localizedDescription.UTF8String);
                exit(1);
            }
        }
    }
    std::vector<double> times;
    times.reserve(reps);
    for (int i = 0; i < reps; ++i) {
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [q commandBuffer];
            encode(cb);
            [cb commit];
            [cb waitUntilCompleted];
            times.push_back((cb.GPUEndTime - cb.GPUStartTime) * 1e3);
        }
    }
    std::sort(times.begin(), times.end());
    return times[times.size() / 2];
}

int main(int argc, char** argv) {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) {
            fprintf(stderr, "ERROR: No Metal device available\n");
            return 1;
        }
        printf("=============================================================================================================================\n");
        printf("W4A8 Exact-Weight INT8 NAX Routed MoE Prefill Prototype — %s\n", dev.name.UTF8String);
        printf("=============================================================================================================================\n");

        NSError* err = nil;
        id<MTLLibrary> lib = nil;
        if (argc > 1) {
            NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:argv[1]]];
            lib = [dev newLibraryWithURL:url error:&err];
        } else {
            NSString* src = [NSString stringWithContentsOfFile:@"w4a8_moe.metal" encoding:NSUTF8StringEncoding error:&err];
            MTLCompileOptions* opts = [MTLCompileOptions new];
            opts.languageVersion = MTLLanguageVersion4_0;
            lib = [dev newLibraryWithSource:src options:opts error:&err];
        }
        if (!lib) {
            fprintf(stderr, "ERROR: Metal library load/compile failed: %s\n", err ? err.localizedDescription.UTF8String : "unknown");
            return 1;
        }

        id<MTLCommandQueue> queue = [dev newCommandQueue];
        id<MTLComputePipelineState> pso_q32       = make_pso(dev, lib, "quant_act_per32");
        id<MTLComputePipelineState> pso_q128      = make_pso(dev, lib, "quant_act_per128");
        id<MTLComputePipelineState> pso_q256      = make_pso(dev, lib, "quant_act_per256");
        id<MTLComputePipelineState> pso_unp_b128  = make_pso(dev, lib, "unpack_w4_to_i8_b128");
        id<MTLComputePipelineState> pso_unp_b256  = make_pso(dev, lib, "unpack_w4_to_i8_b256");
        id<MTLComputePipelineState> pso_unp_bf16  = make_pso(dev, lib, "unpack_w4_to_bf16");
        id<MTLComputePipelineState> pso_dev_b128  = make_pso(dev, lib, "w4a8_dev_gemm_b128");
        id<MTLComputePipelineState> pso_dev_b256  = make_pso(dev, lib, "w4a8_dev_gemm_b256");
        id<MTLComputePipelineState> pso_bf16_dev  = make_pso(dev, lib, "bf16_dev_gemm_baseline");
        id<MTLComputePipelineState> pso_fused32   = make_pso(dev, lib, "w4a8_fused_bk32");
        id<MTLComputePipelineState> pso_fp4_fused = make_pso(dev, lib, "fp4_fused_bf16_baseline");

        auto grid_64x128  = [](int M, int N) { return MTLSizeMake((N + 127) / 128, (M + 63) / 64, 1); };
        auto grid_128x64  = [](int M, int N) { return MTLSizeMake((N + 63) / 64, (M + 127) / 128, 1); };
        auto grid_q32     = [](int M, int K) { return MTLSizeMake((K + 1023) / 1024, M, 1); };
        auto grid_q128    = [](int M, int K) { return MTLSizeMake(((K / 128) + 7) / 8, M, 1); };
        auto grid_q256    = [](int M, int K) { return MTLSizeMake(((K / 256) + 7) / 8, M, 1); };
        auto grid_unpack  = [](int N, int K) { return MTLSizeMake((K + 1023) / 1024, (N + 7) / 8, 1); };

        // ------------------------------------------------------------------------------------
        // PART 1: Numerical Parity Verification vs Exact FP64->FP32 CPU MXFP4 Reference
        // ------------------------------------------------------------------------------------
        struct ParityCase { const char* label; int M, N, K, exp_spread; };
        ParityCase parity_cases[] = {
            {"DS4.1 Gate+Up (realistic E8M0 spread 0..3)", 128, 4608, 5120, 3},
            {"DS4.1 Down    (realistic E8M0 spread 0..3)", 128, 5120, 2304, 3},
            {"Stress        (wide E8M0 spread 0..7)     ", 128, 1024, 2304, 7},
        };

        printf("\n[1] NUMERICAL PARITY vs EXACT FP64->FP32 MXFP4 REFERENCE (0.000000 weight error when spread <= 3)\n");
        printf("%-44s | %-13s | %-13s | %-13s | %-13s | %-13s\n",
               "Case", "FP4-Fused", "FP4-2Stg", "W4A8-Fused32", "W4A8-2Stg128", "W4A8-2Stg256");
        printf("-----------------------------------------------------------------------------------------------------------------------------\n");

        std::mt19937 rng(42);
        std::normal_distribution<float> norm(0.0f, 1.0f);
        bool all_parity_ok = true;

        for (const auto& pc : parity_cases) {
            const int M = pc.M, N = pc.N, K = pc.K;
            GemmParams gp{M, N, K};

            id<MTLBuffer> buf_x      = [dev newBufferWithLength:size_t(M) * K * 2 options:MTLResourceStorageModeShared];
            id<MTLBuffer> buf_xq     = [dev newBufferWithLength:size_t(M) * K options:MTLResourceStorageModeShared];
            id<MTLBuffer> buf_xs32   = [dev newBufferWithLength:size_t(K / 32) * M * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> buf_xs128  = [dev newBufferWithLength:size_t(M) * (K / 128) * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> buf_xs256  = [dev newBufferWithLength:size_t(M) * (K / 256) * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> buf_w      = [dev newBufferWithLength:size_t(N) * (K / 8) * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> buf_wsc    = [dev newBufferWithLength:size_t(N) * (K / 32) options:MTLResourceStorageModeShared];
            id<MTLBuffer> buf_wi8    = [dev newBufferWithLength:size_t(N) * K options:MTLResourceStorageModeShared];
            id<MTLBuffer> buf_wbf16  = [dev newBufferWithLength:size_t(N) * K * 2 options:MTLResourceStorageModeShared];
            id<MTLBuffer> buf_ws128  = [dev newBufferWithLength:size_t(N) * (K / 128) * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> buf_ws256  = [dev newBufferWithLength:size_t(N) * (K / 256) * 4 options:MTLResourceStorageModeShared];

            id<MTLBuffer> buf_y_fp4f = [dev newBufferWithLength:size_t(M) * N * 2 options:MTLResourceStorageModeShared];
            id<MTLBuffer> buf_y_fp42 = [dev newBufferWithLength:size_t(M) * N * 2 options:MTLResourceStorageModeShared];
            id<MTLBuffer> buf_y_f32  = [dev newBufferWithLength:size_t(M) * N * 2 options:MTLResourceStorageModeShared];
            id<MTLBuffer> buf_y_128  = [dev newBufferWithLength:size_t(M) * N * 2 options:MTLResourceStorageModeShared];
            id<MTLBuffer> buf_y_256  = [dev newBufferWithLength:size_t(M) * N * 2 options:MTLResourceStorageModeShared];

            uint16_t* x_h = (uint16_t*)buf_x.contents;
            for (size_t i = 0; i < size_t(M) * K; ++i) x_h[i] = f32_to_bf16(norm(rng));
            uint32_t* w_h = (uint32_t*)buf_w.contents;
            for (size_t i = 0; i < size_t(N) * (K / 8); ++i) w_h[i] = rng();
            uint8_t* sc_h = (uint8_t*)buf_wsc.contents;
            std::uniform_int_distribution<int> edist(122, 122 + pc.exp_spread);
            for (size_t i = 0; i < size_t(N) * (K / 32); ++i) sc_h[i] = uint8_t(edist(rng));

            // 1. FP4-Fused & FP4-2Stg
            {
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:pso_fp4_fused];
                [enc setBuffer:buf_x offset:0 atIndex:0];
                [enc setBuffer:buf_w offset:0 atIndex:1];
                [enc setBuffer:buf_wsc offset:0 atIndex:2];
                [enc setBuffer:buf_y_fp4f offset:0 atIndex:3];
                [enc setBytes:&gp length:sizeof(gp) atIndex:4];
                [enc dispatchThreadgroups:grid_128x64(M, N) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                [enc setComputePipelineState:pso_unp_bf16];
                [enc setBuffer:buf_w offset:0 atIndex:0];
                [enc setBuffer:buf_wsc offset:0 atIndex:1];
                [enc setBuffer:buf_wbf16 offset:0 atIndex:2];
                [enc setBytes:&gp length:sizeof(gp) atIndex:3];
                [enc dispatchThreadgroups:grid_unpack(N, K) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                [enc setComputePipelineState:pso_bf16_dev];
                [enc setBuffer:buf_x offset:0 atIndex:0];
                [enc setBuffer:buf_wbf16 offset:0 atIndex:1];
                [enc setBuffer:buf_y_fp42 offset:0 atIndex:2];
                [enc setBytes:&gp length:sizeof(gp) atIndex:3];
                [enc dispatchThreadgroups:grid_128x64(M, N) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
            }

            // 2. W4A8-Fused32
            {
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:pso_q32];
                [enc setBuffer:buf_x offset:0 atIndex:0];
                [enc setBuffer:buf_xq offset:0 atIndex:1];
                [enc setBuffer:buf_xs32 offset:0 atIndex:2];
                [enc setBytes:&gp length:sizeof(gp) atIndex:3];
                [enc dispatchThreadgroups:grid_q32(M, K) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc setComputePipelineState:pso_fused32];
                [enc setBuffer:buf_xq offset:0 atIndex:0];
                [enc setBuffer:buf_xs32 offset:0 atIndex:1];
                [enc setBuffer:buf_w offset:0 atIndex:2];
                [enc setBuffer:buf_wsc offset:0 atIndex:3];
                [enc setBuffer:buf_y_f32 offset:0 atIndex:4];
                [enc setBytes:&gp length:sizeof(gp) atIndex:5];
                [enc dispatchThreadgroups:grid_128x64(M, N) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
            }

            // 3. W4A8-2Stg128
            {
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:pso_q128];
                [enc setBuffer:buf_x offset:0 atIndex:0];
                [enc setBuffer:buf_xq offset:0 atIndex:1];
                [enc setBuffer:buf_xs128 offset:0 atIndex:2];
                [enc setBytes:&gp length:sizeof(gp) atIndex:3];
                [enc dispatchThreadgroups:grid_q128(M, K) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                [enc setComputePipelineState:pso_unp_b128];
                [enc setBuffer:buf_w offset:0 atIndex:0];
                [enc setBuffer:buf_wsc offset:0 atIndex:1];
                [enc setBuffer:buf_wi8 offset:0 atIndex:2];
                [enc setBuffer:buf_ws128 offset:0 atIndex:3];
                [enc setBytes:&gp length:sizeof(gp) atIndex:4];
                [enc dispatchThreadgroups:grid_unpack(N, K) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                [enc setComputePipelineState:pso_dev_b128];
                [enc setBuffer:buf_xq offset:0 atIndex:0];
                [enc setBuffer:buf_xs128 offset:0 atIndex:1];
                [enc setBuffer:buf_wi8 offset:0 atIndex:2];
                [enc setBuffer:buf_ws128 offset:0 atIndex:3];
                [enc setBuffer:buf_y_128 offset:0 atIndex:4];
                [enc setBytes:&gp length:sizeof(gp) atIndex:5];
                [enc dispatchThreadgroups:grid_64x128(M, N) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
            }

            // 4. W4A8-2Stg256
            {
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:pso_q256];
                [enc setBuffer:buf_x offset:0 atIndex:0];
                [enc setBuffer:buf_xq offset:0 atIndex:1];
                [enc setBuffer:buf_xs256 offset:0 atIndex:2];
                [enc setBytes:&gp length:sizeof(gp) atIndex:3];
                [enc dispatchThreadgroups:grid_q256(M, K) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                [enc setComputePipelineState:pso_unp_b256];
                [enc setBuffer:buf_w offset:0 atIndex:0];
                [enc setBuffer:buf_wsc offset:0 atIndex:1];
                [enc setBuffer:buf_wi8 offset:0 atIndex:2];
                [enc setBuffer:buf_ws256 offset:0 atIndex:3];
                [enc setBytes:&gp length:sizeof(gp) atIndex:4];
                [enc dispatchThreadgroups:grid_unpack(N, K) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                [enc setComputePipelineState:pso_dev_b256];
                [enc setBuffer:buf_xq offset:0 atIndex:0];
                [enc setBuffer:buf_xs256 offset:0 atIndex:1];
                [enc setBuffer:buf_wi8 offset:0 atIndex:2];
                [enc setBuffer:buf_ws256 offset:0 atIndex:3];
                [enc setBuffer:buf_y_256 offset:0 atIndex:4];
                [enc setBytes:&gp length:sizeof(gp) atIndex:5];
                [enc dispatchThreadgroups:grid_64x128(M, N) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
            }

            const int M_chk = 16, N_chk = 512;
            std::vector<float> ref(size_t(M_chk) * N_chk);
            cpu_mxfp4_ref(x_h, w_h, sc_h, ref.data(), M_chk, N_chk, N_chk, K);

            auto extract_sub = [&](id<MTLBuffer> b) {
                std::vector<uint16_t> sub(size_t(M_chk) * N_chk);
                const uint16_t* src = (const uint16_t*)b.contents;
                for (int r = 0; r < M_chk; ++r) memcpy(sub.data() + size_t(r) * N_chk, src + size_t(r) * N, size_t(N_chk) * 2);
                return sub;
            };
            auto m_fp4f = compare_bf16_vs_ref(extract_sub(buf_y_fp4f).data(), ref.data(), ref.size());
            auto m_fp42 = compare_bf16_vs_ref(extract_sub(buf_y_fp42).data(), ref.data(), ref.size());
            auto m_f32  = compare_bf16_vs_ref(extract_sub(buf_y_f32).data(),  ref.data(), ref.size());
            auto m_128  = compare_bf16_vs_ref(extract_sub(buf_y_128).data(),  ref.data(), ref.size());
            auto m_256  = compare_bf16_vs_ref(extract_sub(buf_y_256).data(),  ref.data(), ref.size());

            printf("%-44s | relL2=%.5f | relL2=%.5f | relL2=%.5f | relL2=%.5f | relL2=%.5f\n",
                   pc.label, m_fp4f.rel_l2, m_fp42.rel_l2, m_f32.rel_l2, m_128.rel_l2, m_256.rel_l2);

            if (pc.N == 4608) {
                for (size_t i = 0; i < size_t(N) * (K / 32); ++i) sc_h[i] += 1;
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:pso_unp_b256];
                [enc setBuffer:buf_w offset:0 atIndex:0];
                [enc setBuffer:buf_wsc offset:0 atIndex:1];
                [enc setBuffer:buf_wi8 offset:0 atIndex:2];
                [enc setBuffer:buf_ws256 offset:0 atIndex:3];
                [enc setBytes:&gp length:sizeof(gp) atIndex:4];
                [enc dispatchThreadgroups:grid_unpack(N, K) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc setComputePipelineState:pso_dev_b256];
                [enc setBuffer:buf_xq offset:0 atIndex:0];
                [enc setBuffer:buf_xs256 offset:0 atIndex:1];
                [enc setBuffer:buf_wi8 offset:0 atIndex:2];
                [enc setBuffer:buf_ws256 offset:0 atIndex:3];
                [enc setBuffer:buf_y_256 offset:0 atIndex:4];
                [enc setBytes:&gp length:sizeof(gp) atIndex:5];
                [enc dispatchThreadgroups:grid_64x128(M, N) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                auto m_plant = compare_bf16_vs_ref(extract_sub(buf_y_256).data(), ref.data(), ref.size());
                printf("  -> Planted scale+1 check (non-vacuous): relL2=%.4f (must be > 0.5)\n", m_plant.rel_l2);
                if (m_plant.rel_l2 < 0.5) all_parity_ok = false;
            }
            if (m_fp4f.rel_l2 > 0.005 || m_fp42.rel_l2 > 0.005 || m_f32.rel_l2 > 0.008) all_parity_ok = false;
            if (pc.exp_spread <= 3 && (m_128.rel_l2 > 0.009 || m_256.rel_l2 > 0.009)) all_parity_ok = false;
        }
        printf("\nParity Status: %s\n", all_parity_ok ? "PASS (Exact-weight INT8 parity verified vs FP64 CPU MXFP4 reference!)" : "FAIL");
        if (!all_parity_ok) return 1;

        // ------------------------------------------------------------------------------------
        // PART 2: Real M5 Ultra GPU Performance (100% E2E: quant + unpack + NAX GEMM!)
        // ------------------------------------------------------------------------------------
        struct BenchShape { const char* name; int N, K; };
        BenchShape shapes[] = {{"MoE Gate+Up", 4608, 5120}, {"MoE Down   ", 5120, 2304}};
        int ms[] = {256, 512, 1024, 2048, 4096};

        printf("\n[2] M5 ULTRA REAL GPU E2E PERFORMANCE (GPUStartTime..GPUEndTime, median of 15 reps, incl. quant + unpack)\n");
        printf("%-11s %4s | %7s %6s | %7s %6s | %7s %6s | %7s %6s (%5s) | %7s %6s (%5s)\n",
               "Shape", "M",
               "FP4Fus", "TFLOPS",
               "FP42St", "TFLOPS",
               "W4Fus32", "TOPS",
               "W4-B128", "TOPS", "vs2St",
               "W4-B256", "TOPS", "vs2St");
        printf("-----------------------------------------------------------------------------------------------------------------------------\n");

        for (const auto& shp : shapes) {
            const int N = shp.N, K = shp.K, maxM = 4096;
            id<MTLBuffer> buf_x     = [dev newBufferWithLength:size_t(maxM) * K * 2 options:MTLResourceStorageModeShared];
            id<MTLBuffer> buf_xq    = [dev newBufferWithLength:size_t(maxM) * K options:MTLResourceStorageModeShared];
            id<MTLBuffer> buf_xs32  = [dev newBufferWithLength:size_t(K / 32) * maxM * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> buf_xs128 = [dev newBufferWithLength:size_t(maxM) * (K / 128) * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> buf_xs256 = [dev newBufferWithLength:size_t(maxM) * (K / 256) * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> buf_w     = [dev newBufferWithLength:size_t(N) * (K / 8) * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> buf_wsc   = [dev newBufferWithLength:size_t(N) * (K / 32) options:MTLResourceStorageModeShared];
            id<MTLBuffer> buf_wi8   = [dev newBufferWithLength:size_t(N) * K options:MTLResourceStorageModeShared];
            id<MTLBuffer> buf_wbf16 = [dev newBufferWithLength:size_t(N) * K * 2 options:MTLResourceStorageModeShared];
            id<MTLBuffer> buf_ws128 = [dev newBufferWithLength:size_t(N) * (K / 128) * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> buf_ws256 = [dev newBufferWithLength:size_t(N) * (K / 256) * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> buf_y     = [dev newBufferWithLength:size_t(maxM) * N * 2 options:MTLResourceStorageModeShared];

            memset(buf_x.contents, 0x3C, buf_x.length);
            memset(buf_w.contents, 0x5A, buf_w.length);
            memset(buf_wsc.contents, 125, buf_wsc.length);

            // Warm GPU clocks cleanly right before measuring M=256..4096
            {
                GemmParams gp_w{4096, N, K};
                bench_gpu_median_ms(queue, 5, 3, [&](id<MTLCommandBuffer> cb) {
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:pso_dev_b256];
                    [enc setBuffer:buf_xq offset:0 atIndex:0];
                    [enc setBuffer:buf_xs256 offset:0 atIndex:1];
                    [enc setBuffer:buf_wi8 offset:0 atIndex:2];
                    [enc setBuffer:buf_ws256 offset:0 atIndex:3];
                    [enc setBuffer:buf_y offset:0 atIndex:4];
                    [enc setBytes:&gp_w length:sizeof(gp_w) atIndex:5];
                    [enc dispatchThreadgroups:grid_64x128(4096, N) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc endEncoding];
                });
            }

            for (int M : ms) {
                GemmParams gp{M, N, K};
                const double ops = 2.0 * double(M) * double(N) * double(K);

                double ms_fp4f = bench_gpu_median_ms(queue, 5, 15, [&](id<MTLCommandBuffer> cb) {
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:pso_fp4_fused];
                    [enc setBuffer:buf_x offset:0 atIndex:0];
                    [enc setBuffer:buf_w offset:0 atIndex:1];
                    [enc setBuffer:buf_wsc offset:0 atIndex:2];
                    [enc setBuffer:buf_y offset:0 atIndex:3];
                    [enc setBytes:&gp length:sizeof(gp) atIndex:4];
                    [enc dispatchThreadgroups:grid_128x64(M, N) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc endEncoding];
                });

                double ms_fp42 = bench_gpu_median_ms(queue, 5, 15, [&](id<MTLCommandBuffer> cb) {
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:pso_unp_bf16];
                    [enc setBuffer:buf_w offset:0 atIndex:0];
                    [enc setBuffer:buf_wsc offset:0 atIndex:1];
                    [enc setBuffer:buf_wbf16 offset:0 atIndex:2];
                    [enc setBytes:&gp length:sizeof(gp) atIndex:3];
                    [enc dispatchThreadgroups:grid_unpack(N, K) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc setComputePipelineState:pso_bf16_dev];
                    [enc setBuffer:buf_x offset:0 atIndex:0];
                    [enc setBuffer:buf_wbf16 offset:0 atIndex:1];
                    [enc setBuffer:buf_y offset:0 atIndex:2];
                    [enc setBytes:&gp length:sizeof(gp) atIndex:3];
                    [enc dispatchThreadgroups:grid_128x64(M, N) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc endEncoding];
                });

                double ms_f32 = bench_gpu_median_ms(queue, 5, 15, [&](id<MTLCommandBuffer> cb) {
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:pso_q32];
                    [enc setBuffer:buf_x offset:0 atIndex:0];
                    [enc setBuffer:buf_xq offset:0 atIndex:1];
                    [enc setBuffer:buf_xs32 offset:0 atIndex:2];
                    [enc setBytes:&gp length:sizeof(gp) atIndex:3];
                    [enc dispatchThreadgroups:grid_q32(M, K) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc setComputePipelineState:pso_fused32];
                    [enc setBuffer:buf_xq offset:0 atIndex:0];
                    [enc setBuffer:buf_xs32 offset:0 atIndex:1];
                    [enc setBuffer:buf_w offset:0 atIndex:2];
                    [enc setBuffer:buf_wsc offset:0 atIndex:3];
                    [enc setBuffer:buf_y offset:0 atIndex:4];
                    [enc setBytes:&gp length:sizeof(gp) atIndex:5];
                    [enc dispatchThreadgroups:grid_128x64(M, N) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc endEncoding];
                });

                double ms_b128 = bench_gpu_median_ms(queue, 5, 15, [&](id<MTLCommandBuffer> cb) {
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:pso_q128];
                    [enc setBuffer:buf_x offset:0 atIndex:0];
                    [enc setBuffer:buf_xq offset:0 atIndex:1];
                    [enc setBuffer:buf_xs128 offset:0 atIndex:2];
                    [enc setBytes:&gp length:sizeof(gp) atIndex:3];
                    [enc dispatchThreadgroups:grid_q128(M, K) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc setComputePipelineState:pso_unp_b128];
                    [enc setBuffer:buf_w offset:0 atIndex:0];
                    [enc setBuffer:buf_wsc offset:0 atIndex:1];
                    [enc setBuffer:buf_wi8 offset:0 atIndex:2];
                    [enc setBuffer:buf_ws128 offset:0 atIndex:3];
                    [enc setBytes:&gp length:sizeof(gp) atIndex:4];
                    [enc dispatchThreadgroups:grid_unpack(N, K) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc setComputePipelineState:pso_dev_b128];
                    [enc setBuffer:buf_xq offset:0 atIndex:0];
                    [enc setBuffer:buf_xs128 offset:0 atIndex:1];
                    [enc setBuffer:buf_wi8 offset:0 atIndex:2];
                    [enc setBuffer:buf_ws128 offset:0 atIndex:3];
                    [enc setBuffer:buf_y offset:0 atIndex:4];
                    [enc setBytes:&gp length:sizeof(gp) atIndex:5];
                    [enc dispatchThreadgroups:grid_64x128(M, N) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc endEncoding];
                });

                double ms_b256 = bench_gpu_median_ms(queue, 5, 15, [&](id<MTLCommandBuffer> cb) {
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:pso_q256];
                    [enc setBuffer:buf_x offset:0 atIndex:0];
                    [enc setBuffer:buf_xq offset:0 atIndex:1];
                    [enc setBuffer:buf_xs256 offset:0 atIndex:2];
                    [enc setBytes:&gp length:sizeof(gp) atIndex:3];
                    [enc dispatchThreadgroups:grid_q256(M, K) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc setComputePipelineState:pso_unp_b256];
                    [enc setBuffer:buf_w offset:0 atIndex:0];
                    [enc setBuffer:buf_wsc offset:0 atIndex:1];
                    [enc setBuffer:buf_wi8 offset:0 atIndex:2];
                    [enc setBuffer:buf_ws256 offset:0 atIndex:3];
                    [enc setBytes:&gp length:sizeof(gp) atIndex:4];
                    [enc dispatchThreadgroups:grid_unpack(N, K) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc setComputePipelineState:pso_dev_b256];
                    [enc setBuffer:buf_xq offset:0 atIndex:0];
                    [enc setBuffer:buf_xs256 offset:0 atIndex:1];
                    [enc setBuffer:buf_wi8 offset:0 atIndex:2];
                    [enc setBuffer:buf_ws256 offset:0 atIndex:3];
                    [enc setBuffer:buf_y offset:0 atIndex:4];
                    [enc setBytes:&gp length:sizeof(gp) atIndex:5];
                    [enc dispatchThreadgroups:grid_64x128(M, N) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc endEncoding];
                });

                double t_fp4f = ops / (ms_fp4f * 1e9);
                double t_fp42 = ops / (ms_fp42 * 1e9);
                double t_f32  = ops / (ms_f32  * 1e9);
                double t_128  = ops / (ms_b128 * 1e9);
                double t_256  = ops / (ms_b256 * 1e9);

                printf("%-11s %4d | %5.3fms %6.1f | %5.3fms %6.1f | %5.3fms %6.1f | %5.3fms %6.1f (%4.2fx) | %5.3fms %6.1f (%4.2fx)\n",
                       shp.name, M,
                       ms_fp4f, t_fp4f,
                       ms_fp42, t_fp42,
                       ms_f32,  t_f32,
                       ms_b128, t_128, t_128 / t_fp42,
                       ms_b256, t_256, t_256 / t_fp42);
            }
            double ms_unp_i8 = bench_gpu_median_ms(queue, 5, 15, [&](id<MTLCommandBuffer> cb) {
                GemmParams gp_u{256, N, K};
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:pso_unp_b256];
                [enc setBuffer:buf_w offset:0 atIndex:0];
                [enc setBuffer:buf_wsc offset:0 atIndex:1];
                [enc setBuffer:buf_wi8 offset:0 atIndex:2];
                [enc setBuffer:buf_ws256 offset:0 atIndex:3];
                [enc setBytes:&gp_u length:sizeof(gp_u) atIndex:4];
                [enc dispatchThreadgroups:grid_unpack(N, K) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc endEncoding];
            });
            printf("  (Standalone SWAR MXFP4->int8 unpack for %s [%d x %d]: %.3f ms, scratch=%.1f MB)\n",
                   shp.name, N, K, ms_unp_i8, double(size_t(N) * K) / (1024.0 * 1024.0));
        }
        printf("=============================================================================================================================\n");
    }
    return 0;
}
