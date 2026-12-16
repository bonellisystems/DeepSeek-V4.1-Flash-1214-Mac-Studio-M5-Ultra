# Metal X-Ray Dispatch Profile (Zero-Xcode)

- **Target Chip**: Apple M5 (10-core GPU, 16 GB) (`APPLE10`, 10 cores, Dynamic Caching (96 KiB unified pool/core))
- **Metal Device**: `Apple M5 Ultra`
- **Total GPU Time**: `8966.489 ms` across `246,670` dispatches (`85,709` timed / `121,495` total CBs; `35,786` skipped invalid timestamps)
- **Attribution Mode**: `exact_per_op` (per-op=`True`, exact CB ratio=`2.3%`)
- **Command**: `~/tools/mlx-serve/zig-out/bin/mlx-serve --serve --host 127.0.0.1 --port 8089 --model ~/models/hyperion--DeepSeek-V4.1-Flash-1214-lossless --no-vision --no-pld --max-concurrent 64 --no-warmup-eager`

## Top Kernels (showing 30 of 350)

| # | Kernel | GPU (ms) | Share | Calls | Avg (us) | Avg TGs | Sample Grid | Sample TG | Static TG SRAM | Max Thr/TG |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | `gg1_copyuint32uint32` | 969.005 | 10.8% | 47,404 | 20.4 | 1442.0 | 1440x1x1 | 1024x1x1 | 0 B | 1024 |
| 2 | `gg2_copyuint32uint32` | 703.140 | 7.8% | 86 | 8176.0 | 527240.9 | 46080x12x1 | 32x32x1 | 0 B | 1024 |
| 3 | `mxfp4_gather_qmv_bfloat16_t_gs_32_b_4_hgs_0` | 680.221 | 7.6% | 2,000 | 340.1 | 44160.0 | 1x640x42 | 32x2x1 | 0 B | 1024 |
| 4 | `custom_kernel_dsv41_route_t4bfbfac09bfd6bbe_6_t…` | 566.425 | 6.3% | 2,040 | 277.7 | 11.7 | 1x7x1 | 384x1x1 | 4,384 B (4% of 96 KiB dyn pool/TG) | 1024 |
| 5 | `mxfp4_gather_qmv_fast_bfloat16_t_gs_32_b_4_hgs_0` | 566.019 | 6.3% | 2,000 | 283.0 | 39744.0 | 1x576x42 | 32x2x1 | 0 B | 1024 |
| 6 | `custom_kernel_dsv41_dec_moe_fp4_down_order_t970…` | 469.160 | 5.2% | 3,160 | 148.5 | 5800.5 | 3840x1x1 | 224x1x1 | 112 B (0% of 96 KiB dyn pool/TG) | 1024 |
| 7 | `mxfp8_qmv_nax_bfloat16_t_gs_32_b_8_wk_8_bn_32` | 298.869 | 3.3% | 10,561 | 28.3 | 308.6 | 800x1x1 | 32x8x1 | 14,336 B (15% of 96 KiB dyn pool/TG) | 1024 |
| 8 | `custom_kernel_msv_gqmm_staged_t969dc3deacffdc47…` | 189.946 | 2.1% | 80 | 2374.3 | 22464.0 | 32x1152x1 | 32x1x4 | 18,432 B (19% of 96 KiB dyn pool/TG) | 1024 |
| 9 | `custom_kernel_dsv41_dec_moe_fp4_up_t3d2f6bf9076…` | 164.364 | 1.8% | 960 | 171.2 | 43776.0 | 43776x1x1 | 64x1x1 | 32 B (0% of 96 KiB dyn pool/TG) | 1024 |
| 10 | `g3_copybfloat16bfloat16` | 161.753 | 1.8% | 5,469 | 29.6 | 254.8 | 64x1x16 | 16x8x8 | 0 B | 1024 |
| 11 | `custom_kernel_dsv41_dec_moe_fp4_up_t3d2f6bf9076…` | 138.059 | 1.5% | 1,080 | 127.8 | 29952.0 | 29952x1x1 | 64x1x1 | 16 B (0% of 96 KiB dyn pool/TG) | 1024 |
| 12 | `custom_kernel_dsv41_dec_attn_tile_tc20bedf64fc1…` | 127.368 | 1.4% | 4,674 | 27.2 | 108.5 | 4x1x8 | 256x1x1 | 22,976 B (23% of 96 KiB dyn pool/TG) | 1024 |
| 13 | `custom_kernel_dsv41_dec_ffn_in_sink_t9fc4b5bf33…` | 123.790 | 1.4% | 960 | 128.9 | 1.0 | 1x1x1 | 256x1x1 | 24,608 B (25% of 96 KiB dyn pool/TG) | 1024 |
| 14 | `custom_kernel_dsv41_dec_ffn_in_sink_t9fc4b5bf33…` | 108.993 | 1.2% | 1,080 | 100.9 | 1.0 | 1x1x1 | 256x1x1 | 16,400 B (17% of 96 KiB dyn pool/TG) | 1024 |
| 15 | `custom_kernel_dsv41_attn_split_t38a87e3f3c65695…` | 103.674 | 1.2% | 1,900 | 54.6 | 2944.0 | 64x7x4 | 256x1x1 | 16,448 B (17% of 96 KiB dyn pool/TG) | 1024 |
| 16 | `custom_kernel_dsv41_attn_merge_ta5f58dfcde5992e…` | 100.855 | 1.1% | 1,900 | 53.1 | 736.0 | 1x64x7 | 512x1x1 | 0 B | 1024 |
| 17 | `custom_kernel_dsv41_hc_stage_x_tcc031918c637b63…` | 99.368 | 1.1% | 2,000 | 49.7 | 287.5 | 25x7x1 | 1024x1x1 | 256 B (0% of 96 KiB dyn pool/TG) | 1024 |
| 18 | `custom_kernel_dsv41_dec_moe_fp4_up_t3d2f6bf9076…` | 91.375 | 1.0% | 1,160 | 78.8 | 9216.0 | 9216x1x1 | 64x1x1 | 16 B (0% of 96 KiB dyn pool/TG) | 1024 |
| 19 | `custom_kernel_dsv41_dec_moe_fp4_down_t5b8ced443…` | 89.970 | 1.0% | 1,160 | 77.6 | 1280.0 | 1280x1x1 | 224x1x1 | 112 B (0% of 96 KiB dyn pool/TG) | 1024 |
| 20 | `custom_kernel_dsv41_attn_merge_ta5f58dfcde5992e…` | 85.710 | 1.0% | 4,674 | 18.3 | 217.0 | 1x64x1 | 512x1x1 | 0 B | 1024 |
| 21 | `gg1_copyuint8uint8` | 79.368 | 0.9% | 47,404 | 1.7 | 359.6 | 360x1x1 | 1024x1x1 | 0 B | 1024 |
| 22 | `gemv_wide_bfloat16_nv5_kl32_nc0_axpby0` | 75.307 | 0.8% | 337 | 223.5 | 5774.2 | 1x32320x1 | 32x4x1 | 0 B | 1024 |
| 23 | `mxfp8_qmv_wide_bfloat16_t_gs_32_b_8_nv_5_kl_16_…` | 74.007 | 0.8% | 1,228 | 60.3 | 4716.4 | 2x256x8 | 32x2x1 | 0 B | 1024 |
| 24 | `custom_kernel_dsv41_dec_moe_fp4_up_t3d2f6bf9076…` | 68.170 | 0.8% | 680 | 100.2 | 23040.0 | 23040x1x1 | 64x1x1 | 16 B (0% of 96 KiB dyn pool/TG) | 1024 |
| 25 | `mxfp8_qmm_t_nax_bfloat16_t_gs_32_b_8_hgs_0_alN_…` | 67.873 | 0.8% | 228 | 297.7 | 1666.0 | 28x20x1 | 128x1x1 | 18,432 B (19% of 96 KiB dyn pool/TG) | 1024 |
| 26 | `custom_kernel_dsv41_dec_moe_fp4_up_t3d2f6bf9076…` | 66.411 | 0.7% | 600 | 110.7 | 16128.0 | 16128x1x1 | 64x1x1 | 16 B (0% of 96 KiB dyn pool/TG) | 1024 |
| 27 | `custom_kernel_dsv41_kv_row_tc656c455bb7bd732_64…` | 66.255 | 0.7% | 2,513 | 26.4 | 9.6 | 1x1x1 | 512x1x1 | 4,224 B (4% of 96 KiB dyn pool/TG) | 1024 |
| 28 | `custom_kernel_dsv41_dec_moe_fp4_down_t5b8ced443…` | 65.973 | 0.7% | 600 | 110.0 | 2560.0 | 1280x2x1 | 224x1x1 | 112 B (0% of 96 KiB dyn pool/TG) | 1024 |
| 29 | `vn_copybfloat16float32` | 64.972 | 0.7% | 3,371 | 19.3 | 192.4 | 960x1x1 | 1024x1x1 | 0 B | 1024 |
| 30 | `custom_kernel_dsv41_dec_moe_fp4_up_t3d2f6bf9076…` | 61.934 | 0.7% | 440 | 140.8 | 36864.0 | 36864x1x1 | 64x1x1 | 32 B (0% of 96 KiB dyn pool/TG) | 1024 |

## Chip-Aware SRAM & Occupancy Notes

- Apple M5 (10-core GPU, 16 GB) (APPLE10) uses Dynamic Caching (96 KiB unified SRAM pool/core shared across registers, L1 cache, and threadgroup memory).
- `mxfp8_qmv_nax_bfloat16_t_gs_32_b_8_wk_8_bn_32` (3.3% GPU): 14,336 B (15% of 96 KiB Dynamic Caching pool/TG): shares SRAM with registers & L1; consider simd_shuffle/register tiling if L1-bound
- `custom_kernel_msv_gqmm_staged_t969dc3deacffdc47…` (2.1% GPU): 18,432 B (19% of 96 KiB Dynamic Caching pool/TG): heavy SRAM pressure; shrinks shared register/L1 residency
