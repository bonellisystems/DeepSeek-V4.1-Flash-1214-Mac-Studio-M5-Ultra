# Metal X-Ray Dispatch Profile (Zero-Xcode)

- **Target Chip**: Apple M5 (10-core GPU, 16 GB) (`APPLE10`, 10 cores, Dynamic Caching (96 KiB unified pool/core))
- **Metal Device**: `Apple M5 Ultra`
- **Total GPU Time**: `11697.292 ms` across `225,344` dispatches (`71,944` timed / `101,200` total CBs; `29,256` skipped invalid timestamps)
- **Attribution Mode**: `exact_per_op` (per-op=`True`, exact CB ratio=`1.8%`)
- **Command**: `~/tools/mlx-serve/zig-out/bin/mlx-serve --serve --host 127.0.0.1 --port 8089 --model ~/models/hyperion--DeepSeek-V4.1-Flash-1214-lossless --no-vision --no-pld --max-concurrent 64 --no-warmup-eager`

## Top Kernels (showing 30 of 372)

| # | Kernel | GPU (ms) | Share | Calls | Avg (us) | Avg TGs | Sample Grid | Sample TG | Static TG SRAM | Max Thr/TG |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | `gg1_copyuint32uint32` | 1040.877 | 8.9% | 47,404 | 22.0 | 1442.0 | 1440x1x1 | 1024x1x1 | 0 B | 1024 |
| 2 | `mxfp8_qmm_t_nax_bfloat16_t_gs_32_b_8_hgs_0_alN_…` | 865.786 | 7.4% | 483 | 1792.5 | 9513.6 | 28x20x1 | 128x1x1 | 18,432 B (19% of 96 KiB dyn pool/TG) | 1024 |
| 3 | `custom_kernel_dsv41_moe_act_t7665e76bea9bbc94_2…` | 715.440 | 6.1% | 100 | 7154.4 | 32252.4 | 11511x1x1 | 256x1x1 | 0 B | 1024 |
| 4 | `gg2_copyuint32uint32` | 690.551 | 5.9% | 86 | 8029.7 | 527240.9 | 46080x12x1 | 32x32x1 | 0 B | 1024 |
| 5 | `mxfp4_gather_qmv_bfloat16_t_gs_32_b_4_hgs_0` | 681.432 | 5.8% | 2,000 | 340.7 | 44160.0 | 1x640x42 | 32x2x1 | 0 B | 1024 |
| 6 | `custom_kernel_dsv41_attn_flash_trim_ta8dc93fca5…` | 605.001 | 5.2% | 1,381 | 438.1 | 255.8 | 1x1x1 | 32x1x16 | 19,456 B (20% of 96 KiB dyn pool/TG) | 1024 |
| 7 | `custom_kernel_dsv41_route_t4bfbfac09bfd6bbe_6_t…` | 565.704 | 4.8% | 2,000 | 282.9 | 11.5 | 1x7x1 | 384x1x1 | 4,384 B (4% of 96 KiB dyn pool/TG) | 1024 |
| 8 | `mxfp4_gather_qmv_fast_bfloat16_t_gs_32_b_4_hgs_0` | 565.704 | 4.8% | 2,000 | 282.9 | 39744.0 | 1x576x42 | 32x2x1 | 0 B | 1024 |
| 9 | `custom_kernel_msv_gqmm_staged_scat_t02881d11abf…` | 494.603 | 4.2% | 40 | 12365.1 | 93440.0 | 32x2880x1 | 32x1x4 | 10,240 B (10% of 96 KiB dyn pool/TG) | 1024 |
| 10 | `custom_kernel_msv_gqmm_tile_scan_t41d607829b52f…` | 474.041 | 4.1% | 160 | 2962.8 | 1.0 | 1x1x1 | 1024x1x1 | 16,512 B (17% of 96 KiB dyn pool/TG) | 1024 |
| 11 | `custom_kernel_msv_gqmm_affine_pair_t91afb8c4060…` | 461.162 | 3.9% | 40 | 11529.0 | 56448.0 | 32x1728x1 | 32x2x4 | 25,600 B (26% of 96 KiB dyn pool/TG) | 1024 |
| 12 | `mxfp8_qmm_t_nax_bfloat16_t_gs_32_b_8_hgs_0_alN_…` | 399.788 | 3.4% | 1,420 | 281.5 | 504.8 | 16x4x8 | 128x1x1 | 18,432 B (19% of 96 KiB dyn pool/TG) | 1024 |
| 13 | `mxfp8_qmv_nax_bfloat16_t_gs_32_b_8_wk_8_bn_32` | 295.244 | 2.5% | 10,510 | 28.1 | 307.1 | 800x1x1 | 32x8x1 | 14,336 B (15% of 96 KiB dyn pool/TG) | 1024 |
| 14 | `custom_kernel_msv_gqmm_staged_t969dc3deacffdc47…` | 208.677 | 1.8% | 60 | 3478.0 | 32256.0 | 32x1152x1 | 32x1x4 | 18,432 B (19% of 96 KiB dyn pool/TG) | 1024 |
| 15 | `g3_copybfloat16bfloat16` | 146.270 | 1.2% | 4,587 | 31.9 | 278.6 | 64x1x16 | 16x8x8 | 0 B | 1024 |
| 16 | `custom_kernel_dsv41_dec_moe_fp4_down_order_t970…` | 138.352 | 1.2% | 1,080 | 128.1 | 5404.4 | 3840x1x1 | 224x1x1 | 112 B (0% of 96 KiB dyn pool/TG) | 1024 |
| 17 | `gg1_copybfloat16bfloat16` | 121.190 | 1.0% | 9,341 | 13.0 | 148.1 | 2560x1x1 | 1024x1x1 | 0 B | 1024 |
| 18 | `s_copyfloat32float32` | 112.478 | 1.0% | 118 | 953.2 | 4.2 | 1x1x1 | 24x1x1 | 0 B | 1024 |
| 19 | `custom_kernel_dsv41_attn_split_t38a87e3f3c65695…` | 103.421 | 0.9% | 1,900 | 54.4 | 2944.0 | 64x7x4 | 256x1x1 | 16,448 B (17% of 96 KiB dyn pool/TG) | 1024 |
| 20 | `custom_kernel_dsv41_attn_merge_ta5f58dfcde5992e…` | 100.638 | 0.9% | 1,900 | 53.0 | 736.0 | 1x64x7 | 512x1x1 | 0 B | 1024 |
| 21 | `custom_kernel_dsv41_hc_stage_x_tcc031918c637b63…` | 100.108 | 0.9% | 2,000 | 50.1 | 287.5 | 25x7x1 | 1024x1x1 | 256 B (0% of 96 KiB dyn pool/TG) | 1024 |
| 22 | `custom_kernel_dsv41_dec_moe_fp4_up_t3d2f6bf9076…` | 86.609 | 0.7% | 1,080 | 80.2 | 9216.0 | 9216x1x1 | 64x1x1 | 16 B (0% of 96 KiB dyn pool/TG) | 1024 |
| 23 | `custom_kernel_dsv41_dec_moe_fp4_down_t5b8ced443…` | 85.393 | 0.7% | 1,080 | 79.1 | 1280.0 | 1280x1x1 | 224x1x1 | 112 B (0% of 96 KiB dyn pool/TG) | 1024 |
| 24 | `gg1_copyuint8uint8` | 79.013 | 0.7% | 47,404 | 1.7 | 359.6 | 360x1x1 | 1024x1x1 | 0 B | 1024 |
| 25 | `custom_kernel_dsv41_rms_rows_taeb2ea182f48a999_…` | 70.928 | 0.6% | 100 | 709.3 | 3583.6 | 1279x1x1 | 320x1x1 | 144 B (0% of 96 KiB dyn pool/TG) | 1024 |
| 26 | `mxfp8_qmv_wide_bfloat16_t_gs_32_b_8_nv_5_kl_16_…` | 68.162 | 0.6% | 1,066 | 63.9 | 5121.9 | 2x256x8 | 32x2x1 | 0 B | 1024 |
| 27 | `custom_kernel_dsv41_hc_v2_tail_c_tok_t7306bbeae…` | 65.172 | 0.6% | 34 | 1916.8 | 1280.0 | 124x10x1 | 256x1x1 | 12,288 B (12% of 96 KiB dyn pool/TG) | 1024 |
| 28 | `custom_kernel_dsv41_dec_moe_fp4_up_t3d2f6bf9076…` | 61.798 | 0.5% | 560 | 110.4 | 16128.0 | 16128x1x1 | 64x1x1 | 16 B (0% of 96 KiB dyn pool/TG) | 1024 |
| 29 | `custom_kernel_dsv41_dec_moe_fp4_down_t5b8ced443…` | 61.370 | 0.5% | 560 | 109.6 | 2560.0 | 1280x2x1 | 224x1x1 | 112 B (0% of 96 KiB dyn pool/TG) | 1024 |
| 30 | `custom_kernel_dsv41_kv_row_tc656c455bb7bd732_64…` | 59.346 | 0.5% | 2,351 | 25.2 | 9.9 | 1x1x1 | 512x1x1 | 4,224 B (4% of 96 KiB dyn pool/TG) | 1024 |

## Chip-Aware SRAM & Occupancy Notes

- Apple M5 (10-core GPU, 16 GB) (APPLE10) uses Dynamic Caching (96 KiB unified SRAM pool/core shared across registers, L1 cache, and threadgroup memory).
- `mxfp8_qmm_t_nax_bfloat16_t_gs_32_b_8_hgs_0_alN_…` (7.4% GPU): 18,432 B (19% of 96 KiB Dynamic Caching pool/TG): heavy SRAM pressure; shrinks shared register/L1 residency
- `custom_kernel_dsv41_attn_flash_trim_ta8dc93fca5…` (5.2% GPU): 19,456 B (20% of 96 KiB Dynamic Caching pool/TG): heavy SRAM pressure; shrinks shared register/L1 residency
- `custom_kernel_msv_gqmm_staged_scat_t02881d11abf…` (4.2% GPU): 10,240 B (10% of 96 KiB Dynamic Caching pool/TG): shares SRAM with registers & L1; consider simd_shuffle/register tiling if L1-bound
- `custom_kernel_msv_gqmm_tile_scan_t41d607829b52f…` (4.1% GPU): 16,512 B (17% of 96 KiB Dynamic Caching pool/TG): heavy SRAM pressure; shrinks shared register/L1 residency
- `custom_kernel_msv_gqmm_tile_scan_t41d607829b52f…` (4.1% GPU): avg 1.0 TGs/dispatch < 10 GPU cores (under-fills GPU cores)
