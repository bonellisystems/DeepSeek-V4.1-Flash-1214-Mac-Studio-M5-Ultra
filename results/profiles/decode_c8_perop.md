# Metal X-Ray Dispatch Profile (Zero-Xcode)

- **Target Chip**: Apple M5 (10-core GPU, 16 GB) (`APPLE10`, 10 cores, Dynamic Caching (96 KiB unified pool/core))
- **Metal Device**: `Apple M5 Ultra`
- **Total GPU Time**: `17194.611 ms` across `364,374` dispatches (`145,564` timed / `190,983` total CBs; `45,419` skipped invalid timestamps)
- **Attribution Mode**: `exact_per_op` (per-op=`True`, exact CB ratio=`1.2%`)
- **Command**: `~/tools/mlx-serve/zig-out/bin/mlx-serve --serve --host 127.0.0.1 --port 8089 --model ~/models/hyperion--DeepSeek-V4.1-Flash-1214-lossless --no-vision --no-pld --max-concurrent 64 --no-warmup-eager`

## Top Kernels (showing 30 of 368)

| # | Kernel | GPU (ms) | Share | Calls | Avg (us) | Avg TGs | Sample Grid | Sample TG | Static TG SRAM | Max Thr/TG |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | `custom_kernel_dsv41_dec_moe_fp4_down_order_t970…` | 1529.330 | 8.9% | 7,800 | 196.1 | 6098.1 | 3840x1x1 | 224x1x1 | 112 B (0% of 96 KiB dyn pool/TG) | 1024 |
| 2 | `custom_kernel_dsv41_dec_moe_fp4_up_t3d2f6bf9076…` | 1217.753 | 7.1% | 3,240 | 375.9 | 43776.0 | 43776x1x1 | 64x1x1 | 32 B (0% of 96 KiB dyn pool/TG) | 1024 |
| 3 | `custom_kernel_dsv41_dec_ffn_in_sink_t9fc4b5bf33…` | 1091.140 | 6.3% | 3,240 | 336.8 | 1.0 | 1x1x1 | 256x1x1 | 24,608 B (25% of 96 KiB dyn pool/TG) | 1024 |
| 4 | `gg1_copyuint32uint32` | 1043.733 | 6.1% | 47,404 | 22.0 | 1442.0 | 1440x1x1 | 1024x1x1 | 0 B | 1024 |
| 5 | `mxfp4_gather_qmv_bfloat16_t_gs_32_b_4_hgs_0` | 791.023 | 4.6% | 2,292 | 345.1 | 44368.6 | 1x640x42 | 32x2x1 | 0 B | 1024 |
| 6 | `gg2_copyuint32uint32` | 689.209 | 4.0% | 86 | 8014.1 | 527240.9 | 46080x12x1 | 32x32x1 | 0 B | 1024 |
| 7 | `custom_kernel_dsv41_route_t4bfbfac09bfd6bbe_6_t…` | 680.167 | 4.0% | 2,600 | 261.6 | 12.5 | 1x7x1 | 384x1x1 | 4,384 B (4% of 96 KiB dyn pool/TG) | 1024 |
| 8 | `mxfp4_gather_qmv_fast_bfloat16_t_gs_32_b_4_hgs_0` | 679.200 | 4.0% | 2,292 | 296.3 | 39931.7 | 1x576x42 | 32x2x1 | 0 B | 1024 |
| 9 | `custom_kernel_dsv41_dec_moe_fp4_up_t3d2f6bf9076…` | 405.394 | 2.4% | 1,360 | 298.1 | 36864.0 | 36864x1x1 | 64x1x1 | 32 B (0% of 96 KiB dyn pool/TG) | 1024 |
| 10 | `mxfp8_qmv_nax_bfloat16_t_gs_32_b_8_wk_8_bn_32` | 398.631 | 2.3% | 12,203 | 32.7 | 312.7 | 800x1x1 | 32x8x1 | 14,336 B (15% of 96 KiB dyn pool/TG) | 1024 |
| 11 | `custom_kernel_dsv41_dec_ffn_in_sink_t9fc4b5bf33…` | 397.615 | 2.3% | 1,435 | 277.1 | 1.0 | 1x1x1 | 256x1x1 | 20,512 B (21% of 96 KiB dyn pool/TG) | 1024 |
| 12 | `custom_kernel_dsv41_dec_moe_fp4_up_t3d2f6bf9076…` | 344.323 | 2.0% | 1,880 | 183.2 | 23040.0 | 23040x1x1 | 64x1x1 | 16 B (0% of 96 KiB dyn pool/TG) | 1024 |
| 13 | `custom_kernel_msv_gqmm_staged_t969dc3deacffdc47…` | 337.348 | 2.0% | 444 | 759.8 | 11177.5 | 32x1152x1 | 32x1x4 | 18,432 B (19% of 96 KiB dyn pool/TG) | 1024 |
| 14 | `custom_kernel_dsv41_dec_ffn_in_sink_t9fc4b5bf33…` | 300.002 | 1.7% | 1,880 | 159.6 | 1.0 | 1x1x1 | 256x1x1 | 12,304 B (13% of 96 KiB dyn pool/TG) | 1024 |
| 15 | `custom_kernel_dsv41_dec_moe_fp4_up_t3d2f6bf9076…` | 281.661 | 1.6% | 1,320 | 213.4 | 29952.0 | 29952x1x1 | 64x1x1 | 16 B (0% of 96 KiB dyn pool/TG) | 1024 |
| 16 | `custom_kernel_dsv41_dec_ffn_in_sink_t9fc4b5bf33…` | 263.203 | 1.5% | 1,320 | 199.4 | 1.0 | 1x1x1 | 256x1x1 | 16,400 B (17% of 96 KiB dyn pool/TG) | 1024 |
| 17 | `custom_kernel_dsv41_dec_ffn_in_tc36bd3f871402a0…` | 220.460 | 1.3% | 3,240 | 68.0 | 320.0 | 320x1x1 | 256x1x1 | 384 B (0% of 96 KiB dyn pool/TG) | 1024 |
| 18 | `custom_kernel_dsv41_dec_attn_tile_tc20bedf64fc1…` | 201.483 | 1.2% | 9,994 | 20.2 | 124.7 | 4x1x8 | 256x1x1 | 22,976 B (23% of 96 KiB dyn pool/TG) | 1024 |
| 19 | `g3_copybfloat16bfloat16` | 198.757 | 1.2% | 6,698 | 29.7 | 269.9 | 64x1x16 | 16x8x8 | 0 B | 1024 |
| 20 | `custom_kernel_dsv41_dec_wq_b_ring_t3c52d2196f6c…` | 194.137 | 1.1% | 2,592 | 74.9 | 160.0 | 160x1x1 | 256x1x1 | 15,616 B (16% of 96 KiB dyn pool/TG) | 1024 |
| 21 | `custom_kernel_dsv41_dec_wo_a_plain_ta304c641094…` | 193.918 | 1.1% | 3,240 | 59.9 | 128.0 | 16x8x1 | 256x1x1 | 12,288 B (12% of 96 KiB dyn pool/TG) | 1024 |
| 22 | `custom_kernel_msv_gqmm_tile_scan_t41d607829b52f…` | 173.177 | 1.0% | 888 | 195.0 | 1.0 | 1x1x1 | 1024x1x1 | 16,512 B (17% of 96 KiB dyn pool/TG) | 1024 |
| 23 | `custom_kernel_dsv41_dec_moe_fp4_down_t5b8ced443…` | 153.430 | 0.9% | 1,120 | 137.0 | 2560.0 | 1280x2x1 | 224x1x1 | 112 B (0% of 96 KiB dyn pool/TG) | 1024 |
| 24 | `custom_kernel_dsv41_dec_moe_fp4_up_t3d2f6bf9076…` | 147.882 | 0.9% | 1,120 | 132.0 | 16128.0 | 16128x1x1 | 64x1x1 | 16 B (0% of 96 KiB dyn pool/TG) | 1024 |
| 25 | `custom_kernel_dsv41_attn_merge_ta5f58dfcde5992e…` | 144.074 | 0.8% | 9,994 | 14.4 | 249.4 | 1x64x1 | 512x1x1 | 0 B | 1024 |
| 26 | `custom_kernel_dsv41_dec_moe_fp4_down_t5b8ced443…` | 135.537 | 0.8% | 1,600 | 84.7 | 1280.0 | 1280x1x1 | 224x1x1 | 112 B (0% of 96 KiB dyn pool/TG) | 1024 |
| 27 | `custom_kernel_dsv41_dec_moe_fp4_up_t3d2f6bf9076…` | 134.153 | 0.8% | 1,600 | 83.8 | 9216.0 | 9216x1x1 | 64x1x1 | 16 B (0% of 96 KiB dyn pool/TG) | 1024 |
| 28 | `custom_kernel_dsv41_moe_act_t7665e76bea9bbc94_2…` | 121.103 | 0.7% | 444 | 272.8 | 751.7 | 11511x1x1 | 256x1x1 | 0 B | 1024 |
| 29 | `custom_kernel_dsv41_dec_ffn_in_post_apart_tcd93…` | 117.549 | 0.7% | 3,240 | 36.3 | 232.0 | 232x1x1 | 256x1x1 | 30,928 B (31% of 96 KiB dyn pool/TG) | 1024 |
| 30 | `custom_kernel_dsv41_dec_ffn_in_sink_t9fc4b5bf33…` | 116.611 | 0.7% | 1,120 | 104.1 | 1.0 | 1x1x1 | 256x1x1 | 8,208 B (8% of 96 KiB dyn pool/TG) | 1024 |

## Chip-Aware SRAM & Occupancy Notes

- Apple M5 (10-core GPU, 16 GB) (APPLE10) uses Dynamic Caching (96 KiB unified SRAM pool/core shared across registers, L1 cache, and threadgroup memory).
- `custom_kernel_dsv41_dec_ffn_in_sink_t9fc4b5bf33…` (6.3% GPU): 24,608 B (25% of 96 KiB Dynamic Caching pool/TG): heavy SRAM pressure; shrinks shared register/L1 residency
- `custom_kernel_dsv41_dec_ffn_in_sink_t9fc4b5bf33…` (6.3% GPU): avg 1.0 TGs/dispatch < 10 GPU cores (under-fills GPU cores)
- `mxfp8_qmv_nax_bfloat16_t_gs_32_b_8_wk_8_bn_32` (2.3% GPU): 14,336 B (15% of 96 KiB Dynamic Caching pool/TG): shares SRAM with registers & L1; consider simd_shuffle/register tiling if L1-bound
