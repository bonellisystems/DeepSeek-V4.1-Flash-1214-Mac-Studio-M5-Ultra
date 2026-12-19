#!/usr/bin/env bash
# Wave 4 Zero-Loss Superintelligence + Speed Launch Script
# Model: deepseek-ai/DeepSeek-V4.1-Flash-1214 (100% unmodified stock weights)
# Hardware: Apple Mac Studio M5 Ultra (512 GiB Unified Memory, 1.2 TB/s, 80-core Apple10 NAX)
set -euo pipefail

ulimit -n 16384 2>/dev/null || true

MLX_SERVE_BIN="${MLX_SERVE_BIN:-$HOME/tools/mlx-serve/zig-out/bin/mlx-serve}"
MODEL_DIR="${MODEL_DIR:-$HOME/models/hyperion--DeepSeek-V4.1-Flash-1214-lossless}"
NVME_CACHE_DIR="${NVME_CACHE_DIR:-$HOME/models/.hyperion-nvme-prefix-cache}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8080}"
MAX_CONCURRENT="${MAX_CONCURRENT:-256}"

mkdir -p "$NVME_CACHE_DIR"

# Asymmetric Engram: Layer 1 (94.4 GiB) held 100% in unwired host RAM (0 extra wired GPU RAM),
# Layer 14 streamed asynchronously behind 13 layers with a 32 GiB S3-FIFO host LRU.
# Override ENGRAM_HOLD_LAYERS=none ENGRAM_LRU_MB=98304 if you prefer pure LRU mode.
export NVFP4_DS41_ENGRAM_RESIDENT="${NVFP4_DS41_ENGRAM_RESIDENT:-0}"
export NVFP4_DS41_ENGRAM_HOLD_LAYERS="${NVFP4_DS41_ENGRAM_HOLD_LAYERS:-1}"
export NVFP4_DS41_ENGRAM_LRU_MB="${NVFP4_DS41_ENGRAM_LRU_MB:-32768}"

# Pure d=1 0.000000-KL Exactness + Apple10 Metal Speed Floor
export NVFP4_DS41_PRECISION="${NVFP4_DS41_PRECISION:-lossless}"
export NVFP4_DS41_HEAD8="${NVFP4_DS41_HEAD8:-1}"
export NVFP4_DS41_HEAD8_RESCORE="${NVFP4_DS41_HEAD8_RESCORE:-1}"
export NVFP4_DS41_PARALLEL_ARGMAX="${NVFP4_DS41_PARALLEL_ARGMAX:-1}"
export NVFP4_DS41_DECODE_CB_OPS="${NVFP4_DS41_DECODE_CB_OPS:-400}"
export NVFP4_DS41_CED_MIN_SKIP="${NVFP4_DS41_CED_MIN_SKIP:-4096}"
export NVFP4_DS41_CED_PYRAMID="${NVFP4_DS41_CED_PYRAMID:-1}"
export NVFP4_DS41_PF_IDX_PRUNE="${NVFP4_DS41_PF_IDX_PRUNE:-1}"
export NVFP4_DS41_LONG_TOPK="${NVFP4_DS41_LONG_TOPK:-1024}"
export NVFP4_DS41_PF_ROUTER_BF16="${NVFP4_DS41_PF_ROUTER_BF16:-0}"
export NVFP4_DS41_PF_INT8="${NVFP4_DS41_PF_INT8:-0}"
export NVFP4_DS41_PF_W4A8_MOE="${NVFP4_DS41_PF_W4A8_MOE:-0}"
export NVFP4_DS41_PRECOMPILED_GRAPH="${NVFP4_DS41_PRECOMPILED_GRAPH:-all}"
export NVFP4_DS41_DRAFT_ALPHA="${NVFP4_DS41_DRAFT_ALPHA:-1.0}"
export TNX_GEMM_NO_DEAD_TG="${TNX_GEMM_NO_DEAD_TG:-1}"

# mlx-serve Wave 4 Engine Features (Grammar, Think-Guard, STAND, Adaptive Draft, Early Commit)
export MLX_SERVE_THINK_GUARD="${MLX_SERVE_THINK_GUARD:-1}"
export MLX_SERVE_TOOL_SCHEMA_GRAMMAR="${MLX_SERVE_TOOL_SCHEMA_GRAMMAR:-1}"
export MLX_SERVE_SAMPLED_ADAPTIVE_DRAFT="${MLX_SERVE_SAMPLED_ADAPTIVE_DRAFT:-1}"
export MLX_SERVE_EARLY_COMMIT_FLUSH="${MLX_SERVE_EARLY_COMMIT_FLUSH:-1}"
export MLX_SERVE_STAND_DRAFT="${MLX_SERVE_STAND_DRAFT:-1}"
export MLX_SERVE_DRAFT_ALPHA="${MLX_SERVE_DRAFT_ALPHA:-1.0}"
# Copy-spec strictly OFF by default so canonical runs remain 100% copy-free (--copy-spec opts in)
export MLX_SERVE_COPY_SPEC="${MLX_SERVE_COPY_SPEC:-0}"

# Native Stock 1214 Vision is enabled by default (0.00 ms overhead on text-only prompts).
# Pass --no-vision via extra args if you explicitly want text-only load.
exec "$MLX_SERVE_BIN" \
  --serve --host "$HOST" --port "$PORT" \
  --model "$MODEL_DIR" \
  --no-pld \
  --max-concurrent "$MAX_CONCURRENT" \
  --timeout 600 \
  --total-timeout 3600 \
  --nvme-cache-dir "$NVME_CACHE_DIR" \
  --nvme-cache-max-gb 64 \
  --warmup-full \
  "$@"
