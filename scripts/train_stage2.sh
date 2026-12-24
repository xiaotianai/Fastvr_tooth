#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# =============================================================================
# User configuration
# =============================================================================
MODEL_BASE="/mnt/workspace/public/pretrained/Wan-AI/Wan2.2-TI2V-5B"
STAGE1_CHECKPOINT="/mnt/workspace/tianlang/FastVR/results/train/stage1_hdtf_ultravideo_talkvid_merged/checkpoints/epoch-2-step-14900"  # Directory containing both DiT shards.
DATASET_JSONL="/mnt/workspace/tianlang/FastVR/configs/training/video_list_VFHQ.jsonl"
OUTPUT="$ROOT/outputs/stage2_GPEN_nogan"
ACCELERATE_CONFIG="$ROOT/configs/accelerate/zero2.yaml"
FFMPEG_PATH="/mnt/workspace/tianlang/ffmpeg-7.0.2-amd64-static/ffmpeg"  # Optional FFmpeg executable; empty uses PATH or imageio-ffmpeg.

NPROC_PER_NODE=8
# =============================================================================

export FASTVR_MODEL_BASE="$MODEL_BASE"
export FASTVR_STAGE1_CHECKPOINT="$STAGE1_CHECKPOINT"
export FASTVR_DATASET_JSONL="$DATASET_JSONL"
export FASTVR_OUTPUT="$OUTPUT"
export FFMPEG_PATH
CONFIG="$ROOT/configs/training/stage2_pixel.yaml"
exec accelerate launch \
  --config_file "$ACCELERATE_CONFIG" \
  --num_processes "$NPROC_PER_NODE" \
  -m fastvr.train --config "$CONFIG"
