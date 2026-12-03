#!/bin/bash
# Training pairs for the learned verifier: dense 4-step rollouts whose per-rung hidden
# states and measured convergence gaps become (input, target) for method/train_head.py.
#
#   SF_PROMPTS_REL=exp60/vidprom1k.txt SF_DUMP=/scratch/gdump bash method/dump_pairs.sh
#
# What it writes, per video directory, per chunk:
#   hid_s{k}_f{start}.npy   final-block hidden at rung k   (4680 x 1536 fp16 = 14.4 MB)
#   rel_f{start}.npy        rel_k labels for k = 1..K-1    (pooled, smoothed, clipped)
#
# Cost, measured on the 30 s setting: ~2.5 GPU-hours and ~1.7 GB per video, so a
# 1,000-prompt dump is roughly 50 GPU-hours and 1.7 TB. Put SF_DUMP on a local disk:
# training random-accesses it tens of thousands of times.
#
# ⚠ RECONSTRUCTED, NOT RE-RUN. The dump that trained the released checkpoint was lost
# before this release; this script is the same environment as repro/analysis/sig_dump50.sh
# (which is verified) with the prompt list and the rel-label dump turned on. Check the
# first video's output shapes before launching the whole thing.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../repro/longlive_30s/env.sh"
: "${SF_PROMPTS_REL:?set SF_PROMPTS_REL to the prompt list, relative to the engine root}"
: "${SF_DUMP:?set SF_DUMP to a local-disk output directory}"
mkdir -p "$SF_DUMP"
cfg="$SF_DUMP/config.yaml"
sed -e "s|^data_path:.*|data_path: $SF_PROMPTS_REL|" \
    -e "s|^output_folder:.*|output_folder: $SF_DUMP/mp4|" \
    -e "s|^num_output_frames:.*|num_output_frames: ${SF_LATENT_FRAMES:-120}|" \
    "$SF_ENGINE/configs/longlive_inference.yaml" > "$cfg"
read -ra G <<< "$SF_GPUS"; NG=${#G[@]}; pids=()
for i in "${!G[@]}"; do
  ( cd "$SF_ENGINE" && env SF_RESEED_PP=1 SF_DET_NOISE=1 SF_RESUME=1 \
      \
      SF_ANALYZE_OUT_BASE="$SF_DUMP/anlz" SF_DUMP_CHUNK0=1 \
      SF_HID_DUMP="$SF_DUMP/anlz" SF_HID_ALLSTEPS=1 SF_HID_LAYER=29 \
      SF_AN_LAYERS=29 \
      CUDA_VISIBLE_DEVICES=${G[$i]} OMP_NUM_THREADS=8 SF_IDX_MOD="$NG,$i" \
      PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
      "$SF_PY" inference.py --config_path "$cfg" > "$SF_DUMP/dump_$i.log" 2>&1 ) &
  pids+=($!); sleep 4
done
wait "${pids[@]}"
echo "dumped $(ls -d "$SF_DUMP"/anlz/[0-9]* 2>/dev/null | wc -l) videos, $(du -sh "$SF_DUMP" | cut -f1)"
