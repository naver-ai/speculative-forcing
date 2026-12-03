#!/bin/bash
# Generate the six rows of Table main_30s: 944 VBench prompts x 5 seeds x 5 s.
#   usage: bash repro/longlive_5s/02_generate.sh [row ...]      (default: all six)
#
# The seed is the prompt's line number, so a subset must be taken with SF_IDX_LIST against
# the FULL prompt file — never by trimming the file, which silently changes every seed.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
ROWS=${@:-$SF_ROWS}
read -ra G <<< "$SF_GPUS"; NG=${#G[@]}

for row in $ROWS; do
  out="$SF_OUT/$row/mp4"; mkdir -p "$out"
  cfg="$SF_OUT/$row/config.yaml"
  sed -e "s|^data_path:.*|data_path: $SF_PROMPT_REL|" \
      -e "s|^output_folder:.*|output_folder: $out|" \
      -e "s|^num_output_frames:.*|num_output_frames: $SF_LATENT_FRAMES|" \
      "$SF_ENGINE/configs/longlive_inference.yaml" > "$cfg"
  echo "== $row : $(sf_row_env $row)"
  pids=()
  for i in "${!G[@]}"; do          # shard by prompt index, one job per GPU
    ( cd "$SF_ENGINE" && env $SF_COMMON $(sf_row_env $row) \
        CUDA_VISIBLE_DEVICES=${G[$i]} OMP_NUM_THREADS=8 SF_RESUME=1 \
        SF_IDX_MOD="$NG,$i" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
        "$SF_PY" inference.py --config_path "$cfg" > "$SF_OUT/$row/gen_$i.log" 2>&1 ) &
    pids+=($!); sleep 4
  done
  wait "${pids[@]}"
  echo "   $row: $(ls "$out" | wc -l)/$SF_NVID videos"
done
