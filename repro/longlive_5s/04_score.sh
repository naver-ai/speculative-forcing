#!/bin/bash
# VBench standard 16 dimensions, 5 samples per prompt.
#
# Scoring uses the ORIGINAL prompts (vb946_map.json) while generation used the rewritten
# ones -- that is the VBench convention; the rewritten file is row-aligned with the original
# so each prompt keeps its index and therefore its seed.
#
# Needs a VBench environment (not the generation venv): see repro/README.md.
#   SF_VBENCH_PY=/path/to/vbench/venv/bin/python bash repro/longlive_5s/04_score.sh
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
[ -n "$SF_VBENCH_PY" ] || { echo "set SF_VBENCH_PY to the VBench env python"; exit 1; }
DIMS=(subject_consistency background_consistency temporal_flickering motion_smoothness
      dynamic_degree aesthetic_quality imaging_quality object_class multiple_objects
      human_action color spatial_relationship scene appearance_style temporal_style
      overall_consistency)
read -ra G <<< "$SF_GPUS"
for row in ${@:-$SF_ROWS}; do
  w="$SF_OUT/score/$row"; mkdir -p "$w"; i=0; pids=()
  for d in "${DIMS[@]}"; do
    [ -f "$w/_work/${row}_${d}_s00of01_eval_results.json" ] && { i=$((i+1)); continue; }
    ( CUDA_VISIBLE_DEVICES=${G[$((i % ${#G[@]}))]} OMP_NUM_THREADS=4 \
        "$SF_VBENCH_PY" "$SF_REPO/repro/tools/vbench_std16_s5.py" \
          --gen "$SF_OUT/$row/mp4" --map "$SF_MAP" --dims "$d" \
          --name "${row}_${d}" --out "$w" --samples $SF_SAMPLES --expect-prompts 944 > "$w/log_$d.log" 2>&1 ) &
    pids+=($!); i=$((i+1)); sleep 3
    [ $((i % ${#G[@]})) -eq 0 ] && { wait "${pids[@]}"; pids=(); }
  done
  [ ${#pids[@]} -gt 0 ] && wait "${pids[@]}"
  echo "   $row: $(ls "$w/_work"/*eval_results.json 2>/dev/null | wc -l)/16 dimensions"
done
