#!/bin/bash
# Generate with per-token step routing.
#
#   bash scripts/inference.sh PROMPT_FILE OUT_DIR [head|tf|u1..u4] [5s|30s]
#
# One prompt per line; the seed is the line number. Defaults: head, 5s.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
PROMPTS=${1:?prompt file}; OUT=${2:?output dir}; METHOD=${3:-head}; LEN=${4:-5s}
PY=${PY:-python}
mkdir -p "$OUT"

case "$LEN" in
  5s)  FRAMES=21;  EPS_H=0.28; EPS0=0.497; EPS=0.327  ;;   #  81 frames
  30s) FRAMES=120; EPS_H=0.24; EPS0=0.357; EPS=0.2349 ;;   # 477 frames
  *) echo "length must be 5s or 30s"; exit 1 ;;
esac
case "$METHOD" in
  head) EXTRA="SF_UNIV_CKPT=$PWD/checkpoints/head_longlive.pt SF_HEAD_EPS=$EPS_H" ;;
  tf)   EXTRA="SF_TF_REL=1 SF_TF_REL_EPS0=$EPS0 SF_TF_REL_EPS=$EPS" ;;
  u1|u2|u3|u4) EXTRA="SF_FORCE_TIER=${METHOD#u}" ;;
  *) echo "method must be head | tf | u1..u4"; exit 1 ;;
esac

cfg="$OUT/config.yaml"
sed -e "s|^data_path:.*|data_path: $PROMPTS|" \
    -e "s|^output_folder:.*|output_folder: $OUT/mp4|" \
    -e "s|^num_output_frames:.*|num_output_frames: $FRAMES|" configs/longlive_inference.yaml > "$cfg"
echo "method=$METHOD  length=$LEN  $EXTRA"
# SF_DET_NOISE/SF_RESEED_PP make the refinement noise a function of (prompt, chunk, step)
# instead of the global RNG, so a run reproduces across machines and routing settings.
env SF_DET_NOISE=1 SF_RESEED_PP=1 $EXTRA \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    $PY inference.py --config_path "$cfg"
