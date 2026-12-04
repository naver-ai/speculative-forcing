#!/bin/bash
# Every path this reproduction needs, in one place. Source it; do not edit the other scripts.
#
#   source repro/table5s/env.sh
#
# The historical scripts under repro/ and notes/ keep their original hard-coded paths on
# purpose — they are the record of what was actually run. This directory is the clean path.

# ---- where you put things -------------------------------------------------------------
export SF_REPO="${SF_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
export SF_WORK="${SF_WORK:-$HOME/sf_work}"        # scratch: generations, scores
export SF_ENGINE="${SF_ENGINE:-$SF_REPO}"         # the engine is this repository
export SF_PY="${SF_PY:-python}"
export SF_OUT="${SF_OUT:-$SF_WORK/out/table5s}"

# ---- weights --------------------------------------------------------------------------
# scripts/download_weights.sh puts these where the engine expects them.
export SF_HEAD="${SF_HEAD:-$SF_REPO/checkpoints/head_longlive.pt}"

# ---- evaluation (run evalsets/prepare.py first: the prompt files are generated) -----------------------------------------------------------------------
export SF_PROMPTS="${SF_PROMPTS:-$SF_REPO/evalsets/vbench5s_x5_ext.txt}"   # 944 prompts x 5 seeds = 4,720 lines
export SF_MAP="${SF_MAP:-$SF_REPO/evalsets/vbench5s_x5_map.json}"          # original prompts, for scoring
export SF_VBENCH_PY="${SF_VBENCH_PY:-}"   # python of the VBench env; see 04_score.sh

# ---- GPUs -----------------------------------------------------------------------------
# One job per GPU. Never two: a shared GPU cost us a 6 % throughput error once, silently.
export SF_GPUS="${SF_GPUS:-0 1 2 3 4 5 6 7}"

# ---- the environment every row shares --------------------------------------------------
# SF_DET_NOISE is what makes two configurations comparable: without it a routed run and a
# dense run draw different noise and the comparison is meaningless.
export SF_COMMON="SF_RESEED_PP=1 SF_DET_NOISE=1"
# Routed rows only. SF_ROUTE_CHUNK0 lets the router act on chunk 0 too; without it chunk 0
# is forced dense and the step budget is not comparable with the uniform rows.
export SF_CASCADE_ENV=""   # routing is on by default (see README)

# ---- the six rows of Table "main_30s" ---------------------------------------------------
# Name            extra environment
sf_row_env() {
  case "$1" in
    u1)      echo SF_FORCE_TIER=1" ;;
    u2)      echo SF_FORCE_TIER=2" ;;
    u3)      echo SF_FORCE_TIER=3" ;;
    u4)      echo SF_FORCE_TIER=4" ;;
    ours_tf) echo SF_TF_REL=1 SF_TF_REL_EPS0=0.497 SF_TF_REL_EPS=0.327" ;;
    ours_h)  echo SF_UNIV_CKPT=$SF_HEAD SF_HEAD_EPS=0.28" ;;
    *) echo "unknown row: $1" >&2; return 1 ;;
  esac
}
export -f sf_row_env
export SF_ROWS="u1 u2 u3 u4 ours_tf ours_h"
# 5 s = 21 latent frames = 81 output frames; VBench standard 16 dims at 5 samples/prompt
export SF_LATENT_FRAMES=21 SF_FRAMES_OUT=81 SF_NVID=4720 SF_SAMPLES=5
export SF_PROMPT_REL="$SF_PROMPTS"        # evalsets/prepare.py writes this file
