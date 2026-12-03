#!/bin/bash
# Throughput, in a dedicated pass. Reported FPS is generated frames per DiT forward second;
# the VAE and all I/O are excluded because routing only changes the DiT.
#   SF_NO_DECODE=1 skips the decode; ONE JOB PER GPU, never two.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
ROWS=${@:-$SF_ROWS}
for row in $ROWS; do
  d="$SF_OUT/fps/$row"; mkdir -p "$d"
  ( cd "$SF_ENGINE" && env $SF_COMMON $(sf_row_env $row) \
      CUDA_VISIBLE_DEVICES=${SF_GPUS%% *} OMP_NUM_THREADS=8 SF_NO_DECODE=1 \
      "$SF_PY" inference.py --config_path "$SF_OUT/$row/config.yaml" > "$d/prof.log" 2>&1 )
  "$SF_PY" - "$d/prof.log" <<'PY'
import re,sys,numpy as np
t=open(sys.argv[1],errors="ignore").read()
ms=[float(x) for x in re.findall(r"Diffusion generation time: ([\d.]+) ms", t)]
if ms: print(f"   {sys.argv[1].split('/')[-2]:8s} {len(ms)} clips - {$SF_FRAMES_OUT/(np.mean(ms[1:])/1000):.2f} FPS")
PY
done
