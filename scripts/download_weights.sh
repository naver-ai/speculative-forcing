#!/bin/bash
# Public weights. Ours (the verifier head) is already in checkpoints/.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
mkdir -p wan_models longlive_models/models

# Wan2.1-T2V-1.3B — the backbone LongLive distils from (VAE and T5 live here too)
[ -d wan_models/Wan2.1-T2V-1.3B ] || \
  huggingface-cli download Wan-AI/Wan2.1-T2V-1.3B --local-dir wan_models/Wan2.1-T2V-1.3B

# LongLive 1.3B — base weights and the released LoRA
[ -f longlive_models/models/longlive_base.pt ] || \
  huggingface-cli download Efficient-Large-Model/LongLive-1.3B models/longlive_base.pt \
    --local-dir longlive_models
[ -f longlive_models/models/lora.pt ] || \
  huggingface-cli download Efficient-Large-Model/LongLive-1.3B models/lora.pt \
    --local-dir longlive_models

ls -l checkpoints/head_longlive.pt longlive_models/models/*.pt
echo "weights ready"
