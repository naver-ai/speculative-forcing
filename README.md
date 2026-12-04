# Speculative Forcing

### [Paper](https://arxiv.org/abs/2610.22347) | [Project Page](https://speculative-forcing.github.io/)

Official code for **Speculative Forcing for Efficient Autoregressive Video Generation**.

Few-step autoregressive video models spend the same number of denoising steps on every
token, although most tokens stop changing after the first one. Speculative Forcing treats
the first step's output as a draft, verifies each token, and commits the ones that are
already converged — the rest keep refining. On LongLive this is **1.5x faster at equal
quality**, with no change to the generator: it stays frozen, and only a 4.11M-parameter
verifier head is trained. A training-free variant needs no training at all.

## Getting started

### Step 1. Installation

```bash
git clone https://github.com/naver-ai/speculative-forcing && cd speculative-forcing
conda create -n sf python=3.10 -y && conda activate sf
pip install -r requirements.txt
pip install flash-attn --no-build-isolation
```

### Step 2. Download weights

```bash
bash scripts/download_weights.sh     # Wan2.1-T2V-1.3B + LongLive-1.3B base and LoRA
```
The verifier head is already in `checkpoints/head_longlive.pt` (16 MB).

### Step 3. Run a demo

```bash
printf '%s\n' "a drone shot over a snowy mountain ridge at sunrise" > prompts.txt
bash scripts/inference.sh prompts.txt out/ head 5s
```

`head` is the learned verifier, `tf` the training-free one, `u1`..`u4` the uniform
baselines through the same code path. The last argument is `5s` or `30s`; the script
applies the tolerance reported for that length.

### Step 4. Measure throughput

```bash
bash scripts/throughput.sh prompts.txt fps/ head 30s
```

Frames over DiT forward time, with VAE decoding and video writing skipped — the paper's
definition. One job per GPU, and exclude a card that thermally throttles.

## Results

LongLive 1.3B, VBench. `Ours_H` is the learned verifier, `Ours_TF` the training-free one.

| 5 s | Steps | FPS | Total | | 30 s | Steps | FPS | Drift | Total |
|---|---|---|---|---|---|---|---|---|---|
| 1-step | 1.00 | 67.97 | 79.06 | | 1-step | 1.00 | 61.6 | 2.930 | 80.82 |
| 2-step | 2.00 | 44.54 | 82.46 | | 2-step | 2.00 | 40.9 | 1.992 | 82.32 |
| 4-step | 4.00 | 26.40 | 83.08 | | 4-step | 4.00 | 24.5 | 1.722 | 82.69 |
| **Ours_TF** | 1.65 | 43.61 | 83.12 | | **Ours_TF** | 1.71 | 38.8 | **1.685** | 82.75 |
| **Ours_H** | 1.68 | **41.74** | **83.21** | | **Ours_H** | 1.72 | **37.8** | 1.707 | **82.81** |

Operating points, as reported:

| | `Ours_H` | `Ours_TF` (τ_red, τ_stab) |
|---|---|---|
| 5 s | ε = 0.28 | (0.497, 0.327) |
| 30 s | ε = 0.24 | (0.357, 0.2349) |

## Reproducing the paper

```bash
python evalsets/prepare.py --src /path/to/Self-Forcing/prompts/vbench   # the prompt files
source repro/longlive_30s/env.sh
bash   repro/longlive_30s/02_generate.sh    # 946 prompts x 30 s, one seed, six rows
bash   repro/longlive_30s/03_throughput.sh
bash   repro/longlive_30s/04_score.sh       # VBench-Long, 16 dimensions
python repro/longlive_30s/05_table.py       # prints the table next to the paper's numbers
```

`repro/longlive_5s/` does the same for the 5 s table. To train the verifier yourself:
`sf/dump_pairs.sh` for the rollout dump, then `sf/train_head.py` (these two also need
`scipy`, which inference does not). `LIMITATIONS.md` says
what this repository cannot give you.

## Citation

```bibtex
@article{choi2026speculative,
  title   = {Speculative Forcing for Efficient Autoregressive Video Generation},
  author  = {Choi, Hyunwook and Kim, Seungryong and Han, Dongyoon and Yun, Sangdoo},
  journal = {arXiv preprint arXiv:2610.22347},
  year    = {2026}
}
```

## License

Apache License 2.0 (`LICENSE`). Most of this repository is NVlabs/LongLive, also
Apache-2.0; `NOTICE` and `PROVENANCE.md` record what came from where and what we changed.
The weights you download keep their own terms.

## Acknowledgements

Built on [LongLive](https://github.com/NVlabs/LongLive) and
[Wan2.1](https://github.com/Wan-Video/Wan2.1). The evaluation prompts are
[Self-Forcing](https://github.com/guandeh17/Self-Forcing)'s rewrites of
[VBench](https://github.com/Vchitect/VBench); head training uses
[VidProM](https://github.com/WangWenhao0716/VidProM) prompts.
