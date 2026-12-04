# Provenance

## Vendored upstream

This repository contains **NVlabs/LongLive** (Apache-2.0), branch `v1.0`, commit
**`949a935`** ("Merge pull request #69 from zhiy-Wang/fix-comment-step-number").

We ship the code rather than a patch because the commit we developed against,
`e52d9ef6865d843282a6b5e9d46d03b35f88929d`, **no longer exists upstream** — the `v1.0`
history was rewritten, and the same merge is now `949a935`. We verified that the three
files we modify are byte-identical between our original base and `949a935`, so the
vendored tree is the code the paper's numbers came from.

Not included from upstream: `assets/` and `videos/` (14 MB of demo media), their
`README.md` and `CONTRIBUTING.md`. Everything else is verbatim -- including upstream paths
this work does not use (LongLive's own trainer, the interactive and streaming pipelines,
the Wan utilities). They are kept so that this tree can be diffed against `949a935`
file-for-file; our method never enters them.

## What we changed

Five upstream files, all on the inference path:

| File | Change |
|---|---|
| `pipeline/causal_inference.py` | per-token routing: the verifiers, the smoothing, the sparse refine loop, the clean-KV pass and its merge into the next chunk's first forward |
| `wan/modules/causal_model.py` | sparse self-attention over the active rows, in-place KV writes, token-uniform modulation |
| `inference.py` | the switches those two read, LoRA folding, deterministic-kernel mode |
| `utils/dataset.py` | `import datasets` made lazy. Inference uses `TextDataset`, which never touches it, and a recent `datasets` pulls in numpy>=2 / huggingface-hub>=1.31 and breaks the pinned transformers |
| `wan/modules/model.py` | `_set_gradient_checkpointing` accepts the keyword arguments diffusers>=0.34 passes (the pinned 0.31 does not, but a newer install otherwise fails) |

Everything our method adds is off unless a verifier is configured, so the uniform
baselines run through the same code path -- which is how they were measured.

## Difference from the tree the paper's numbers came from

The research tree carried every experiment we ran: abandoned subsystems, probe and dump
paths, and 142 environment switches. What is released is that engine with the dead parts
removed and the settings we actually used turned into code defaults:

* **Abandoned subsystems deleted.** Token copying, refresh exchange, the rescue ladder,
  progressive re-decision, history retrieval, CUDA-graph replay, fused QKV/LayerNorm
  kernels, attention-mass routing variants and ~50 probe/dump switches. Each was off in
  every reported run.
* **Switches: 142 -> 29.** What remains is the operating point (verifier choice and its
  tolerance), the reproducibility controls, the sharding/resume helpers and the
  training-dump switches. Nothing that changes the method is left as an environment
  variable.
* **Routing is derived, not switched.** Adaptive routing turns on when a router is
  configured (learned verifier, training-free signal, or a forced uniform tier) and off
  otherwise -- the off path is the plain dense loop the training dump needs. (We first
  hardcoded it on, which silently made the dump path unreachable; the dump produced no
  files until we ran it.)
* **The four optimizations are defaults, not flags**: hoisted sparse-path constants,
  in-place KV-window roll, the merged clean+step-0 forward, and folding the released LoRA
  into the base weights. All four were on in every reported run; none changes an output.
* **Verifier defaults are explicit.** The verifier reads the final transformer block
  (every reported run set this), the token grid is derived from the tensor instead of
  hardcoded to 30x52 (numerically identical at that resolution), and a verifier configured
  without its threshold now stops instead of falling back to another operating point.
* **An undocumented early exit is removed.** The research tree skipped the rung-level
  re-decision once fewer than 10 % of a chunk was still active, letting those tokens finish
  the ladder instead. It was on by default (an env var nobody set), so the paper's numbers
  include it, but the paper describes the verifier as applied at every decision point and
  this release does exactly that -- no hand-set fraction in the loop. What it costs, measured
  on 128 prompts x **3 seeds** x 30 s at eps=0.24, paired per (prompt, seed): imaging quality
  **-0.14 +/- 0.12**, aesthetic **+0.01 +/- 0.11** (no effect), and the step budget drops
  **0.8 %**, so throughput rises about the same. On the reported 30 s row that moves Mean
  Steps 1.72 -> 1.70 and Total by about -0.02, which is inside the rerun spread of the
  scoring itself. A single-seed read of the same comparison gave -0.42 imaging / -0.74
  aesthetic; it did not replicate (per-seed aesthetic deltas -0.08, +0.06, +0.05), so the
  three-seed figures are the ones to trust.
* A debug print is gone (`[PIDX]`, a prompt-boundary marker used for one analysis).

### How we checked that the cleanup changed nothing

The released engine and the research tree were run from the same prompts and seeds in five
configurations -- learned verifier and training-free at 5 s, learned verifier, training-free
and uniform 4-step at 30 s.

Bit-identical video is not achievable here, and not because of this cleanup: two runs of the
**same** code on the **same** GPU under `SF_DETERMINISTIC=1` already produce different files
(PSNR between them is about 48 dB, i.e. a handful of least-significant pixel bits). Routing
sits on a threshold, so a kernel's non-associative reduction order is enough to move a token.
The equivalence test is therefore:

1. **Routing decisions identical.** The per-chunk tier histograms (`[TIERS]`, `[TIERSU]`) must
   match exactly, for every chunk of every clip. These are integer decisions: if the cleanup
   had changed what the verifier accepts, this is where it would show.
2. **DiT forward count identical.** Instrumented at `WanDiffusionWrapper.forward`. A lost
   optimization or a lost pass would change the count even when the pixels look the same.
3. **Pixel difference within the run-to-run floor.** PSNR(reference, released) must be at
   least as high as PSNR(reference run 1, reference run 2) on the same GPU.

Measured, two prompts per configuration, each configuration on one GPU (reference twice, then
the release):

| configuration | routing | DiT forwards | PSNR floor (ref vs ref) | PSNR release |
|---|---|---|---|---|
| `Ours_H`, 5 s | identical | 29 / 29 / 29 | 47.56, 49.39 dB | 47.83, 49.30 dB |
| `Ours_TF`, 5 s | identical | 30 / 30 / 30 | 47.10, 49.48 dB | 47.10, 48.84 dB |
| `Ours_H`, 30 s | identical | 241 / 241 / 241 | 47.08, 48.67 dB | 47.07, 48.74 dB |
| `Ours_TF`, 30 s | identical | 159 / 159 / 159 | 47.12, 48.82 dB | 47.10, 48.90 dB |
| uniform 4-step, 30 s | identical | 320 / 320 / 320 | 48.62, 49.10 dB | 48.60, 49.17 dB |

The forward counts are also a sanity check on the method itself: at 30 s the learned verifier
issues 241 forwards where uniform 4-step issues 320, and the training-free router 159.

## Our own code

`sf/` (verifier head, its trainer, the rollout dump), `checkpoints/head_longlive.pt`,
`evalsets/prepare.py`, `scripts/`, `repro/`.
