# What this release does not give you

Honest list, so nobody has to discover it by running out of disk.

### 1. The learned verifier cannot be retrained bit-for-bit
The dump that trained the released checkpoint (1K VidProM prompts, dense 4-step rollouts)
was lost before this release, and the exact trainer invocation (`--steps`, `--npairs`) was
not recorded. `checkpoints/head_longlive.pt` is a mid-run snapshot selected on held-out
loss, not the end of a fixed schedule. `sf/dump_pairs.sh` reconstructs the dump environment
but has not been re-run; budget ~50 GPU-hours and ~1.7 TB for 1,000 prompts at 30 s.

### 2. The tables are read out, not typeset
`repro/*/05_table.py` prints the reproduced row next to the paper's numbers
(`reference_table{5s,30s}.json`) so a mismatch is visible, but the LaTeX in the paper was
assembled by hand from that output.

### 3. Scoring needs a VBench environment we do not ship
Two separate environments are required because the quality and semantic dimensions have
incompatible dependency pins; `repro/README.md` lists the versions and weights we used.

### 4. Throughput is DiT-only
Reported FPS is generated frames over DiT forward time, excluding VAE encode/decode, as
stated in the paper. It includes the clean KV pass and the verifier. Mean Steps excludes
the clean pass. Measure with one job per GPU: a shared GPU cost us a silent 6 % error once.

### 5. Numbers are single-machine
Everything was run on H100s with the pins in `requirements.txt`. Routing decisions sit on a
threshold, so a different kernel or dtype can flip a token's acceptance and the clip
diverges from there. `SF_DETERMINISTIC=1` pins cuDNN/cuBLAS algorithm choice and TF32 for
exact-reproduction runs, at some cost in speed. It is not bit-exact even so: two runs of the
same code on the same GPU land about 48 dB PSNR apart (a few least-significant pixel bits).
Routing decisions, however, were identical across every run we compared -- the tier
histograms are reproducible even when the pixels are not.

### 6. What we re-checked
The released engine routes identically to the research tree that produced the paper's numbers
and issues the same number of DiT forwards, with pixel differences inside the run-to-run noise
floor; `PROVENANCE.md` describes the test and why bit-identity is not the right criterion here.
We then re-measured on one machine, 30 s, 48 prompts,
one job per GPU with throttled cards excluded:

| | this release | paper (946 prompts) |
|---|---|---|
| Mean steps / FPS, uniform 4-step | 4.000 / 23.89 | 4.00 / 24.5 |
| Mean steps / FPS, `Ours_H` | 1.639 / 36.97 | 1.72 / 37.8 |
| Mean steps / FPS, `Ours_TF` | 1.666 / 37.35 | 1.71 / 38.8 |
| Speed-up over 4-step, `Ours_H` | **1.548x** | 1.543x |
| Speed-up over 4-step, `Ours_TF` | **1.563x** | 1.584x |

The research tree also carried an early exit that skipped the rung-level re-decision once
fewer than 10 % of a chunk was still active. It is not in this release (`PROVENANCE.md`
explains why and what it costs: imaging -0.14 +/- 0.12, aesthetic unchanged, 0.8 % less
budget), so the released engine runs about 0.4 % faster than the reported row at a Mean
Steps of 1.70 rather than 1.72.

Absolute FPS is 2-4 % lower here than in the paper: a different machine, different clocks.
The ratio -- which is what the paper claims -- reproduces to within 0.3 % for `Ours_H`. The
step budget is content-dependent, so a 48-prompt sample lands a few percent off the 946-prompt
mean. Measure FPS per machine, one job per GPU, excluding cards that throttle.
