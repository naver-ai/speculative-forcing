# Environment settings per paper row

Reconstructed 2026-10-06 by reading the generation scripts in `repro/`. No file on the
machine recorded these combinations directly — they lived in shell history, which is why
this document exists. Each row below was verified against the script that produced the
numbers in the paper.

## Common to every row

```bash
SF_RESEED_PP=1        # re-seed per prompt; seed = the prompt's line number in the file
SF_DET_NOISE=1        # noise keyed on (prompt, chunk start, step), independent of routing
```

`SF_DET_NOISE` is what makes two configurations comparable: without it, a routed run and a
dense run draw different noise and the comparison is meaningless.

## Routing rows

Routing is on by default; `SF_CASCADE_LAYER` (default 29) selects the layer the router reads.

| Row | Extra environment |
|---|---|
| Uniform 1/2/3/4-step | `SF_FORCE_TIER={1,2,3,4}` — no signal evaluated at all |
| **Ours_H**, 30 s | `SF_UNIV_CKPT=checkpoints/head_longlive.pt SF_HEAD_EPS=0.24 ` |
| **Ours_H**, 5 s | same checkpoint, `SF_HEAD_EPS=0.28` |
| **Ours_TF**, 30 s | `SF_TF_REL=1 SF_TF_REL_EPS0=0.357 SF_TF_REL_EPS=0.2349` |
| **Ours_TF**, 5 s | `SF_TF_REL=1 SF_TF_REL_EPS0=0.497 SF_TF_REL_EPS=0.327` |
| ε sweep (30 s) | `SF_HEAD_EPS ∈ {0.16, 0.20, 0.24, 0.28, 0.32}` |

A historical note that matters if you compare against intermediate artifacts: the first
Some of our 30 s exploration used `SF_HEAD_EPS=0.239`; the deployed value is **0.24**,
and that is what the paper reports and what `repro/longlive_30s/env.sh` sets.

## Measurement rows

| Purpose | Environment |
|---|---|
| Throughput | add `SF_NO_DECODE=1`; one job per GPU, never two (a shared GPU cost us a 6 % error once) |
| Head training pairs | `SF_ANALYZE_OUT_BASE SF_HID_DUMP SF_HID_ALLSTEPS=1 SF_HID_LAYER=29 SF_DUMP_CHUNK0=1`, no `SF_CASCADE` — what `sf/dump_pairs.sh` sets |

## Sharding and resume

| Variable | Meaning |
|---|---|
| `SF_IDX_MOD="N,R"` | this process handles prompts with `idx % N == R`. Indices stay global, so output names never collide |
| `SF_IDX_LIST="3,7,21"` | only these indices, keeping each prompt's original line number (and therefore its seed) |
| `SF_RESUME=1` | skip prompts whose mp4 already exists — safe after an OOM on a shared GPU |

Because the seed is the line number, **a subset run must use the full prompt file with
`SF_IDX_LIST`**, never a trimmed file. Trimming silently changes every seed.

## The full variable catalogue

The engine reads 29 `SF_*` names and nothing else: the operating point (the rows above),
the reproducibility pair (`SF_DET_NOISE`, `SF_RESEED_PP`, plus `SF_DETERMINISTIC` and
`SF_DET_SEED`), the sharding and resume helpers (`SF_IDX_LIST`, `SF_IDX_MOD="<n>,<i>"`, `SF_RESUME`),
`SF_NO_DECODE` for throughput, `SF_OUT`, and the
training-dump group used by `sf/dump_pairs.sh` (`SF_ANALYZE_OUT{,_BASE}`, `SF_AN_LAYERS`,
`SF_HID_DUMP`, `SF_HID_ALLSTEPS`, `SF_HID_LAYER`, `SF_HID_STEPS`, `SF_DUMP_CHUNK0`,
`SF_REL_DUMP`, `SF_LATENT_HW`) with `SF_HEAD_SEED`/`SF_SGD_SEED` for the trainer. The four
inference optimizations are code defaults, not switches; `PROVENANCE.md` lists them and the
research-only paths that are not in this release.

`inference.py` derives a per-prompt `SF_HID_DUMP` from the `_BASE` value you set, so each
prompt writes its dump to its own subfolder.
