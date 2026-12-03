# Evaluation prompts

Not redistributed — `prepare.py` rebuilds them and verifies the checksums.

```bash
git clone https://github.com/guandeh17/Self-Forcing /tmp/self-forcing
python evalsets/prepare.py --src /tmp/self-forcing/prompts/vbench
```

| File | What it is | md5 |
|---|---|---|
| `vb946_ext.txt` | Self-Forcing's rewrite of the VBench prompts, **verbatim** (946 lines). The 30 s table generates from this. | `f94e3c4018db6deb99bd2ce272940ec5` |
| `vbench5s_x5_ext.txt` | 944 of those prompts, five times each (4,720 lines). The 5 s table. | `85d74b4e94bd0e24c4b0345b88c219fa` |
| `vb946_map.json` | line index → original VBench prompt, which is how the scorer names a video | `5b13f07cf2b6fb0610eb397fb0980092` |
| `vbench5s_x5_map.json` | the same for the 5 s list, with the sample index | `6a7f338a401b65b970a8911092aa3cbf` |

**Why 944 and not 946.** VBench's original prompt list has two entries twice ("The bund
Shanghai, oil painting" and "A beautiful coastal beach in spring, waves lapping on sand by
the shore") because they belong to two dimension groups. Self-Forcing's rewrites of the two
copies differ, so the file has 946 distinct lines — but the standard scorer keys a video by
its *original* prompt text, so the two clips would overwrite each other. We keep the first
occurrence of each, leaving 944 prompts × 5 samples.

**The seed is the line number.** Subset a run with `SF_IDX_LIST` or `SF_IDX_MOD` against the
full file; trimming the file silently changes every seed in it.
