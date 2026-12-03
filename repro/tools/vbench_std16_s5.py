#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""VBench standard mode (vbench_standard), 16 dimensions, sharded by prompt.

Symlinks the generated files (rank0-{idx}-0_lora.mp4) to VBench's naming convention
("{prompt}-{sample}.mp4") in a shard folder and calls the official VBench.evaluate with a
merge_std16.py combines the shards with the official per-dimension formula (same as one full run).

  python vbench_std16.py --gen GEN/mp4 --map map.json --dims a,b --name u1 --shard 0 --nshard 8 --out OUT
  --map: [{"idx": i, "prompt": p, "sample": s, "vbench_name": "p-s.mp4"}, ...]
  --full-info: VBench_full_info.json (for a subset, pass a filtered copy)
"""
import argparse, json, os, sys, glob

VB = os.environ.get("VBENCH_SRC", "VBench")   # path to a VBench checkout (pip install -e it, or set this)
sys.path.insert(0, VB)

ap = argparse.ArgumentParser()
ap.add_argument("--gen", required=True, help="folder with the generated mp4 files")
ap.add_argument("--map", required=True)
ap.add_argument("--dims", required=True)
ap.add_argument("--name", required=True)
ap.add_argument("--shard", type=int, default=0)
ap.add_argument("--nshard", type=int, default=1)
ap.add_argument("--out", required=True)
ap.add_argument("--full-info", default=f"{VB}/vbench/VBench_full_info.json")
ap.add_argument("--allow-missing", action="store_true", help="continue even if a video is missing (default: stop)")
ap.add_argument("--expect-prompts", type=int, default=0, help="stop if the number of scored prompts differs from this (0 = no check)")
ap.add_argument("--samples", type=int, default=5, help="samples per prompt (VBench standard is 5; 1 for a single-seed run)")
a = ap.parse_args()

dims = a.dims.split(",")
FI = json.load(open(a.full_info))
M = json.load(open(a.map))
by_prompt = {}
for r in M:
    by_prompt.setdefault(r["prompt"], []).append(r)
need_all = sorted({e["prompt_en"] for e in FI if set(dims) & set(e["dimension"])})
need = [p for p in need_all if p in by_prompt]                  # keep only prompts generated for this set
if len(need) != len(need_all):
    print(f"[info] full_info  prompts with this dimension: {len(need_all)}  in map: {len(need)} scored", flush=True)
if a.expect_prompts and len(need) != a.expect_prompts:
    raise SystemExit(f"scored prompts {len(need)} != expected {a.expect_prompts}")
mine = need[a.shard::a.nshard]
tag = f"{a.name}_s{a.shard:02d}of{a.nshard:02d}"
vdir = os.path.join(a.out, "_vids", tag); work = os.path.join(a.out, "_work")
os.makedirs(vdir, exist_ok=True); os.makedirs(work, exist_ok=True)
res = os.path.join(work, f"{tag}_eval_results.json")
if os.path.exists(res):
    print(f"skip {tag} (exists)", flush=True); sys.exit(0)

missing = []
for p in mine:
    rows = by_prompt.get(p, [])
    if len(rows) != a.samples:
        missing.append(f"{p}: map rows {len(rows)}")
    for r in rows:
        src = os.path.join(a.gen, f"rank0-{r['idx']}-0_lora.mp4")
        dst = os.path.join(vdir, r["vbench_name"])
        if not os.path.exists(src):
            missing.append(src); continue
        if not os.path.lexists(dst):
            os.symlink(os.path.abspath(src), dst)
if missing:
    print(f"[{tag}] MISSING {len(missing)}:", *missing[:10], sep="\n  ", flush=True)
    if not a.allow_missing:
        sys.exit(2)
sub_fi = [e for e in FI if e["prompt_en"] in set(mine)]
sub_path = os.path.join(work, f"{tag}_subset_full_info.json")
json.dump(sub_fi, open(sub_path, "w"))
dims = [d for d in dims if any(d in e["dimension"] for e in sub_fi)]      # drop dimensions with no prompt in this shard (avoids a divide-by-zero)
print(f"[{tag}] dims in shard: {dims}", flush=True)

import os as _os
_DET = _os.environ.get("VB_DET", "1") == "1"      # VB_DET=0: determinism makes the GRiT-based dimensions ~25x slower, so allow turning it off
if _DET:
    _os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")      # cuBLAS determinism (before torch is imported)
import torch
# Scoring determinism: a video scores the same no matter which dimensions a shard loads, or in which order
# (cudnn.benchmark picks algorithms from process history, which moved aesthetic/imaging by ~1e-4)
if _DET:
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True, warn_only=True)
print(f"[det] VB_DET={int(_DET)}", flush=True)
from vbench import VBench
vb = VBench(torch.device("cuda"), sub_path, work)
vb.evaluate(videos_path=vdir, name=tag, prompt_list=[], dimension_list=dims, local=False, read_frame=False,
            mode="vbench_standard", imaging_quality_preprocessing_mode="longer")
assert os.path.exists(res), f"no result json {res}"
print(f"STD16_DONE {tag} prompts={len(mine)} videos={len(os.listdir(vdir))}", flush=True)
