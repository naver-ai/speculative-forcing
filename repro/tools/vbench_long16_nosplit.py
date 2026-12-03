#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""VBench-Long standard mode (long_vbench_standard), 16 dimensions, sharded by prompt.

Long-video counterpart of vbench_std16_s5.py: symlinks "{prompt}-0.mp4" into a shard folder and
calls the official VBenchLong.evaluate(mode=long_vbench_standard); clip length follows the official
clip_length_mix.yaml (2 s / 10 s per dimension, max over a prompt's dimensions). Per-clip
imaging_quality is also written to {tag}_clips.json.

  python vbench_long16.py --gen GEN/mp4 --map map.json --dims a,b --name u1 --shard 0 --nshard 8 --out OUT
"""
import argparse, json, os, sys

VB = os.environ.get("VBENCH_SRC", "VBench")   # path to a VBench checkout (pip install -e it, or set this)
sys.path.insert(0, VB)

ap = argparse.ArgumentParser()
ap.add_argument("--gen", required=True); ap.add_argument("--map", required=True)
ap.add_argument("--dims", required=True); ap.add_argument("--name", required=True)
ap.add_argument("--shard", type=int, default=0); ap.add_argument("--nshard", type=int, default=1)
ap.add_argument("--out", required=True)
ap.add_argument("--sample", type=int, default=0, help="which seed to score (one seed per prompt)")
ap.add_argument("--full-info", default=f"{VB}/vbench2_beta_long/VBench_full_info.json")
ap.add_argument("--clip-length-config", default="clip_length_mix.yaml")
ap.add_argument("--expect-prompts", type=int, default=0)
a = ap.parse_args()

dims = a.dims.split(",")
FI = json.load(open(a.full_info)); M = json.load(open(a.map))
by_prompt = {r["prompt"]: r for r in M if r["sample"] == a.sample}   # one seed per prompt;
#            a multi-seed run must be scored per seed, not silently collapsed to seed 0
need = sorted({e["prompt_en"] for e in FI if set(dims) & set(e["dimension"]) and e["prompt_en"] in by_prompt})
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
    r = by_prompt[p]
    src = os.path.join(a.gen, f"rank0-{r['idx']}-0_lora.mp4"); dst = os.path.join(vdir, r["vbench_name"])
    if not os.path.exists(src): missing.append(src); continue
    if not os.path.lexists(dst): os.symlink(os.path.abspath(src), dst)
if missing:
    print(f"[{tag}] MISSING {len(missing)}", *missing[:10], sep="\n  ", flush=True); sys.exit(2)
sub_path = os.path.join(work, f"{tag}_subset_full_info.json")
sub_fi = [e for e in FI if e["prompt_en"] in set(mine)]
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
from vbench2_beta_long import VBenchLong
vb = VBenchLong(torch.device("cuda"), sub_path, work)
CLIPS = {}
if "imaging_quality" in dims:
    import vbench2_beta_long.imaging_quality as _IQ
    _orig = _IQ.reorganize_clips_results
    def _keep(detailed, dimension=None):
        CLIPS[dimension] = [dict(video_path=r["video_path"], video_results=float(r["video_results"]))
                            for r in detailed if "video_results" in r]
        return _orig(detailed, dimension=dimension)
    _IQ.reorganize_clips_results = _keep
KW = dict(sb_clip2clip_feat_extractor="dino", bg_clip2clip_feat_extractor="clip",
          imaging_quality_preprocessing_mode="longer", clip_length_config=a.clip_length_config,
          w_inclip=1.0, w_clip2clip=0.0, use_semantic_splitting=False,
          slow_fast_eval_config=f"{VB}/vbench2_beta_long/configs/slow_fast_params.yaml",
          # The official setting is dev_flag=False: --dev_flag is store_true (default False), and
          # with not dev_flag the code FORCES w_inclip=1.0 / w_clip2clip=0.0.
          # With True those weights are overwritten by the 0.5/0.5 of slow_fast_params.yaml, making
          # subject/background consistency "50% within clip + 50% across clips" instead.
          # That shifts every config together, so the ranking is unchanged, but the absolute values
          # every config shifts together (ranking unchanged), but the absolute values need False.
          # The other dimensions are unaffected.
          dev_flag=(os.environ.get("VBL_DEV_FLAG") == "1"),
          sb_mapping_file_path=f"{VB}/vbench2_beta_long/configs/subject_mapping_table.yaml",
          bg_mapping_file_path=f"{VB}/vbench2_beta_long/configs/background_mapping_table.yaml",
          num_of_samples_per_prompt=1, static_filter_flag=False)
vb.evaluate(videos_path=vdir, name=tag, prompt_list=[], dimension_list=dims, local=False, read_frame=False,
            mode="long_vbench_standard", **KW)
assert os.path.exists(res), f"no result json {res}"
if CLIPS:
    json.dump(CLIPS, open(os.path.join(work, f"{tag}_clips.json"), "w"))
print(f"LONG16_DONE {tag} prompts={len(mine)}", flush=True)
