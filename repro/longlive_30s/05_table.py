#!/usr/bin/env python3
"""Aggregate the 16 VBench-Long dimension files into the paper's row and diff against it.

Run after 02/03/04. Prints the reproduced row next to `reference_table30s.json`, which holds the
numbers the paper reports, so a mismatch is visible instead of silent. Aggregation is
VBench's own (repro/tools/vbench_agg.py): normalised, weighted, Total = (4*Q + S)/5.

usage: python repro/longlive_30s/05_table.py [--out $SF_OUT]
"""
import argparse, glob, json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools"))
from vbench_agg import scores, QUALITY, SEMANTIC

ap = argparse.ArgumentParser()
ap.add_argument("--out", default=os.environ.get("SF_OUT", ""))
ap.add_argument("--ref", default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                              "reference_table30s.json"))
a = ap.parse_args()
REF = json.load(open(a.ref))
NDIM = len(QUALITY) + len(SEMANTIC)

def read_row(row):
    d = {}
    for p in glob.glob(f"{a.out}/score/{row}/_work/*eval_results.json"):
        for k, v in json.load(open(p)).items():
            d[k] = float(v[0] if isinstance(v, list) else v)
    return d

print(f"{'row':<9}{'dims':>5}  {'Quality':>8} {'Semantic':>9} {'Total':>7}   vs paper")
for row, ref in REF["rows"].items():
    d = read_row(row)
    if not d:
        print(f"{row:<9}{0:>5}  - not scored yet")
        continue
    q, s, tot = scores(d)
    if tot is None:
        have = len(d)
        print(f"{row:<9}{have:>5}  incomplete ({have}/{NDIM} dimensions)")
        continue
    print(f"{row:<9}{len(d):>5}  {q:8.2f} {s:9.2f} {tot:7.2f}   "
          f"paper {ref['quality']:.2f}/{ref['semantic']:.2f}/{ref['total']:.2f}"
          f"  dTotal {tot - ref['total']:+.2f}")

print("\n" + REF["note"])
print("Run-to-run spread with SF_DET_NOISE is about 0.05 Quality points; a larger gap is a "
      "real difference, not noise.")
