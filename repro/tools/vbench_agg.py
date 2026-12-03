#!/usr/bin/env python3
"""Official VBench aggregation: per-dimension scores -> Quality / Semantic / Total.

Quality  = sum_i w_i * (d_i - min_i) / (max_i - min_i) / sum_i w_i * 100   over the 7 quality dims
Semantic = the same over the 9 semantic dims
Total    = (4 * Quality + Semantic) / 5

The weights and normalisation bounds are VBench's own (vbench/scripts/constant.py:
DIM_WEIGHT, NORMALIZE_DIC). They are mirrored here so this script runs without a VBench
checkout; if one is importable it is used instead, so an upstream change cannot go unnoticed.
"""
QUALITY = ["subject consistency", "background consistency", "temporal flickering",
           "motion smoothness", "aesthetic quality", "imaging quality", "dynamic degree"]
SEMANTIC = ["object class", "multiple objects", "human action", "color",
            "spatial relationship", "scene", "appearance style", "temporal style",
            "overall consistency"]
WEIGHT = {"subject consistency": 1, "background consistency": 1, "temporal flickering": 1,
          "motion smoothness": 1, "aesthetic quality": 1, "imaging quality": 1,
          "dynamic degree": 0.5, "object class": 1, "multiple objects": 1, "human action": 1,
          "color": 1, "spatial relationship": 1, "scene": 1, "appearance style": 1,
          "temporal style": 1, "overall consistency": 1}
BOUNDS = {"subject consistency": (0.1462, 1.0), "background consistency": (0.2615, 1.0),
          "temporal flickering": (0.6293, 1.0), "motion smoothness": (0.706, 0.9975),
          "dynamic degree": (0.0, 1.0), "aesthetic quality": (0.0, 1.0),
          "imaging quality": (0.0, 1.0), "object class": (0.0, 1.0),
          "multiple objects": (0.0, 1.0), "human action": (0.0, 1.0), "color": (0.0, 1.0),
          "spatial relationship": (0.0, 1.0), "scene": (0.0, 0.8222),
          "appearance style": (0.0009, 0.2855), "temporal style": (0.0, 0.364),
          "overall consistency": (0.0, 0.364)}
try:                                                     # prefer the installed VBench
    import constant as _C                                # vbench/scripts/constant.py
    QUALITY, SEMANTIC = list(_C.QUALITY_LIST), list(_C.SEMANTIC_LIST)
    WEIGHT = dict(_C.DIM_WEIGHT)
    BOUNDS = {k: (v["Min"], v["Max"]) for k, v in _C.NORMALIZE_DIC.items()}
except Exception:
    pass


def _group(d, dims):
    """d: {dim_with_underscores: score in [0,1]} -> group score in [0,100], or None."""
    num = den = 0.0
    for name in dims:
        key = name.replace(" ", "_")
        if key not in d:
            return None
        lo, hi = BOUNDS[name]
        num += (d[key] - lo) / (hi - lo) * WEIGHT[name]
        den += WEIGHT[name]
    return num / den * 100


def scores(d):
    """-> (quality, semantic, total); any component is None when a dimension is missing."""
    q, s = _group(d, QUALITY), _group(d, SEMANTIC)
    total = (4 * q + s) / 5 if (q is not None and s is not None) else None
    return q, s, total
