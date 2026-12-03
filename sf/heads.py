#!/usr/bin/env python3
"""Verifier head architectures. Single source of truth for training and deployment.

Input  x: [B, T, D], T = F * th * tw, frame-major (token = f*th*tw + i*tw + j)
Output   : [B, T, nout]

`cap_h96` is the head reported in the paper: layer normalization, three 3D convolutions
with channel dimensions D -> 96 -> 48 -> 1 (first two 3x3x3 with GELU, the last 1x1x1),
average-pooled over 2x2x2 token blocks and expanded back by nearest-neighbour
interpolation. 4.11M parameters at D=1536, shared across denoising steps.

`mlp` is the per-token baseline of Table A / Table B: same input, no spatial context.

The token grid comes from SF_HEAD_GRID="th,tw" and defaults to LongLive 1.3B at
832x480 (60x104 latents -> 30x52 after the 2x2 patching).
"""
import os
import torch
import torch.nn as nn
import torch.nn.functional as F

TH, TW = 30, 52                          # latent grid of the 480p setting (per frame)


def _reshape_to_grid(x, Fr):            # [B,T,D] -> [B,D,Fr,th,tw]
    B, T, D = x.shape
    return x.view(B, Fr, TH, TW, D).permute(0, 4, 1, 2, 3).contiguous()


def _grid_to_tokens(g):                 # [B,C,Fr,th,tw] -> [B,T,C]
    B, C, Fr, th, tw = g.shape
    return g.permute(0, 2, 3, 4, 1).reshape(B, Fr * th * tw, C)


class MLP(nn.Module):
    """Per-token baseline: no spatial context."""

    def __init__(s, D=1536, nout=1):
        super().__init__()
        s.n = nn.LayerNorm(D)
        s.f1 = nn.Linear(D, 512)
        s.a = nn.GELU()
        s.f2 = nn.Linear(512, nout)

    def forward(s, x, Fr):
        return s.f2(s.a(s.f1(s.n(x))))


class Conv3dBlockST(nn.Module):
    """The reported head. Spatiotemporal convolutions, then block-wise pooling.

    Pooling over Pt x P x P blocks (2x2x2) and nearest expansion back to the grid makes
    the prediction agree inside a block: an isolated over-prediction is absorbed by its
    spatial neighbours and by the adjacent latent frames, at the cost of a coarser
    decision granularity.
    """

    def __init__(s, D=1536, nout=1, hid=96, P=2, Pt=2):
        super().__init__()
        s.P, s.Pt = P, Pt
        s.n = nn.LayerNorm(D)
        s.c1 = nn.Conv3d(D, hid, 3, padding=1)
        s.c2 = nn.Conv3d(hid, hid // 2, 3, padding=1)
        s.c3 = nn.Conv3d(hid // 2, nout, 1)
        s.a = nn.GELU()

    def forward(s, x, Fr):
        g = _reshape_to_grid(s.n(x), Fr)
        h = s.a(s.c1(g))
        h = s.a(s.c2(h))
        h = s.c3(h)                                     # [B,nout,F,th,tw]
        p, pt = s.P, s.Pt
        Fq, H, W = h.shape[-3], h.shape[-2], h.shape[-1]
        pf, ph, pw = (-Fq) % pt, (-H) % p, (-W) % p
        if pf:                                          # replicate the last latent frame
            h = torch.cat([h, h[:, :, -1:].expand(-1, -1, pf, -1, -1)], 2)
        if ph or pw:                                    # 5D tensors take no 4-element pad
            B_, C_, F_, H_, W_ = h.shape
            h = F.pad(h.reshape(B_ * C_, F_, H_, W_), (0, pw, 0, ph), mode="replicate")
            h = h.reshape(B_, C_, F_, H_ + ph, W_ + pw)
        h = F.avg_pool3d(h, (pt, p, p))
        h = h.repeat_interleave(pt, -3).repeat_interleave(p, -2).repeat_interleave(p, -1)
        return _grid_to_tokens(h[..., :Fq, :H, :W])


ARCHS = {
    "cap_h96": lambda D, nout: Conv3dBlockST(D, nout, hid=96, P=2, Pt=2),
    "mlp": MLP,
}


def build_head(arch, D=1536, nout=1):
    return ARCHS[arch](D=D, nout=nout)


def save_head(model, arch, path, nout=1):
    torch.save({"arch": arch, "nout": nout, "state_dict": model.state_dict()}, path)


def load_head(path, map_location="cpu"):
    ck = torch.load(path, map_location=map_location, weights_only=False)
    m = build_head(ck["arch"], D=ck.get("D", 1536), nout=ck.get("nout", 1))
    m.load_state_dict(ck["state_dict"])
    return m.eval()


if __name__ == "__main__":
    import sys
    for p in sys.argv[1:]:
        m = load_head(p)
        n = sum(q.numel() for q in m.parameters())
        print(f"{p}: {type(m).__name__} {n/1e6:.2f}M parameters")
