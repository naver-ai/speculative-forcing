# Adopted from https://github.com/guandeh17/Self-Forcing
# SPDX-License-Identifier: Apache-2.0
from typing import List, Optional
import torch
import os
import time
import numpy as np
from wan.modules.causal_model import SF_SPARSE


# rel-in-dump (compute rel target at dump time; avoids storing raw s0..s3) ----
# faithful port of common.py pool/smooth/rel_for_chunk (CAP=SS=ST=1.0, DIM chan-L2, 2x2 pool).
def _sf_pool(x):                                  # x: [F,16,H,W] np -> [F,30,52]
    Fr = x.shape[0]; m = np.sqrt((x.astype(np.float32) ** 2).sum(1))
    return m.reshape(Fr, m.shape[1] // 2, 2, m.shape[2] // 2, 2).mean((2, 4))
def _sf_rel(steps, final):                        # steps:{0..N-2}->[F,16,H,W]np, final -> [T,N-1]f16
    # Column count follows the step list, so an 8-step arm dumps 7 rungs, not a hardcoded 3.
    # Denominator: chunk-global median ||x0_f|| over the chunk's tokens.
    ref = float(np.median(_sf_pool(final)))
    return np.stack([np.clip(_sf_smooth(_sf_pool(steps[k] - final) / (ref + 1e-6)), 0, 1.0).reshape(-1)
                     for k in sorted(steps)], 1).astype("float16")

# graded cascade helpers (ported from Self-Forcing) ----
# SF_CASCADE is derived below, once the router switches are known.
SF_C_LAYER = int(os.environ.get("SF_CASCADE_LAYER", "29"))   # paper: final transformer block (Wan2.1-1.3B has 30)
SF_C_THR = [float(x) for x in "0.44,0.49,0.55".split(",")]
SF_C_SIG = float("1.0")
SF_C_SIGT = float("1.0")
SF_TIERS = []

# universal per-step head (SF_UNIV_CKPT=path): ONE single-output head g(h@step) ->
# rel-hat("commit now" error). Applied at EVERY decision point with the CURRENT step's fresh
# hidden: after step k, active tokens with pred <= eps freeze at tier k+1. No 3-output stale
# prediction, no first-chunk special case (combine with SF_ROUTE_CHUNK0). Frozen rows' hidden
# is backfilled with their last-active capture so the conv input stays in-distribution.

# ---- Reproducible refinement noise.
# The randn_like that feeds add_noise inside the denoising loop draws from the global RNG
# stream, and routing decides how many times it is called (a token that stops early skips
# a rung), so two runs that route differently see different noise. With SF_DET_NOISE=1 the
# noise is keyed only by (prompt index, chunk start frame, step): independent of routing and
# identical on any machine. Unset, the stock global-RNG behaviour applies.
_SF_DET_NOISE = os.environ.get("SF_DET_NOISE")
_SF_DET_SEED = int(os.environ.get("SF_DET_SEED", "20260828"))

def _sf_randn_like(x, chunk_start=0, step_i=0):
    if not _SF_DET_NOISE:
        return torch.randn_like(x)
    pid = int(os.environ.get("SF_PROMPT_IDX", "0"))
    # str.hash varies per process (PYTHONHASHSEED), so mix integers only.
    k = (((_SF_DET_SEED * 1000003 + pid) * 10007 + int(chunk_start)) * 1009 + int(step_i)) % (2**62)
    g = torch.Generator(device=x.device); g.manual_seed(k)
    return torch.randn(x.shape, generator=g, device=x.device, dtype=x.dtype)

SF_UNIV_CKPT = os.environ.get("SF_UNIV_CKPT")
_SF_UNIV_HEAD = None
def _sf_univ_head(dev):
    """Load the released verifier head (sf/heads.py holds the architectures)."""
    global _SF_UNIV_HEAD
    if _SF_UNIV_HEAD is None:
        import sys as _sys
        _sys.path.insert(0, os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "sf"))
        import heads as _H
        ck = torch.load(SF_UNIV_CKPT, map_location="cpu")
        m = _H.build_head(ck.get("arch", "conv3d"), D=ck.get("D", 1536), nout=ck.get("nout", 1))
        m.load_state_dict(ck["state_dict"]); m.eval()
        _SF_UNIV_HEAD = m.to(dev)
    return _SF_UNIV_HEAD

_SF_GK = {}
def _sf_gauss_gpu(p, sig):
    """[F,th,tw] torch gaussian per frame, scipy-'reflect'(=symmetric) parity, on-GPU."""
    r = int(4.0 * sig + 0.5)
    key = (sig, p.device)
    if key not in _SF_GK:
        x = torch.arange(-r, r + 1, dtype=torch.float32, device=p.device)
        k = torch.exp(-0.5 * (x / sig) ** 2); _SF_GK[key] = (k / k.sum())
    k = _SF_GK[key]
    def pad_sym(t, d):
        return torch.cat([t.narrow(d, 0, r).flip(d), t,
                          t.narrow(d, t.shape[d] - r, r).flip(d)], d)
    q = pad_sym(p, 1)
    q = torch.nn.functional.conv2d(q.unsqueeze(1), k.view(1, 1, -1, 1)).squeeze(1)
    q = pad_sym(q, 2)
    q = torch.nn.functional.conv2d(q.unsqueeze(1), k.view(1, 1, 1, -1)).squeeze(1)
    return q

def _sf_smooth_gpu(p):
    """torch [F,th,tw] parity twin of _sf_smooth (spatial SF_C_SIG + temporal SF_C_SIGT)."""
    F_ = p.shape[0]
    if SF_C_SIG > 0:
        p = _sf_gauss_gpu(p, SF_C_SIG)
    if SF_C_SIGT > 0 and F_ > 1:
        w = torch.exp(-0.5 * (torch.arange(F_, dtype=torch.float32, device=p.device) / SF_C_SIGT) ** 2)
        M = torch.zeros(F_, F_, device=p.device)
        for t in range(F_):
            ww = w[:F_ - t]; M[t, t:] = ww / ww.sum()
        p = torch.einsum("ts,shw->thw", M, p)
    return p


def _sf_relproxy_gpu(diff, ref, F, th, tw, mask=None):
    """TF-rel proxy. diff/ref [F,C,H,W] torch -> [F,th,tw] in [0,1]: pool(||diff||)/median(pool(||ref||)), smoothed.
    mask [F,th,tw] bool: normalized smoothing over active tokens only, so frozen tokens (update = 0) do not leak in."""
    def _p(z):
        m = torch.sqrt((z.float() ** 2).sum(1))
        return m[:, :th * 2, :tw * 2].reshape(F, th, 2, tw, 2).mean((2, 4))
    v = _p(diff) / (_p(ref).median() + 1e-6)
    if mask is None:
        return _sf_smooth_gpu(v).clamp(0, 1)
    w = mask.float()
    return (_sf_smooth_gpu(v * w) / (_sf_smooth_gpu(w) + 1e-6)).clamp(0, 1)

def _sf_univ_pred(h_full, F, th, tw, as_numpy=True, h0=None):
    """h_full [B,T,D] torch -> smoothed rel-hat [F,th,tw]; GPU-resident head+smoothing,
    single tiny sync at the end (numpy out for the existing need pipeline).
    h0: the chunk's step-0 hidden. Heads that take a reference frame see both h(k) and h(0);
    without that anchor ("how far from the start are we") the later rungs predict poorly."""
    head = _sf_univ_head(h_full.device)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        _a = h_full[:1].float()
        p = (head(_a, F, h0[:1].float()) if (h0 is not None and getattr(head, "n0", None) is not None)
             else head(_a, F)).reshape(F, th, tw).float().clamp(0, 1)
        p = _sf_smooth_gpu(p)
    return p.cpu().numpy() if as_numpy else p


class _SFGraphMgr:
    BUCKETS = (768, 1560, 3120, 4680)
    MAXROWS = int("999999")   # hybrid: graph only small-row fwds
    def __init__(self):
        self.g = {}
        self.pool = None
    def reset(self):
        self.g = {}; self.pool = None
    def _bucket(self, n):
        for b in self.BUCKETS:
            if n <= b: return b
        return None
    def run(self, pipe, noisy, cond, ts, cs, idx, fq, lend, L_full, kvsize):
        if lend != kvsize: return None                       # pre-steady-state -> eager
        n = idx.numel()
        if n > self.MAXROWS: return None                    # large rows: padding tax > dispatch saving
        b = self._bucket(n)
        if b is None: return None
        ent = self.g.get(b)
        dev = noisy.device
        if ent is None:
            print(f"[CG] capture bucket={b} rows={n} lend={lend} kvsize={kvsize}", flush=True)
            st = {"noisy": torch.empty_like(noisy), "ts": torch.empty_like(ts),
                  "idx": torch.empty(b, dtype=idx.dtype, device=dev),
                  "fq": torch.empty((1, b) + fq.shape[2:], dtype=fq.dtype, device=dev)}
            st["slots"] = torch.empty(b, dtype=idx.dtype, device=dev)
            self._fill(st, noisy, ts, idx, fq, lend, L_full, n, b)
            SF_SPARSE["idx"] = st["idx"]
            SF_SPARSE["ctx"] = {"fq": st["fq"], "lend": lend, "slots": st["slots"]}
            SF_SPARSE["ctx_ext"] = True
            SF_SPARSE["route_capture"] = True; SF_SPARSE["route_hidden"] = None
            # warmup ON A SIDE STREAM (torch.cuda.graphs requirement: lazy cuBLAS/cuDNN
            # workspace init must not be bound to the default/capture stream)
            _ws = torch.cuda.Stream()
            _ws.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(_ws):
                for _ in range(2):
                    _ = pipe.generator(noisy_image_or_video=st["noisy"], conditional_dict=cond,
                                       timestep=st["ts"], kv_cache=pipe.kv_cache1,
                                       crossattn_cache=pipe.crossattn_cache, current_start=cs)
                    SF_SPARSE["route_hidden"] = None
            torch.cuda.current_stream().wait_stream(_ws)
            torch.cuda.synchronize()
            gr = torch.cuda.CUDAGraph()
            with torch.cuda.graph(gr):                      # private pool per bucket: pool sharing
                                                            # across independently-replayed graphs aliases
                                                            # and segfaults at cudaGraphLaunch
                _fl, _x0 = pipe.generator(noisy_image_or_video=st["noisy"], conditional_dict=cond,
                                          timestep=st["ts"], kv_cache=pipe.kv_cache1,
                                          crossattn_cache=pipe.crossattn_cache, current_start=cs)
            ent = {"graph": gr, "st": st, "x0": _x0, "rh": SF_SPARSE.get("route_hidden")}
            SF_SPARSE["idx"] = None; SF_SPARSE.pop("ctx", None); SF_SPARSE.pop("ctx_ext", None)
            SF_SPARSE["route_capture"] = False; SF_SPARSE["route_hidden"] = None
            self.g[b] = ent
            print(f"[CG] captured bucket={b}; first replay", flush=True)
            gr.replay()                                       # execute THIS iteration's work
            return ent["x0"], ent["rh"]
        st = ent["st"]
        self._fill(st, noisy, ts, idx, fq, lend, L_full, n, b)
        ent["graph"].replay()
        return ent["x0"], ent["rh"]
    @staticmethod
    def _fill(st, noisy, ts, idx, fq, lend, L_full, n, b):
        st["noisy"].copy_(noisy); st["ts"].copy_(ts)
        st["idx"][:n].copy_(idx)
        if b > n: st["idx"][n:] = idx[-1]
        st["fq"][:, :n].copy_(fq)
        if b > n: st["fq"][:, n:] = st["fq"][:, n - 1:n]
        st["slots"].copy_((lend - L_full) + st["idx"])

# A/B variant: copy tokens DO join a dense clean pass (1 forward each) -> exact history KV from the
# held x0 at the true position, no clean-KV transplant approximation. Trades back ~copy_frac forwards.

# max{a : P(hold-err(a) >= eps) <= delta_router(eps)} — the SAME miss budget the step router
# realizes for computed tokens (measured: delta=.150@eps.2 -> a*=4, .102@eps.3 -> a*=7).
# No free constants: gamma, a*, eps all trace to the one tolerance + train-side statistics.
# Selection still budget-capped (BETA as a per-chunk cost ceiling) with age+hash ordering.

# ---- hybrid (user proposal): ENTRY stays observation (gamma gate), EXIT/continuation judged by
# the head ONLY — no K-limit, no ring ban, no refresh. A column stays copied while the clean-pass
# judge predicts hold-error <= tau. Deployed ablation of "release what the head says" with the
# measured caveat that held columns' judge input carries no counterfactual motion evidence.


_SF_RESCUE_HEADS = {}


def _sf_masked_smooth(val, mask):
    """dense-equivalent smoothing on a partially-valid map: smooth(v*m)/smooth(m).
    val,mask: [F,30,52] float. Matches _sf_smooth's sigma (spatial+temporal)."""
    num = _sf_smooth(val * mask); den = _sf_smooth(mask)
    return num / np.maximum(den, 1e-6)


def _sf_ring(val, mask):
    """masked 3x3-minus-center neighborhood average, per frame (calib_prog.ring_avg-identical).
    Returns (ring_value, valid) — valid where >=1 masked neighbor exists."""
    from scipy.ndimage import convolve
    v = val * mask; k = np.ones((3, 3), np.float32); k[1, 1] = 0
    num = np.stack([convolve(v[i], k, mode="constant") for i in range(v.shape[0])])
    den = np.stack([convolve(mask[i], k, mode="constant") for i in range(v.shape[0])])
    return num / np.maximum(den, 1e-6), den > 0


# LEARNED routing head: predicts per-token SMOOTHED rel_k=(rel1,rel2,rel3) from the
# route-layer (SF_C_LAYER) step-0 hidden [T,1536]; tier = 1 + #{k: rel_k > SF_HEAD_EPS} in {1..N}.
SF_HEAD_EPS = float(os.environ["SF_HEAD_EPS"]) if os.environ.get("SF_UNIV_CKPT") else float(os.environ.get("SF_HEAD_EPS", "0.25"))  # required with a head: no silent tolerance
STRAGGLER_FLOOR = 0.10      # see the re-decision site below
_SF_HEAD_META = {}                                              # {"zoo":bool,"arch":str,"nout":int,"input":str,"D":int}

# ---- TRAINING-FREE routing (Ours_TF): no head, no attention readout. Measured instead of
# predicted, with the same stopping rule as the learned head.
# SF_TF_REL=1: training-free router with the HEAD's rule — stop at the first rung whose rel <= eps — where rel is
# observed instead of predicted: step 0 = change from the previous chunk's final x0; rung k = size of the last
# update ||x0(k) - x0(k-1)||. Same channel-L2 2x2 pooling, chunk-median denominator and smoothing as _sf_rel.
SF_TFREL = os.environ.get("SF_TF_REL")

# Adaptive step routing runs whenever a router is configured: the learned verifier
# (SF_UNIV_CKPT), the training-free signal (SF_TF_REL) or a forced uniform tier
# (SF_FORCE_TIER). With none of them set the engine takes the plain dense loop -- that is
# the mode the training dump uses (dense rollouts whose per-rung hidden states and rel
# labels become the head's training pairs; see sf/dump_pairs.sh).
SF_CASCADE = bool(SF_UNIV_CKPT or SF_TFREL or os.environ.get("SF_FORCE_TIER"))
SF_TFREL_EPS = float(os.environ.get("SF_TF_REL_EPS", os.environ.get("SF_HEAD_EPS", "0.25")))
# Step 0 measures change from the previous chunk (motion included), ~2x the scale of the within-chunk rel,
# so it takes its own fixed threshold. Default = SF_TF_REL_EPS.
SF_TFREL_EPS0 = (float(os.environ["SF_TF_REL_EPS0"]) if SF_TFREL else SF_TFREL_EPS)  # required: no silent default
if SF_TFREL: print(f"[TFREL_BUILD] file={__file__} eps={SF_TFREL_EPS} eps0={SF_TFREL_EPS0}", flush=True)


def _sf_tf_tok(z, th, tw):
    """[F,C,H,W] -> [F*th*tw, C*4] 2x2-patchified tokens (matches the `need` grid order)."""
    F_, C, H, W = z.shape
    return (z[:, :, :th * 2, :tw * 2]
            .reshape(F_, C, th, 2, tw, 2).permute(0, 2, 4, 1, 3, 5).reshape(-1, C * 4))


def _sf_red_bank(x0, bank, F, th, tw, blk=512):
    """Redundancy as the paper defines it: distance from each draft token to the most similar
    clean token in the history bank, searched over ALL spatial positions, not just its own.

        s_red(i) = min_{h in H} || x0_1(i) - h ||_2 / median_h ||h||

    `bank` is a list of clean [F,C,H,W] chunk outputs (the attention window, chunk 0 included
    as the sink). The normalisation keeps the threshold on the same scale as the stability
    signal, which is a relative quantity; the paper writes both as plain L2 norms.
    Returns a smoothed, clipped [F,th,tw] map.
    """
    a = _sf_tf_tok(x0.float(), th, tw)                                   # [T, C*4]
    b = torch.cat([_sf_tf_tok(z.float().to(a.device), th, tw) for z in bank], 0)   # [B, C*4]
    an = (a * a).sum(1)
    bn = (b * b).sum(1)
    ref = b.norm(dim=1).median() + 1e-6
    out = torch.empty(a.shape[0], device=a.device, dtype=a.dtype)
    for i in range(0, a.shape[0], blk):                                  # block the [T,B] matrix
        d = an[i:i + blk, None] + bn[None, :] - 2.0 * (a[i:i + blk] @ b.T)
        out[i:i + blk] = d.clamp_min(0).amin(1).sqrt()
    return _sf_smooth_gpu((out / ref).reshape(F, th, tw)).clamp(0, 1)


def _sf_smooth(sm):
    from scipy.ndimage import gaussian_filter
    F = sm.shape[0]
    if SF_C_SIG > 0:
        sm = np.stack([gaussian_filter(sm[i], SF_C_SIG) for i in range(F)])
    if SF_C_SIGT > 0 and F > 1:
        w = np.exp(-0.5 * (np.arange(F) / SF_C_SIGT) ** 2)
        out = np.empty_like(sm)
        for t in range(F):
            ww = w[:F - t]; ww = ww / ww.sum()
            out[t] = np.tensordot(ww, sm[t:], axes=(0, 0))
        sm = out
    return sm


def _sf_need(mass, N, F, th, tw, start=None):
    """Per-token min step-count in {1..N} from self_mass + nested thresholds (+3D smoothing)."""
    need = np.full((F, th, tw), N, dtype=np.uint8)
    if mass is None or mass.size != F * th * tw:
        return need                                  # chunk 0 / no signal -> all N-step
    from scipy.ndimage import gaussian_filter
    sm = mass.reshape(F, th, tw).astype(np.float32)
    if SF_C_SIG > 0:
        sm = np.stack([gaussian_filter(sm[i], SF_C_SIG) for i in range(F)])
    if SF_C_SIGT > 0 and F > 1:                      # forward-only t smoothing (mask anticipates)
        w = np.exp(-0.5 * (np.arange(F) / SF_C_SIGT) ** 2)
        out = np.empty_like(sm)
        for t in range(F):
            ww = w[:F - t]; ww = ww / ww.sum()
            out[t] = np.tensordot(ww, sm[t:], axes=(0, 0))
        sm = out
    # controls tier fractions, content-robust). else fixed absolute SF_C_THR.
    remain = np.ones((F, th, tw), dtype=bool)
    thr = SF_C_THR
    for k in range(N - 1):
        d = remain & (sm < thr[min(k, len(thr) - 1)])
        need[d] = k + 1
        remain = remain & ~d
    return need


from utils.wan_wrapper import WanDiffusionWrapper, WanTextEncoder, WanVAEWrapper

from utils.memory import gpu, get_cuda_free_memory_gb, DynamicSwapInstaller, move_model_to_device_with_memory_preservation, log_gpu_memory
from utils.debug_option import DEBUG
import torch.distributed as dist

class CausalInferencePipeline(torch.nn.Module):
    def __init__(
            self,
            args,
            device,
            generator=None,
            text_encoder=None,
            vae=None
    ):
        super().__init__()
        # Step 1: Initialize all models
        if DEBUG:
            print(f"args.model_kwargs: {args.model_kwargs}")
        self.generator = WanDiffusionWrapper(
            **getattr(args, "model_kwargs", {}), is_causal=True) if generator is None else generator
        self.text_encoder = WanTextEncoder() if text_encoder is None else text_encoder
        self.vae = WanVAEWrapper() if vae is None else vae

        # Step 2: Initialize all causal hyperparmeters
        self.scheduler = self.generator.get_scheduler()
        self.denoising_step_list = torch.tensor(
            args.denoising_step_list, dtype=torch.long)
        if args.warp_denoising_step:
            timesteps = torch.cat((self.scheduler.timesteps.cpu(), torch.tensor([0], dtype=torch.float32)))
            self.denoising_step_list = timesteps[1000 - self.denoising_step_list]

        # hard code for Wan2.1-T2V-1.3B
        self.num_transformer_blocks = 30
        _hw = os.environ.get("SF_LATENT_HW")
        if _hw:
            _lh, _lw = [int(x) for x in _hw.split(",")]
            self.frame_seq_length = (_lh // 2) * (_lw // 2)
        else:
            self.frame_seq_length = 1560

        self.kv_cache1 = None
        self.args = args
        self.num_frame_per_block = getattr(args, "num_frame_per_block", 1)
        self.local_attn_size = args.model_kwargs.local_attn_size

        # Normalize to list if sequence-like (e.g., OmegaConf ListConfig)

        if not dist.is_initialized() or dist.get_rank() == 0:
            print(f"KV inference with {self.num_frame_per_block} frames per block")

        if self.num_frame_per_block > 1:
            self.generator.model.num_frame_per_block = self.num_frame_per_block

    def inference(
        self,
        noise: torch.Tensor,
        text_prompts: List[str],
        return_latents: bool = False,
        profile: bool = False,
        low_memory: bool = False,
    ) -> torch.Tensor:
        """
        Perform inference on the given noise and text prompts.
        Inputs:
            noise (torch.Tensor): The input noise tensor of shape
                (batch_size, num_output_frames, num_channels, height, width).
            text_prompts (List[str]): The list of text prompts.
            return_latents (bool): Whether to return the latents.
        Outputs:
            video (torch.Tensor): The generated video tensor of shape
                (batch_size, num_output_frames, num_channels, height, width).
                It is normalized to be in the range [0, 1].
        """
        batch_size, num_output_frames, num_channels, height, width = noise.shape
        assert num_output_frames % self.num_frame_per_block == 0
        num_blocks = num_output_frames // self.num_frame_per_block

        conditional_dict = self.text_encoder(
            text_prompts=text_prompts
        )

        if low_memory:
            gpu_memory_preservation = get_cuda_free_memory_gb(gpu) + 5
            move_model_to_device_with_memory_preservation(self.text_encoder, target_device=gpu, preserved_memory_gb=gpu_memory_preservation)

        # Decide the device for output based on low_memory (CPU for low-memory mode; otherwise GPU)
        output_device = torch.device('cpu') if low_memory else noise.device
        output = torch.zeros(
            [batch_size, num_output_frames, num_channels, height, width],
            device=output_device,
            dtype=noise.dtype
        )

        # Set up profiling if requested
        if profile:
            init_start = torch.cuda.Event(enable_timing=True)
            init_end = torch.cuda.Event(enable_timing=True)
            diffusion_start = torch.cuda.Event(enable_timing=True)
            diffusion_end = torch.cuda.Event(enable_timing=True)
            vae_start = torch.cuda.Event(enable_timing=True)
            vae_end = torch.cuda.Event(enable_timing=True)
            block_times = []
            block_start = torch.cuda.Event(enable_timing=True)
            block_end = torch.cuda.Event(enable_timing=True)
            init_start.record()

        # Step 1: Initialize KV cache to all zeros
        local_attn_cfg = getattr(self.args.model_kwargs, "local_attn_size", -1)
        kv_policy = ""
        if local_attn_cfg != -1:
            # local attention
            kv_cache_size = local_attn_cfg * self.frame_seq_length
            kv_policy = f"int->local, size={local_attn_cfg}"
        else:
            # global attention
            kv_cache_size = num_output_frames * self.frame_seq_length
            kv_policy = "global (-1)"
        print(f"kv_cache_size: {kv_cache_size} (policy: {kv_policy}, frame_seq_length: {self.frame_seq_length}, num_output_frames: {num_output_frames})")

        self._initialize_kv_cache(
            batch_size=batch_size,
            dtype=noise.dtype,
            device=noise.device,
            kv_cache_size_override=kv_cache_size
        )
        self._initialize_crossattn_cache(
            batch_size=batch_size,
            dtype=noise.dtype,
            device=noise.device
        )
        current_start_frame = 0
        # per video, so captured addresses would go stale)
        if hasattr(self, "_sfgm"): self._sfgm.reset()
        self._sf_steady = False
        self._sf_tfrel_prev = None; self._sf_tfrel_bank = None   # TF routing history, reset per video
        self._sfc = {"x1": None, "x2": None, "streak": None, "banned": None,
                     "preclean": None, "prevhid": None,
                     # L29-probe experiment: per-row pre-L29 hidden caches.
                     # l29act = from the last step-0 forward where the row was ACTIVE (fossilizes
                     # over long holds); l29cln = from the previous chunk's dense clean pass
                     # (computationally fresh, content = held x0).
                     "l29act": None, "l29cln": None,
                     # (slots 1/2 of the step-k input); freshest first.
                     "chid_hist": [], "hs0_hist": []}
        self._sf_cp_now = None; self._sf_aidx_now = None; self._sf_cphw_now = None
        # SF_MERGE_CS: deferred clean pass — (final x0 of chunk c, its start frame); flushed into
        # the NEXT chunk's step-0 as one block-causal 2-chunk forward. Reset per video.
        self._sf_pend_clean = None
        self.generator.model.local_attn_size = self.local_attn_size
        print(f"[inference] local_attn_size set on model: {self.generator.model.local_attn_size}")
        self._set_all_modules_max_attention_size(self.local_attn_size)

        if profile:
            init_end.record()
            torch.cuda.synchronize()
            diffusion_start.record()

        # Step 2: Temporal denoising loop
        all_num_frames = [self.num_frame_per_block] * num_blocks
        import time as _sf_time
        torch.cuda.synchronize(); _sf_dit_t0 = _sf_time.time()
        for current_num_frames in all_num_frames:
            if profile:
                block_start.record()

            noisy_input = noise[
                :, current_start_frame:current_start_frame + current_num_frames]

            cs = current_start_frame * self.frame_seq_length
            # Step 2.1: Spatial denoising loop
            # chunk 0 has no history -> everything is novel (all N-step) and its refinement must
            # write the KV cache progressively to match the true N-step baseline, so run the FIRST
            # block with the plain dense loop. Cascade only kicks in for chunk>0.
            _sf_rc0 = True                                     # the router handles chunk 0 too (no forced dense)
            if SF_CASCADE and current_num_frames == self.num_frame_per_block \
                    and (current_start_frame > 0 or _sf_rc0):
                # ---- Graded multi-step cascade: step0 full + route, then refine only active ----
                N = len(self.denoising_step_list)
                F = current_num_frames; th = height // 2; tw = width // 2
                SF_SPARSE["route_layer"] = SF_C_LAYER
                need = None; x0 = None
                for index, current_timestep in enumerate(self.denoising_step_list):
                    timestep = torch.ones([batch_size, F], device=noise.device, dtype=torch.int64) * current_timestep
                    if index == 0:
                        SF_SPARSE["idx"] = None; SF_SPARSE["mass"] = None
                        SF_SPARSE["capture_mass"] = True
                        # HEAD-ONLY: capture the route-layer (L=SF_C_LAYER) step-0 hidden [T,D]
                        # during this dense forward; saved to SF_HID_DUMP/hid_f{start}.npy, token-aligned
                        # to need_f{start}.npy. Inert unless SF_HID_DUMP set.
                        _hd = os.environ.get("SF_HID_DUMP")
                        if _hd or SF_UNIV_CKPT:
                            SF_SPARSE["route_capture"] = True; SF_SPARSE["route_hidden"] = None
                        _mcs_csb = 0
                        if (getattr(self, "_sf_pend_clean", None) is not None
                                and SF_SPARSE["idx"] is None):
                            # ---- SF_MERGE_CS: one block-causal forward = clean(c) + step-0(c+1).
                            # Frames [c @context_noise, c+1 @t0]; per-frame timestep is native to
                            # the model. Chunk c rewrites its KV slots with clean values, c+1
                            # appends; attention split at csb keeps c blind to c+1 (causal_model).
                            _px, _pstart = self._sf_pend_clean
                            self._sf_pend_clean = None
                            _mF = _px.shape[1]
                            _mcs_csb = _mF * self.frame_seq_length
                            SF_SPARSE["csb"] = _mcs_csb
                            SF_SPARSE["capture_mass"] = False
                            _min = torch.cat([_px.to(noisy_input.dtype), noisy_input], 1)
                            _mts = torch.cat([torch.ones([batch_size, _mF], device=noise.device,
                                                         dtype=torch.int64) * self.args.context_noise,
                                              timestep], 1)
                            _, _x0m = self.generator(
                                noisy_image_or_video=_min, conditional_dict=conditional_dict,
                                timestep=_mts, kv_cache=self.kv_cache1,
                                crossattn_cache=self.crossattn_cache,
                                current_start=_pstart * self.frame_seq_length)
                            x0 = _x0m[:, _mF:]
                            SF_SPARSE.pop("csb", None)
                        else:
                            _, x0 = self.generator(
                                noisy_image_or_video=noisy_input, conditional_dict=conditional_dict,
                                timestep=timestep, kv_cache=self.kv_cache1,
                                crossattn_cache=self.crossattn_cache, current_start=cs)
                        SF_SPARSE["idx"] = None
                        SF_SPARSE["capture_mass"] = False
                        _rh = None
                        if _hd or SF_UNIV_CKPT:
                            SF_SPARSE["route_capture"] = False
                            _rh = SF_SPARSE.pop("route_hidden", None)
                            if _rh is not None and _mcs_csb:
                                _rh = _rh[:, _mcs_csb:]     # merged fwd: keep only c+1's step-0 rows
                        if _hd and _rh is not None and not (dist.is_initialized() and dist.get_rank() != 0):
                            os.makedirs(_hd, exist_ok=True)
                            np.save(os.path.join(_hd, f"hid_f{current_start_frame:04d}.npy"),
                                    _rh[0].float().cpu().numpy().astype("float16"))
                        if SF_UNIV_CKPT and _rh is not None:
                            # universal per-step routing, decision 1: freeze pred<=eps at tier 1
                            # GPU-resident need (need_t): loop decisions stay on-device; numpy `need`
                            # materialized once here (logging) and once at chunk end (TIERSU).
                            self._sf_univ_h = _rh.detach().clone()          # running hidden (backfilled)
                            self._sf_univ_h0 = _rh.detach().clone()        # h(0): the rung anchor, fixed from here on
                            _p1t = _sf_univ_pred(_rh, F, th, tw, as_numpy=False, h0=self._sf_univ_h0)
                            self._sf_need_t = torch.full((F, th, tw), N, dtype=torch.uint8,
                                                         device=_rh.device)
                            self._sf_need_t[_p1t <= SF_HEAD_EPS] = 1
                            need = self._sf_need_t.cpu().numpy()
                        elif SF_TFREL:
                            # TF-rel step 0: observed rel = change from the previous chunk's final x0 at the same
                            # position. Chunk 0 has no history -> dense, same as the other TF paths.
                            self._sf_need_t = torch.full((F, th, tw), N, dtype=torch.uint8, device=x0.device)
                            if os.environ.get("SF_TF_RED_BANK") and getattr(self, "_sf_tfrel_bank", None):
                                # paper definition: nearest clean token in the history bank
                                _p0 = _sf_red_bank(x0[0], self._sf_tfrel_bank, F, th, tw)
                                self._sf_need_t[_p0 <= SF_TFREL_EPS0] = 1
                            elif self._sf_tfrel_prev is not None:
                                _p0 = _sf_relproxy_gpu(x0[0] - self._sf_tfrel_prev[0].to(x0.dtype),
                                                       self._sf_tfrel_prev[0], F, th, tw)
                                self._sf_need_t[_p0 <= SF_TFREL_EPS0] = 1
                            need = self._sf_need_t.cpu().numpy()
                        else:
                            # no verifier configured: fall back to the attention-mass signal
                            need = _sf_need(SF_SPARSE["mass"], N, F, th, tw,
                                            start=current_start_frame)   # [F, th, tw]
                        _ft = os.environ.get("SF_FORCE_TIER")
                        if _ft:                          # true uniform-K incl chunk 0 (no signal needed)
                            need = np.full((F, th, tw), int(_ft), dtype=np.uint8)
                    else:
                        if (SF_UNIV_CKPT or SF_TFREL) \
                                and getattr(self, "_sf_need_t", None) is not None:
                            active = (self._sf_need_t > index)               # GPU-resident need
                        else:
                            active = torch.from_numpy(need > index).to(noise.device)  # [F, th, tw]
                        if not active.any():
                            break
                        noisy_input = self.scheduler.add_noise(
                            x0.flatten(0, 1), _sf_randn_like(x0.flatten(0, 1), current_start_frame, index),
                            current_timestep * torch.ones([batch_size * F], device=noise.device, dtype=torch.long)
                        ).unflatten(0, x0.shape[:2])
                        # sparse refinement: only the tokens that still need this rung are recomputed
                        _idx0 = active.reshape(-1).nonzero(as_tuple=True)[0]
                        SF_SPARSE["idx"] = _idx0
                        _hs = os.environ.get("SF_HID_STEPS") and os.environ.get("SF_HID_DUMP")
                        _rc = bool(_hs) or bool(None and index < N - 1) \
                            or bool(SF_UNIV_CKPT and index < N - 1)
                        if _rc:
                            SF_SPARSE["route_capture"] = True; SF_SPARSE["route_hidden"] = None
                        _, x0_new = self.generator(
                            noisy_image_or_video=noisy_input, conditional_dict=conditional_dict,
                            timestep=timestep, kv_cache=self.kv_cache1,
                            crossattn_cache=self.crossattn_cache, current_start=cs)
                        SF_SPARSE["idx"] = None
                        _rhs = None
                        if _rc:
                            SF_SPARSE["route_capture"] = False
                            _rhs = SF_SPARSE.pop("route_hidden", None)
                            if _hs and _rhs is not None and not (dist.is_initialized() and dist.get_rank() != 0):
                                _hd2 = os.environ.get("SF_HID_DUMP"); os.makedirs(_hd2, exist_ok=True)
                                np.save(os.path.join(_hd2, f"hid_s{index}_f{current_start_frame:04d}.npy"),
                                        _rhs[0].float().cpu().numpy().astype("float16"))
                        al = active.float().repeat_interleave(2, 1).repeat_interleave(2, 2)  # [F, H, W]
                        al = al.view(1, F, 1, height, width)
                        _x0_prev = x0
                        x0 = torch.where(al > 0.5, x0_new, x0)   # keep the frozen tokens as committed
                        # ---- SF_TF_REL rung k: observed rel = size of the update just made; freeze like the head ----
                        if SF_TFREL and index < N - 1 and getattr(self, "_sf_need_t", None) is not None:
                            _amr = (self._sf_need_t > index)
                            if bool(_amr.any()):
                                _dk = _sf_relproxy_gpu(x0[0] - _x0_prev[0], x0[0], F, th, tw, mask=_amr)
                                self._sf_need_t[_amr & (_dk <= SF_TFREL_EPS)] = index + 1
                        # ---- universal per-step head: fresh-hidden re-decision, freeze pred<=eps ----
                        if SF_UNIV_CKPT and index < N - 1 and _rhs is not None:
                            # Re-decision at this rung: refresh the still-active tokens' hidden
                            # states from the forward just made, re-score them, and commit at tier
                            # index+1 whatever now falls under eps.
                            #
                            # STRAGGLER_FLOOR: once fewer than this fraction of the chunk is still
                            # active, the re-decision is skipped and the remaining tokens simply
                            # finish the ladder. Freezing a thin scattered residue saves almost no
                            # compute (the rung runs for whoever is left), and those are exactly the
                            # tokens that are still changing. Measured on 128 prompts x 30 s at
                            # eps=0.24: dropping the floor costs 0.74 aesthetic / 0.42 imaging
                            # quality and saves 0.9 % of the step budget. The reported numbers
                            # include it.
                            _am_t = (self._sf_need_t > index).reshape(-1)
                            if float(_am_t.float().mean()) >= STRAGGLER_FLOOR:
                                self._sf_univ_h[0][_am_t] = _rhs[0][_am_t].to(self._sf_univ_h.dtype)
                                _pkt = _sf_univ_pred(self._sf_univ_h, F, th, tw, as_numpy=False,
                                                     h0=getattr(self, "_sf_univ_h0", None))
                                self._sf_need_t[(self._sf_need_t > index) & (_pkt <= SF_HEAD_EPS)] = index + 1
                denoised_pred = x0
                SF_TIERS.append([round(float((need == s).mean()), 3) for s in range(1, N + 1)])
                if not (dist.is_initialized() and dist.get_rank() != 0):
                    print(f"[TIERS] chunk@{current_start_frame} (tier fracs 1..{N}-step): {SF_TIERS[-1]}")
                SF_SPARSE["route_layer"] = -1
            else:
                _ao = os.environ.get("SF_ANALYZE_OUT")
                _an = _ao and (current_start_frame > 0 or os.environ.get("SF_DUMP_CHUNK0"))
                _ANLAYERS = ([int(x) for x in os.environ["SF_AN_LAYERS"].split(",")]
                             if os.environ.get("SF_AN_LAYERS") else [3, 6, 9, 12, 15, 18, 19, 20, 22, 24, 27])
                _x0_steps = {}; _mm_steps = {}                             # per denoising-step x0 + multi-layer mass
                # HEAD-ONLY: capture the route-layer step-0 FULL-forward hidden [T,D] for router
                # training. SF_HID_DUMP set -> enable route_capture at SF_HID_LAYER (default route layer)
                # only for the index-0 dense forward (idx is None), then dump hid_f{start}.npy aligned to
                # the oracle need_f{start}.npy (need.reshape(-1) <-> hidden token axis). Zero effect unset.
                _hd = os.environ.get("SF_HID_DUMP") and (current_start_frame > 0
                                                          or os.environ.get("SF_DUMP_CHUNK0"))
                _hidL = int(os.environ.get("SF_HID_LAYER", str(SF_C_LAYER)))
                _hid_all = bool(os.environ.get("SF_HID_ALLSTEPS"))          # capture hidden at steps 0,1,2
                _hid_arr = None; _hid_steps = {}
                if _hd:
                    SF_SPARSE["route_capture"] = True; SF_SPARSE["route_layer"] = _hidL
                    SF_SPARSE["route_hidden"] = None
                for index, current_timestep in enumerate(self.denoising_step_list):
                    # print(f"current_timestep: {current_timestep}")

                    # set current timestep
                    timestep = torch.ones(
                        [batch_size, current_num_frames],
                        device=noise.device,
                        dtype=torch.int64) * current_timestep

                    if _an and index < len(self.denoising_step_list) - 1:  # capture mass at decision steps 0,1,2
                        SF_SPARSE["capture_layers"] = _ANLAYERS; SF_SPARSE["mass_multi"] = {}
                    if index < len(self.denoising_step_list) - 1:
                        if index == 0 and getattr(self, "_sf_pend_clean", None) is not None:
                            # ---- SF_MERGE_CS (plain dense branch): clean(c) + step-0(c+1) in one
                            # block-causal forward; c's x0 slice is discarded (KV side effect only).
                            _px, _pstart = self._sf_pend_clean
                            self._sf_pend_clean = None
                            _mF = _px.shape[1]
                            SF_SPARSE["csb"] = _mF * self.frame_seq_length
                            _min = torch.cat([_px.to(noisy_input.dtype), noisy_input], 1)
                            _mts = torch.cat([torch.ones([batch_size, _mF], device=noise.device,
                                                         dtype=torch.int64) * self.args.context_noise,
                                              timestep], 1)
                            _, _dpm = self.generator(
                                noisy_image_or_video=_min, conditional_dict=conditional_dict,
                                timestep=_mts, kv_cache=self.kv_cache1,
                                crossattn_cache=self.crossattn_cache,
                                current_start=_pstart * self.frame_seq_length)
                            denoised_pred = _dpm[:, _mF:]
                            SF_SPARSE.pop("csb", None)
                        else:
                            _, denoised_pred = self.generator(
                                noisy_image_or_video=noisy_input,
                                conditional_dict=conditional_dict,
                                timestep=timestep,
                                kv_cache=self.kv_cache1,
                                crossattn_cache=self.crossattn_cache,
                                current_start=current_start_frame * self.frame_seq_length
                            )
                        if _an:
                            _x0_steps[index] = denoised_pred.clone()
                            _rh = SF_SPARSE.get("route_hidden")
                            if _rh is not None:
                                _ha = _rh[0].float().cpu().numpy().astype("float16")        # [T, D]
                                if index == 0: _hid_arr = _ha
                                if _hid_all: _hid_steps[index] = _ha
                            SF_SPARSE["route_hidden"] = None
                            if not _hid_all:                                # step-0 only: freeze capture
                                SF_SPARSE["route_capture"] = False
                        next_timestep = self.denoising_step_list[index + 1]
                        noisy_input = self.scheduler.add_noise(
                            denoised_pred.flatten(0, 1),
                            _sf_randn_like(denoised_pred.flatten(0, 1), current_start_frame, index),
                            next_timestep * torch.ones(
                                [batch_size * current_num_frames], device=noise.device, dtype=torch.long)
                        ).unflatten(0, denoised_pred.shape[:2])
                    else:
                        # for getting real output.
                        # SF_HID_ALLSTEPS: also capture the LAST step's route hidden. rel/DINO targets use
                        # the FINAL x0 as reference, so the DiT-feature target needs h_final to be symmetric.
                        if _hid_all and _hd:
                            SF_SPARSE["route_capture"] = True; SF_SPARSE["route_layer"] = _hidL
                            SF_SPARSE["route_hidden"] = None
                        _, denoised_pred = self.generator(
                            noisy_image_or_video=noisy_input,
                            conditional_dict=conditional_dict,
                            timestep=timestep,
                            kv_cache=self.kv_cache1,
                            crossattn_cache=self.crossattn_cache,
                            current_start=current_start_frame * self.frame_seq_length
                        )
                        if _hid_all and _hd:
                            SF_SPARSE["route_capture"] = False
                            _hl = SF_SPARSE.pop("route_hidden", None)
                            if _hl is not None:
                                _hid_steps[index] = _hl[0].float().cpu().numpy().astype("float16")
                # ---- analysis dump: x0 at every step (s0..s3) + self_mass at each decision step x layers ----
                if _an:
                    os.makedirs(_ao, exist_ok=True)
                    if os.environ.get("SF_REL_DUMP"):
                        # compute rel[T,3] in memory (the training target) and skip the raw s0..s3
                        # tensors: 100x less disk and no readback
                        _st = {i: _x0_steps[i][0].float().cpu().numpy() for i in _x0_steps}
                        _fin = denoised_pred[0].float().cpu().numpy()
                        np.save(os.path.join(_ao, f"rel_f{current_start_frame:04d}.npy"),
                                _sf_rel(_st, _fin))
                    else:
                        for _i, _x in _x0_steps.items():
                            np.save(os.path.join(_ao, f"s{_i}_{current_start_frame:04d}.npy"),
                                    _x[0].float().cpu().numpy().astype("float16"))       # [F,16,th*2,tw*2]
                        np.save(os.path.join(_ao, f"s{len(self.denoising_step_list)-1}_{current_start_frame:04d}.npy"),
                                denoised_pred[0].float().cpu().numpy().astype("float16"))  # final (4-step)
                    for _i, _mm in _mm_steps.items():
                        if _mm:
                            for _l, _v in _mm.items():
                                np.save(os.path.join(_ao, f"mass_s{_i}_L{_l}_{current_start_frame:04d}.npy"), _v.astype("float16"))
                # HEAD-ONLY: dump the step-0 route hidden [T,D] aligned to need_f{start}.npy
                if _hd and _hid_arr is not None and _ao:
                    os.makedirs(_ao, exist_ok=True)
                    np.save(os.path.join(_ao, f"hid_f{current_start_frame:04d}.npy"), _hid_arr)
                if _hid_all and _hid_steps and _ao:                       # per-step hidden (feature-Δ probe)
                    os.makedirs(_ao, exist_ok=True)
                    for _k, _ha in _hid_steps.items():
                        np.save(os.path.join(_ao, f"hid_s{_k}_f{current_start_frame:04d}.npy"), _ha)
            # Step 2.2: record the model's output
            output[:, current_start_frame:current_start_frame + current_num_frames] = denoised_pred.to(output.device)
            if SF_UNIV_CKPT or SF_TFREL:
                if getattr(self, "_sf_need_t", None) is not None:
                    need = self._sf_need_t.cpu().numpy()
                _lo5 = 1
                _fru = [round(float((need == s2).mean()), 3) for s2 in range(_lo5, N + 1)]
                if not (dist.is_initialized() and dist.get_rank() != 0):
                    print(f"[TIERSU] chunk@{current_start_frame} (final tier fracs {_lo5}..{N}-step): {_fru}")
                SF_TIERS.append(_fru)
                _mo_u = None
                if _mo_u and not (dist.is_initialized() and dist.get_rank() != 0):
                    # per-video subdir (multi-prompt runs: same start frames repeat per video)
                    if current_start_frame == 0:
                        self._sf_maskvid = getattr(self, "_sf_maskvid", -1) + 1
                    _mo_u = os.path.join(_mo_u, f"v{getattr(self, '_sf_maskvid', 0):03d}")
                    os.makedirs(_mo_u, exist_ok=True)
                    np.save(os.path.join(_mo_u, f"need_f{current_start_frame:04d}.npy"),
                            need.astype(np.uint8))
            if SF_TFREL:
                self._sf_tfrel_prev = denoised_pred.detach()  # TF reference for the next chunk
                if os.environ.get("SF_TF_RED_BANK"):
                    # clean tokens the current chunk can attend to: chunk 0 (the sink) plus the
                    # last `local_attn_size` latent frames, as whole chunks.
                    _bk = getattr(self, "_sf_tfrel_bank", None) or []
                    _keep = max(1, int(self.local_attn_size) // max(1, self.num_frame_per_block))
                    _new = denoised_pred[0].detach()
                    if not _bk:
                        self._sf_tfrel_bank = [_new]          # chunk 0 stays as the attention sink
                    else:
                        _win = (_bk[1:] + [_new])[-(_keep - 1):] if _keep > 1 else []
                        self._sf_tfrel_bank = [_bk[0]] + _win
            # ---- SF_MERGE_CS: defer this chunk's clean pass into the NEXT chunk's step-0
            # (one block-causal 2-chunk forward there). Narrow gate: cascade + learned-head
            # routing only, no copy, no clean-pass captures/probes, dense clean (idx None).
            # Last chunk: the clean KV has no consumer -> skip outright (one call saved). ----
            # route condition: the NEXT chunk's first forward must be a site that knows how to
            # flush the pending clean — cascade step-0 (head routing) or the plain dense loop's
            # index-0 (no probe/dump modes that assume single-chunk shapes).
            # Both flush sites only test `_sf_pend_clean` and are blind to how the chunk routed:
            # cascade step-0 handles chunk>0 (and chunk 0 under SF_ROUTE_CHUNK0), the plain dense
            # loop's index-0 handles the rest. So TF routing and SF_FORCE_TIER uniform qualify too,
            # not just a learned head — the old gate was narrower than the flush actually requires.
            # Only the probe/dump modes that assume single-chunk shapes stay excluded.
            # Routing source for this chunk. The merged clean+step-0 forward (below) is only
            # valid when the step-0 route hidden comes from the cascade path, i.e. a learned
            # head, the training-free signal, or a forced uniform tier. The attention-mass
            # fallback is excluded: the merged forward turns off the self-mass capture, which
            # would leave every token at tier N.
            _mass_route = (not SF_UNIV_CKPT and not SF_TFREL
                           and not os.environ.get("SF_FORCE_TIER"))
            _mcs_route = not _mass_route and not os.environ.get("SF_HID_DUMP")
            _mcs_ok = (batch_size == 1 and _mcs_route
                       and current_num_frames == self.num_frame_per_block
                       and SF_SPARSE["idx"] is None
                       and not os.environ.get("SF_HID_DUMP")
                       and not os.environ.get("SF_ANALYZE_OUT"))
            if _mcs_ok:
                # the clean pass is deferred into the next chunk's step-0 forward
                _x0clean = None
                if current_start_frame + current_num_frames < num_output_frames:
                    self._sf_pend_clean = (denoised_pred.detach(), current_start_frame)
            else:
                # Step 2.3: rerun with timestep zero to update the KV cache with clean context
                context_timestep = torch.ones_like(timestep) * self.args.context_noise
                _, _x0clean = self.generator(
                    noisy_image_or_video=denoised_pred,
                    conditional_dict=conditional_dict,
                    timestep=context_timestep,
                    kv_cache=self.kv_cache1,
                    crossattn_cache=self.crossattn_cache,
                    current_start=current_start_frame * self.frame_seq_length,
                )
            # copy positions is a free model-consistency probe ("does the model still agree this
            # region is static?"). Dump pooled |out - held| per column + copy mask + held-vs-truth
            # material (the K-limit forced re-observation supplies ground truth next chunk).
            del _x0clean
            self._sf_cp_now = None; self._sf_aidx_now = None; self._sf_cphw_now = None

            if profile:
                block_end.record()
                torch.cuda.synchronize()
                block_time = block_start.elapsed_time(block_end)
                block_times.append(block_time)

            # Step 2.4: update the start and end frame indices
            current_start_frame += current_num_frames

        torch.cuda.synchronize()
        _sf_dit_ms = (_sf_time.time() - _sf_dit_t0) * 1000
        print(f"Diffusion generation time: {_sf_dit_ms:.2f} ms (cascade={'on' if SF_CASCADE else 'off'})")

        if profile:
            # End diffusion timing and synchronize CUDA
            diffusion_end.record()
            torch.cuda.synchronize()
            diffusion_time = diffusion_start.elapsed_time(diffusion_end)
            init_time = init_start.elapsed_time(init_end)
            vae_start.record()

        # Step 3: Decode the output
        if getattr(self.args.model_kwargs, "use_infinite_attention", False):
            video = self.vae.decode_to_pixel_chunk(output.to(noise.device), use_cache=False)
        elif os.environ.get("SF_NO_DECODE"):
            # Throughput-only pass: skip the VAE decode. The DiT timer lives inside the
            # denoise loop, so the reported number is unchanged; only wall-clock drops, which
            # makes a sequential sweep over many prompts affordable. Returns a pixel-shaped
            # dummy (this pass does not write videos).
            _F = (output.shape[1] - 1) * 4 + 1
            video = torch.zeros(output.shape[0], _F, 3, 8, 8, device=noise.device, dtype=torch.float32)
            return (video, output) if return_latents else video
        else:
            video = self.vae.decode_to_pixel(output.to(noise.device), use_cache=False)
        video = (video * 0.5 + 0.5).clamp(0, 1)
        if profile:
            # End VAE timing and synchronize CUDA
            vae_end.record()
            torch.cuda.synchronize()
            vae_time = vae_start.elapsed_time(vae_end)
            total_time = init_time + diffusion_time + vae_time

            print("Profiling results:")
            print(f"  - Initialization/caching time: {init_time:.2f} ms ({100 * init_time / total_time:.2f}%)")
            print(f"  - Diffusion generation time: {diffusion_time:.2f} ms ({100 * diffusion_time / total_time:.2f}%)")
            for i, block_time in enumerate(block_times):
                print(f"    - Block {i} generation time: {block_time:.2f} ms ({100 * block_time / diffusion_time:.2f}% of diffusion)")
            print(f"  - VAE decoding time: {vae_time:.2f} ms ({100 * vae_time / total_time:.2f}%)")
            print(f"  - Total time: {total_time:.2f} ms")

        if return_latents:
            return video, output.to(noise.device)
        else:
            return video

    def _initialize_kv_cache(self, batch_size, dtype, device, kv_cache_size_override: int | None = None):
        """
        Initialize a Per-GPU KV cache for the Wan model.
        """
        kv_cache1 = []
        # Determine cache size
        if kv_cache_size_override is not None:
            kv_cache_size = kv_cache_size_override
        else:
            if self.local_attn_size != -1:
                # Local attention: cache only needs to store the window
                kv_cache_size = self.local_attn_size * self.frame_seq_length
            else:
                # Global attention: default cache for 21 frames (backward compatibility)
                kv_cache_size = 32760

        for _ in range(self.num_transformer_blocks):
            kv_cache1.append({
                "k": torch.zeros([batch_size, kv_cache_size, 12, 128], dtype=dtype, device=device),
                "v": torch.zeros([batch_size, kv_cache_size, 12, 128], dtype=dtype, device=device),
                "global_end_index": torch.tensor([0], dtype=torch.long, device=device),
                "local_end_index": torch.tensor([0], dtype=torch.long, device=device)
            })

        self.kv_cache1 = kv_cache1  # always store the clean cache

    def _initialize_crossattn_cache(self, batch_size, dtype, device):
        """
        Initialize a Per-GPU cross-attention cache for the Wan model.
        """
        crossattn_cache = []

        for _ in range(self.num_transformer_blocks):
            crossattn_cache.append({
                "k": torch.zeros([batch_size, 512, 12, 128], dtype=dtype, device=device),
                "v": torch.zeros([batch_size, 512, 12, 128], dtype=dtype, device=device),
                "is_init": False
            })
        self.crossattn_cache = crossattn_cache

    def _set_all_modules_max_attention_size(self, local_attn_size_value: int):
        """
        Set max_attention_size on all submodules that define it.
        If local_attn_size_value == -1, use the model's global default (32760 for Wan, 28160 for 5B).
        Otherwise, set to local_attn_size_value * frame_seq_length.
        """
        if local_attn_size_value == -1:
            target_size = 32760
            policy = "global"
        else:
            target_size = int(local_attn_size_value) * self.frame_seq_length
            policy = "local"

        updated_modules = []
        # Update root model if applicable
        if hasattr(self.generator.model, "max_attention_size"):
            try:
                prev = getattr(self.generator.model, "max_attention_size")
            except Exception:
                prev = None
            setattr(self.generator.model, "max_attention_size", target_size)
            updated_modules.append("<root_model>")

        # Update all child modules
        for name, module in self.generator.model.named_modules():
            if hasattr(module, "max_attention_size"):
                try:
                    prev = getattr(module, "max_attention_size")
                except Exception:
                    prev = None
                try:
                    setattr(module, "max_attention_size", target_size)
                    updated_modules.append(name if name else module.__class__.__name__)
                except Exception:
                    pass
