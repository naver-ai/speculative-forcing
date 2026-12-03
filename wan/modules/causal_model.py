# Adopted from https://github.com/guandeh17/Self-Forcing
# SPDX-License-Identifier: CC-BY-NC-SA-4.0
from wan.modules.attention import attention
from wan.modules.model import (
    WanRMSNorm,
    rope_apply,
    WanLayerNorm,
    WAN_CROSSATTENTION_CLASSES,
    rope_params,
    MLPProj,
    sinusoidal_embedding_1d
)
from torch.nn.attention.flex_attention import create_block_mask, flex_attention
from diffusers.configuration_utils import ConfigMixin, register_to_config
from torch.nn.attention.flex_attention import BlockMask
from diffusers.models.modeling_utils import ModelMixin
import torch.nn as nn
import torch
import math
import os
import torch.distributed as dist
from utils.memory import gpu, get_cuda_free_memory_gb, DynamicSwapInstaller, log_gpu_memory

from utils.debug_option import DEBUG


# wan 1.3B model has a weird channel / head configurations and require max-autotune to work with flexattention
# see https://github.com/pytorch/pytorch/issues/133254
# change to default for other models
flex_attention = torch.compile(
    flex_attention, dynamic=False, mode="max-autotune-no-cudagraphs")


# graded cascade: token-sparse refinement context (ported from Self-Forcing) =====
# When SF_SPARSE["idx"] is a LongTensor, the model forwards ONLY those tokens (queries),
# attending to the full step-0 KV cache. The step-0 dense forward optionally captures a
# per-token self_mass novelty map at SF_SPARSE["route_layer"] for adaptive step routing.
# hot-path env flags evaluated ONCE at import. nsys showed the gap after
# fused kernels was dominated by Python work between launches; os.environ.get was
# being called several times per block (~200-400 per forward). Values are fixed
# for a process, so caching is behavior-identical.
_SFF = {
    "fused": bool(None),
    "qkvm": bool(None),
    "fastdense": True,        # in-place KV roll/insert on the real cache (always on)
    "sparse_prior": bool(None),
    "refine_win": int("0"),
    "refine_nosink": bool(None),
}

SF_SPARSE = {"idx": None, "mass": None, "route_layer": -1,
             # ---- adaptive-cascade POST-TRAINING additions (A: learnable router) ----
             # When route_capture is True during a step-0 FULL (idx is None) forward, the model stores
             # the route-layer hidden state [B,T,D] into route_hidden. The TierRouter MLP consumes it
             # to predict per-token step-need (need_true target). Inert during inference (route_capture off).
             "route_capture": False, "route_hidden": None,
             # ---- L29-probe (copy-judge experiment): when prel29_capture is True, the forward stores
             # the INPUT to the final block (x after block N-2) scattered to full length in "prel29",
             # plus the block-call context in "probe_ctx" so sf_l29_probe can re-run ONLY the final
             # block later on an arbitrary token subset. probe_nokv makes the sparse self-attn path
             # attend-only WITHOUT writing the probe queries' K/V into the cache (read-only probe).
             "prel29_capture": False, "prel29": None, "probe_ctx": None, "probe_nokv": False}


def causal_rope_freqs(grid_sizes, freqs, start_frame, n, head_dim, device):
    """Per-token rope multipliers [seq_len, 1, head_dim//2 complex] for the current chunk."""
    c = head_dim // 2
    fr = freqs.split([c - 2 * (c // 3), c // 3, c // 3], dim=1)
    f, h, w = [int(x) for x in grid_sizes[0].tolist()]
    freqs_i = torch.cat([
        fr[0][start_frame:start_frame + f].view(f, 1, 1, -1).expand(f, h, w, -1),
        fr[1][:h].view(1, h, 1, -1).expand(f, h, w, -1),
        fr[2][:w].view(1, 1, w, -1).expand(f, h, w, -1),
    ], dim=-1).reshape(f * h * w, 1, -1)          # [seq_len, 1, c]
    return freqs_i


def causal_rope_apply(x, grid_sizes, freqs, start_frame=0):
    n, c = x.size(2), x.size(3) // 2

    # split freqs
    freqs = freqs.split([c - 2 * (c // 3), c // 3, c // 3], dim=1)

    # loop over samples
    output = []

    for i, (f, h, w) in enumerate(grid_sizes.tolist()):
        seq_len = f * h * w

        # precompute multipliers
        x_i = torch.view_as_complex(x[i, :seq_len].to(torch.float64).reshape(
            seq_len, n, -1, 2))
        freqs_i = torch.cat([
            freqs[0][start_frame:start_frame + f].view(f, 1, 1, -1).expand(f, h, w, -1),
            freqs[1][:h].view(1, h, 1, -1).expand(f, h, w, -1),
            freqs[2][:w].view(1, 1, w, -1).expand(f, h, w, -1)
        ],
            dim=-1).reshape(seq_len, 1, -1)

        # apply rotary embedding
        x_i = torch.view_as_real(x_i * freqs_i).flatten(2)
        x_i = torch.cat([x_i, x[i, seq_len:]])

        # append to collection
        output.append(x_i)
    return torch.stack(output).type_as(x)


class CausalWanSelfAttention(nn.Module):

    def __init__(self,
                 dim,
                 num_heads,
                 local_attn_size=-1,
                 sink_size=0,
                 qk_norm=True,
                 eps=1e-6):
        assert dim % num_heads == 0
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.local_attn_size = local_attn_size
        self.sink_size = sink_size
        self.qk_norm = qk_norm
        self.eps = eps
        # Support list/tuple local_attn_size by converting to list first (handles OmegaConf ListConfig)
        if not isinstance(local_attn_size, int) and hasattr(local_attn_size, "__iter__"):
            values = list(local_attn_size)
        else:
            values = [int(local_attn_size)]
        non_neg_vals = [int(v) for v in values if int(v) != -1]
        max_local = max(non_neg_vals) if len(non_neg_vals) > 0 else -1
        self.max_attention_size = 32760 if max_local == -1 else max_local * 1560
        # layers
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.o = nn.Linear(dim, dim)
        self.norm_q = WanRMSNorm(dim, eps=eps) if qk_norm else nn.Identity()
        self.norm_k = WanRMSNorm(dim, eps=eps) if qk_norm else nn.Identity()

    def forward(
        self,
        x,
        seq_lens,
        grid_sizes,
        freqs,
        block_mask,
        kv_cache=None,
        current_start=0,
        cache_start=None,
        sink_recache_after_switch=False
    ):
        r"""
        Args:
            x(Tensor): Shape [B, L, num_heads, C / num_heads]
            seq_lens(Tensor): Shape [B]
            grid_sizes(Tensor): Shape [B, 3], the second dimension contains (F, H, W)
            freqs(Tensor): Rope freqs, shape [1024, C / num_heads / 2]
            block_mask (BlockMask)
        """
        b, s, n, d = *x.shape[:2], self.num_heads, self.head_dim
        if cache_start is None:
            cache_start = current_start


        _C3 = n * d

        def _qkv_lin(x):
            return self.q(x), self.k(x), self.v(x)

        # query, key, value function
        def qkv_fn(x):
            xq, xk, xv = _qkv_lin(x)
            q = self.norm_q(xq).view(b, s, n, d)
            k = self.norm_k(xk).view(b, s, n, d)
            v = xv.reshape(b, s, n, d)
            return q, k, v

        q, k, v = qkv_fn(x)

        if kv_cache is None:
            # if it is teacher forcing training?
            is_tf = (s == seq_lens[0].item() * 2)
            if is_tf:
                q_chunk = torch.chunk(q, 2, dim=1)
                k_chunk = torch.chunk(k, 2, dim=1)
                roped_query = []
                roped_key = []
                # rope should be same for clean and noisy parts
                for ii in range(2):
                    rq = rope_apply(q_chunk[ii], grid_sizes, freqs).type_as(v)
                    rk = rope_apply(k_chunk[ii], grid_sizes, freqs).type_as(v)
                    roped_query.append(rq)
                    roped_key.append(rk)

                roped_query = torch.cat(roped_query, dim=1)
                roped_key = torch.cat(roped_key, dim=1)

                padded_length = math.ceil(q.shape[1] / 128) * 128 - q.shape[1]
                padded_roped_query = torch.cat(
                    [roped_query,
                     torch.zeros([q.shape[0], padded_length, q.shape[2], q.shape[3]],
                                 device=q.device, dtype=v.dtype)],
                    dim=1
                )

                padded_roped_key = torch.cat(
                    [roped_key, torch.zeros([k.shape[0], padded_length, k.shape[2], k.shape[3]],
                                            device=k.device, dtype=v.dtype)],
                    dim=1
                )

                padded_v = torch.cat(
                    [v, torch.zeros([v.shape[0], padded_length, v.shape[2], v.shape[3]],
                                    device=v.device, dtype=v.dtype)],
                    dim=1
                )

                x = flex_attention(
                    query=padded_roped_query.transpose(2, 1),
                    key=padded_roped_key.transpose(2, 1),
                    value=padded_v.transpose(2, 1),
                    block_mask=block_mask
                )[:, :, :-padded_length].transpose(2, 1)

            else:
                roped_query = rope_apply(q, grid_sizes, freqs).type_as(v)
                roped_key = rope_apply(k, grid_sizes, freqs).type_as(v)

                padded_length = math.ceil(q.shape[1] / 128) * 128 - q.shape[1]
                padded_roped_query = torch.cat(
                    [roped_query,
                     torch.zeros([q.shape[0], padded_length, q.shape[2], q.shape[3]],
                                 device=q.device, dtype=v.dtype)],
                    dim=1
                )

                padded_roped_key = torch.cat(
                    [roped_key, torch.zeros([k.shape[0], padded_length, k.shape[2], k.shape[3]],
                                            device=k.device, dtype=v.dtype)],
                    dim=1
                )

                padded_v = torch.cat(
                    [v, torch.zeros([v.shape[0], padded_length, v.shape[2], v.shape[3]],
                                    device=v.device, dtype=v.dtype)],
                    dim=1
                )

                x = flex_attention(
                    query=padded_roped_query.transpose(2, 1),
                    key=padded_roped_key.transpose(2, 1),
                    value=padded_v.transpose(2, 1),
                    block_mask=block_mask
                )[:, :, :-padded_length].transpose(2, 1)
        else:
            frame_seqlen = math.prod(grid_sizes[0][1:]).item()
            current_start_frame = current_start // frame_seqlen
            if SF_SPARSE["idx"] is not None:
                # ---- SPARSE refinement (cascade step>0): q/k/v are already the active-token
                # subset (index_select happened in _forward_inference). Rope them at their true
                # positions, progressively overwrite their own current-chunk KV slots (match the
                # dense multi-step path), and attend to the same sink+local window. attend-only:
                # no deferred cache_update_info is produced (return None). ----
                c = d // 2
                _ctx = SF_SPARSE.get("ctx")
                if _ctx is not None:
                    # FASTSPARSE: per-forward constants hoisted in _forward_inference — removes the
                    # per-block .item() device sync (30/fwd, ~1.25 ms each = the eager launch floor)
                    # and the per-block rope-freqs rebuild. Values identical -> bit-identical rollout.
                    fq = _ctx["fq"]; lend = _ctx["lend"]; slots = _ctx["slots"]
                else:
                    idx = SF_SPARSE["idx"].to(q.device)
                    fq = causal_rope_freqs(grid_sizes, freqs, current_start_frame, n, d, q.device)[idx]
                    fq = fq.unsqueeze(0)                                    # [1, L_hard, 1, c] complex
                    lend = kv_cache["local_end_index"].item()
                    L_full = int(grid_sizes[0][0].item()) * frame_seqlen
                    slots = (lend - L_full) + idx                          # active tokens' own slots
                q_c = torch.view_as_complex(q.to(torch.float64).reshape(b, q.shape[1], n, c, 2))
                q_roped = torch.view_as_real(q_c * fq).flatten(3).type_as(v)
                k_c = torch.view_as_complex(k.to(torch.float64).reshape(b, k.shape[1], n, c, 2))
                k_roped = torch.view_as_real(k_c * fq).flatten(3).type_as(v)
                if not SF_SPARSE.get("probe_nokv"):
                    kv_cache["k"][:, slots] = k_roped
                    kv_cache["v"][:, slots] = v
                # POST-TRAIN: when refining under grad (SF_SPARSE["grad"]), every attention read of the
                # cache is .clone()d so the graph holds an independent snapshot. Otherwise the NEXT
                # refinement step's in-place write to the same slots would bump the cache tensor version
                # and break backward ("modified by an inplace operation"). Grad still flows through the
                # active tokens' q/k/v (their fresh k_roped/v are written into the slots we then clone).
                _grd = bool(SF_SPARSE.get("grad"))
                _rd = (lambda t: t.clone()) if _grd else (lambda t: t)
                sink_tokens = self.sink_size * frame_seqlen
                # SF_REFINE_WIN=k: refine iterations attend to the sink plus only the k most
                # recent latent frames, while step-0 and the clean pass keep the full window.
                # Rationale: the history that must stay *written* is unchanged (KV cache and the
                # clean pass are untouched); only the re-denoise reads less. FlashAttention streams
                # KV per query tile, so this cuts the dominant row-proportional cost of the refine
                # path. Quality effect measured separately (it is not value-preserving).
                _rw = 0
                if _rw and not _grd:
                    _st = lend - _rw * frame_seqlen
                    if _st > sink_tokens:
                        out = attention(q_roped,
                                        torch.cat([kv_cache["k"][:, :sink_tokens],
                                                   kv_cache["k"][:, _st:lend]], dim=1),
                                        torch.cat([kv_cache["v"][:, :sink_tokens],
                                                   kv_cache["v"][:, _st:lend]], dim=1))
                        return self.o(out.flatten(2)), None
                if sink_tokens > 0:
                    local_budget = self.max_attention_size - sink_tokens
                    # FASTSPARSE: when the local window starts right after the sink
                    # (lsw == sink_tokens — always true with the cache sized to the attention
                    # window), cat(sink, window) == the contiguous prefix slice [:lend], a
                    # zero-copy view. The cat materialized ~140 MB x 30 blocks per sparse
                    # forward — the row-count-invariant GPU floor.
                    if (local_budget > 0 and not _grd and SF_SPARSE.get("ctx") is not None
                            and max(sink_tokens, lend - local_budget) == sink_tokens):
                        out = attention(q_roped, kv_cache["k"][:, :lend], kv_cache["v"][:, :lend])
                    else:
                        k_sink = _rd(kv_cache["k"][:, :sink_tokens])
                        v_sink = _rd(kv_cache["v"][:, :sink_tokens])
                        if local_budget > 0:
                            lsw = max(sink_tokens, lend - local_budget)
                            k_cat = torch.cat([k_sink, _rd(kv_cache["k"][:, lsw:lend])], dim=1)
                            v_cat = torch.cat([v_sink, _rd(kv_cache["v"][:, lsw:lend])], dim=1)
                        else:
                            k_cat = k_sink
                            v_cat = v_sink
                        out = attention(q_roped, k_cat, v_cat)
                else:
                    ws = max(0, lend - self.max_attention_size)
                    out = attention(q_roped, _rd(kv_cache["k"][:, ws:lend]), _rd(kv_cache["v"][:, ws:lend]))
                return self.o(out.flatten(2)), None
            roped_query = causal_rope_apply(
                q, grid_sizes, freqs, start_frame=current_start_frame).type_as(v)
            roped_key = causal_rope_apply(
                k, grid_sizes, freqs, start_frame=current_start_frame).type_as(v)

            current_end = current_start + roped_query.shape[1]
            sink_tokens = self.sink_size * frame_seqlen
            # If we are using local attention and the current KV cache size is larger than the local attention size, we need to truncate the KV cache
            kv_cache_size = kv_cache["k"].shape[1]
            num_new_tokens = roped_query.shape[1]
            # if (not dist.is_initialized() or dist.get_rank() == 0) and DEBUG:
            #     print("***********before attention***********")
            #     print(f"kv_cache_size = {kv_cache_size / frame_seqlen}")
            #     print(f"torch.is_grad_enabled() = {torch.is_grad_enabled()}")
            #     print(f"current_end = {current_end / frame_seqlen}")
            #     print(f"current_start = {current_start / frame_seqlen}")
            #     print(f"kv_cache['global_end_index'] = {kv_cache['global_end_index']}")
            #     print(f"kv_cache['local_end_index'] = {kv_cache['local_end_index']}")
            #     print(f"num_new_tokens = {num_new_tokens}")

            # ---- SF_FASTDENSE (inference only): in-place roll/insert on the REAL cache + zero-copy
            # window view. Replaces, per block: 2x full-cache clone (temp), 2x roll copy, 2x
            # cat(sink,window), and the post-loop deferred re-apply — ~10 GB HBM traffic per dense
            # forward (measured cat+copy_+Memcpy = 31 ms GPU / 25% of the dense forward). Values and
            # final cache state are bit-identical; deferred info is returned as None (the applier's
            if (not torch.is_grad_enabled()
                    and sink_tokens > 0 and (self.max_attention_size - sink_tokens) > 0
                    and not sink_recache_after_switch and 'hard' not in kv_cache
                    and not SF_SPARSE.get("capture_mass")):
                gend = kv_cache["global_end_index"].item()
                lend0 = kv_cache["local_end_index"].item()
                is_recompute = current_end <= gend and current_start > 0
                # SF_MERGE_CS: a merged clean(c)+step0(c+1) forward REWRITES chunk c's slots and
                # only extends the cache by (current_end - gend) tokens; sizing eviction on
                # num_new_tokens would evict one chunk too many. min() is the identity for every
                # ordinary append (current_end - gend == num_new_tokens there).
                _eff_new = min(num_new_tokens, max(0, current_end - gend))
                if self.local_attn_size != -1 and (current_end > gend) \
                        and (_eff_new + lend0 > kv_cache_size):
                    num_evicted = _eff_new + lend0 - kv_cache_size
                    num_rolled = lend0 - num_evicted - sink_tokens
                    if num_rolled > 0:
                        src_k = kv_cache["k"][:, sink_tokens + num_evicted:
                                              sink_tokens + num_evicted + num_rolled].clone()
                        src_v = kv_cache["v"][:, sink_tokens + num_evicted:
                                              sink_tokens + num_evicted + num_rolled].clone()
                        kv_cache["k"][:, sink_tokens:sink_tokens + num_rolled] = src_k
                        kv_cache["v"][:, sink_tokens:sink_tokens + num_rolled] = src_v
                    local_end_index = lend0 + current_end - gend - num_evicted
                else:
                    local_end_index = lend0 + current_end - gend
                local_start_index = local_end_index - num_new_tokens
                write_start_index = max(local_start_index, sink_tokens) if is_recompute else local_start_index
                roped_offset = max(0, write_start_index - local_start_index)
                write_len = max(0, local_end_index - write_start_index)
                if write_len > 0:
                    kv_cache["k"][:, write_start_index:local_end_index] = \
                        roped_key[:, roped_offset:roped_offset + write_len]
                    kv_cache["v"][:, write_start_index:local_end_index] = \
                        v[:, roped_offset:roped_offset + write_len]
                lsw = max(sink_tokens, local_end_index - (self.max_attention_size - sink_tokens))
                _csb = SF_SPARSE.get("csb")
                if _csb:
                    # SF_MERGE_CS block-causal split: segment 1 = chunk c's clean rows (must NOT
                    # see chunk c+1's noisy keys -> window ends at end_c), segment 2 = chunk
                    # c+1's step-0 rows (full prefix, identical to the separate step-0 call).
                    end_c = local_end_index - (num_new_tokens - _csb)
                    lsw_c = max(sink_tokens, end_c - (self.max_attention_size - sink_tokens))
                    if lsw_c == sink_tokens:
                        x1 = attention(roped_query[:, :_csb], kv_cache["k"][:, :end_c],
                                       kv_cache["v"][:, :end_c])
                    else:
                        x1 = attention(roped_query[:, :_csb],
                                       torch.cat([kv_cache["k"][:, :sink_tokens],
                                                  kv_cache["k"][:, lsw_c:end_c]], dim=1),
                                       torch.cat([kv_cache["v"][:, :sink_tokens],
                                                  kv_cache["v"][:, lsw_c:end_c]], dim=1))
                    if lsw == sink_tokens:
                        x2 = attention(roped_query[:, _csb:], kv_cache["k"][:, :local_end_index],
                                       kv_cache["v"][:, :local_end_index])
                    else:
                        x2 = attention(roped_query[:, _csb:],
                                       torch.cat([kv_cache["k"][:, :sink_tokens],
                                                  kv_cache["k"][:, lsw:local_end_index]], dim=1),
                                       torch.cat([kv_cache["v"][:, :sink_tokens],
                                                  kv_cache["v"][:, lsw:local_end_index]], dim=1))
                    x = torch.cat([x1, x2], dim=1)
                elif lsw == sink_tokens:
                    x = attention(roped_query, kv_cache["k"][:, :local_end_index],
                                  kv_cache["v"][:, :local_end_index])
                else:
                    x = attention(roped_query,
                                  torch.cat([kv_cache["k"][:, :sink_tokens],
                                             kv_cache["k"][:, lsw:local_end_index]], dim=1),
                                  torch.cat([kv_cache["v"][:, :sink_tokens],
                                             kv_cache["v"][:, lsw:local_end_index]], dim=1))
                if not is_recompute:
                    kv_cache["global_end_index"].fill_(current_end)
                    kv_cache["local_end_index"].fill_(local_end_index)
                return self.o(x.flatten(2)), (current_end, local_end_index, None)
            # Compute cache update parameters without modifying kv_cache directly
            cache_update_info = None
            is_recompute = current_end <= kv_cache["global_end_index"].item() and current_start > 0
            if self.local_attn_size != -1 and (current_end > kv_cache["global_end_index"].item()) and (
                    num_new_tokens + kv_cache["local_end_index"].item() > kv_cache_size):
                # Calculate the number of new tokens added in this step
                # Shift existing cache content left to discard oldest tokens
                num_evicted_tokens = num_new_tokens + kv_cache["local_end_index"].item() - kv_cache_size
                num_rolled_tokens = kv_cache["local_end_index"].item() - num_evicted_tokens - sink_tokens
                # if (not dist.is_initialized() or dist.get_rank() == 0) and DEBUG:
                #     print(f"need roll")
                #     print(f"num_rolled_tokens: {num_rolled_tokens / frame_seqlen}")
                #     print(f"num_evicted_tokens: {num_evicted_tokens / frame_seqlen}")
                #     print(f"sink_tokens: {sink_tokens / frame_seqlen}")

                # Compute updated local indices
                local_end_index = kv_cache["local_end_index"].item() + current_end - \
                    kv_cache["global_end_index"].item() - num_evicted_tokens
                local_start_index = local_end_index - num_new_tokens

                # Construct full k, v for attention computation (without modifying the original cache)
                # Create temporary k, v for computation
                temp_k = kv_cache["k"].clone()
                temp_v = kv_cache["v"].clone()
                
                # Apply rolling update to the temporary cache
                temp_k[:, sink_tokens:sink_tokens + num_rolled_tokens] = \
                    temp_k[:, sink_tokens + num_evicted_tokens:sink_tokens + num_evicted_tokens + num_rolled_tokens].clone()
                temp_v[:, sink_tokens:sink_tokens + num_rolled_tokens] = \
                    temp_v[:, sink_tokens + num_evicted_tokens:sink_tokens + num_evicted_tokens + num_rolled_tokens].clone()

                import os as _os_sp
                _sparse_on = False
                temp_hard = None
                if _sparse_on:
                    temp_hard = kv_cache['hard'].clone()
                    if num_rolled_tokens > 0:
                        temp_hard[sink_tokens:sink_tokens + num_rolled_tokens] = \
                            temp_hard[sink_tokens + num_evicted_tokens:sink_tokens + num_evicted_tokens + num_rolled_tokens].clone()

                # Insert new key/value into the temporary cache
                # Protect sink_tokens only during recomputation; regular forward generation allows writing into the initial sink region
                write_start_index = max(local_start_index, sink_tokens) if is_recompute else local_start_index
                roped_offset = max(0, write_start_index - local_start_index)
                write_len = max(0, local_end_index - write_start_index)
                if write_len > 0:
                    temp_k[:, write_start_index:local_end_index] = roped_key[:, roped_offset:roped_offset + write_len]
                    temp_v[:, write_start_index:local_end_index] = v[:, roped_offset:roped_offset + write_len]

                # Save cache update info for later use
                cache_update_info = {
                    "action": "roll_and_insert",
                    "sink_tokens": sink_tokens,
                    "num_rolled_tokens": num_rolled_tokens,
                    "num_evicted_tokens": num_evicted_tokens,
                    "local_start_index": local_start_index,
                    "local_end_index": local_end_index,
                    "write_start_index": write_start_index,
                    "write_end_index": local_end_index,
                    "new_k": roped_key[:, roped_offset:roped_offset + write_len],
                    "new_v": v[:, roped_offset:roped_offset + write_len],
                    "current_end": current_end,
                    "is_recompute": is_recompute
                }

                # if (not dist.is_initialized() or dist.get_rank() == 0) and DEBUG:
                #     print(f"used kv cache size: local_end_index - local_start_index = {local_end_index - local_start_index}")
            else:
                # Assign new keys/values directly up to current_end
                local_end_index = kv_cache["local_end_index"].item() + current_end - kv_cache["global_end_index"].item()
                local_start_index = local_end_index - num_new_tokens

                # Construct full k, v for attention computation (without modifying the original cache)
                temp_k = kv_cache["k"].clone()
                temp_v = kv_cache["v"].clone()
                import os as _os_sp
                _sparse_on = False
                temp_hard = kv_cache['hard'].clone() if _sparse_on else None
                # Protect sink_tokens only during recomputation; regular forward generation allows writing into the initial sink region
                write_start_index = max(local_start_index, sink_tokens) if is_recompute else local_start_index
                if sink_recache_after_switch:
                    write_start_index = local_start_index
                roped_offset = max(0, write_start_index - local_start_index)
                write_len = max(0, local_end_index - write_start_index)
                if write_len > 0:
                    temp_k[:, write_start_index:local_end_index] = roped_key[:, roped_offset:roped_offset + write_len]
                    temp_v[:, write_start_index:local_end_index] = v[:, roped_offset:roped_offset + write_len]

                # Save cache update info for later use
                cache_update_info = {
                    "action": "direct_insert",
                    "local_start_index": local_start_index,
                    "local_end_index": local_end_index,
                    "write_start_index": write_start_index,
                    "write_end_index": local_end_index,
                    "new_k": roped_key[:, roped_offset:roped_offset + write_len],
                    "new_v": v[:, roped_offset:roped_offset + write_len],
                    "current_end": current_end,
                    "is_recompute": is_recompute
                }

            # if (not dist.is_initialized() or dist.get_rank() == 0) and DEBUG:
            #     print(f"local_start_index: {local_start_index}, local_end_index: {local_end_index}")

            # Use temporary k, v to compute attention
            if sink_tokens > 0:
                # Concatenate sink tokens and local window tokens, keeping total length strictly below max_attention_size
                local_budget = self.max_attention_size - sink_tokens
                k_sink = temp_k[:, :sink_tokens]
                v_sink = temp_v[:, :sink_tokens]
                # if (not dist.is_initialized() or dist.get_rank() == 0) and DEBUG:
                #     print(f"local_budget: {local_budget}")
                if local_budget > 0:
                    local_start_for_window = max(sink_tokens, local_end_index - local_budget)
                    k_local = temp_k[:, local_start_for_window:local_end_index]
                    v_local = temp_v[:, local_start_for_window:local_end_index]
                    k_cat = torch.cat([k_sink, k_local], dim=1)
                    v_cat = torch.cat([v_sink, v_local], dim=1)
                    _hard_cat = None
                    if _sparse_on and temp_hard is not None:
                        _hard_cat = torch.cat(
                            [temp_hard[:sink_tokens], temp_hard[local_start_for_window:local_end_index]], dim=0)
                else:
                    k_cat = k_sink
                    v_cat = v_sink
                    _hard_cat = temp_hard[:sink_tokens] if (_sparse_on and temp_hard is not None) else None
                if _sparse_on and _hard_cat is not None:
                    Lk = k_cat.shape[1]
                    recent_t = int("5") * frame_seqlen
                    _idx = torch.arange(Lk, device=k_cat.device)
                    keep = (_idx < sink_tokens) | (_idx >= Lk - recent_t) | _hard_cat
                    ki = keep.nonzero(as_tuple=True)[0]
                    x = attention(roped_query, k_cat[:, ki], v_cat[:, ki])
                else:
                    x = attention(
                        roped_query,
                        k_cat,
                        v_cat
                    )
            else:
                window_start = max(0, local_end_index - self.max_attention_size)
                if _sparse_on and temp_hard is not None:
                    _hw = temp_hard[window_start:local_end_index]
                    Lk = _hw.shape[0]
                    recent_t = int("5") * frame_seqlen
                    _idx = torch.arange(Lk, device=temp_k.device)
                    keep = (_idx >= Lk - recent_t) | _hw
                    ki = keep.nonzero(as_tuple=True)[0]
                    x = attention(roped_query,
                                  temp_k[:, window_start:local_end_index][:, ki],
                                  temp_v[:, window_start:local_end_index][:, ki])
                else:
                    x = attention(
                        roped_query,
                        temp_k[:, window_start:local_end_index],
                        temp_v[:, window_start:local_end_index]
                    )

            # cascade mass capture (step-0 route layer): self_mass = 1 - attention
            # Standalone eager softmax, independent of the flex/flash path above. temp_k already
            # holds the freshly-written current chunk at its tail, so this matches SF's read. ----
            _lyr = getattr(self, "_sf_layer", -1)
            _capL = SF_SPARSE.get("capture_layers")        # analysis: list of layers to dump self_mass
            import os as _os
            # True) at the route layer, save a compact per-token attention-feature vector [T,6] derived
            # from the SAME attention matrix A used for mass. Feeds attn/fusion/retrieval heads. Inert
            if (SF_SPARSE.get("capture_mass") and _lyr == SF_SPARSE.get("route_layer", -1)) or \
               (_capL is not None and _lyr in _capL) or False:
                hist_f = int("6")
                nh_use = int("4")
                qh_L = roped_query.shape[1]
                win = qh_L + hist_f * frame_seqlen         # current chunk + recent history
                start = max(0, local_end_index - win)
                qh = roped_query[0, :, :nh_use].float()     # [Lq, nh_use, d]
                kh = temp_k[0, start:local_end_index, :nh_use].float()
                Lq, nh, dh = qh.shape
                S_ = kh.shape[0]
                Hlen = S_ - Lq
                if Hlen > 0:
                    scale = dh ** -0.5
                    _ph = None == "1"    # store per-head [nh,Lq] (analysis)
                    mass = torch.zeros(Lq, device=qh.device)
                    massH = torch.zeros(nh, Lq, device=qh.device) if _ph else None
                    _hK = int("3")
                    _fs = frame_seqlen
                    _b_sink = min(3 * _fs, Hlen); _b_rec = max(_b_sink, Hlen - 6 * _fs)
                    _THg, _TWg = 30, 52
                    for st in range(0, Lq, 1024):
                        e_ = min(st + 1024, Lq)
                        _Z = torch.einsum('lnd,snd->nls', qh[st:e_], kh) * scale     # logits [nh,slice,S_]
                        A = torch.softmax(_Z, dim=-1)
                        mh = 1.0 - A[:, :, :Hlen].sum(-1)   # [nh, chunk]
                        mass[st:e_] = mh.mean(0)
                        if _ph: massH[:, st:e_] = mh
                    _m = mass.cpu().numpy()                            # head-mean (routing)
                    if SF_SPARSE.get("capture_mass") and _lyr == SF_SPARSE.get("route_layer", -1):
                        SF_SPARSE["mass"] = _m
                    if _capL is not None and _lyr in _capL:
                        SF_SPARSE.setdefault("mass_multi", {})[_lyr] = massH.cpu().numpy() if _ph else _m

        # output
        x = x.flatten(2)
        x = self.o(x)
        
        # Return both output and cache update info
        if kv_cache is not None:
            return x, (current_end, local_end_index, cache_update_info)
        else:
            return x


class CausalWanAttentionBlock(nn.Module):

    def __init__(self,
                 cross_attn_type,
                 dim,
                 ffn_dim,
                 num_heads,
                 local_attn_size=-1,
                 sink_size=0,
                 qk_norm=True,
                 cross_attn_norm=False,
                 eps=1e-6):
        super().__init__()
        self.dim = dim
        self.ffn_dim = ffn_dim
        self.num_heads = num_heads
        self.local_attn_size = local_attn_size
        self.qk_norm = qk_norm
        self.cross_attn_norm = cross_attn_norm
        self.eps = eps

        # layers
        self.norm1 = WanLayerNorm(dim, eps)
        self.self_attn = CausalWanSelfAttention(dim, num_heads, local_attn_size, sink_size, qk_norm, eps)
        self.norm3 = WanLayerNorm(
            dim, eps,
            elementwise_affine=True) if cross_attn_norm else nn.Identity()
        self.cross_attn = WAN_CROSSATTENTION_CLASSES[cross_attn_type](dim,
                                                                      num_heads,
                                                                      (-1, -1),
                                                                      qk_norm,
                                                                      eps)
        self.norm2 = WanLayerNorm(dim, eps)
        self.ffn = nn.Sequential(
            nn.Linear(dim, ffn_dim), nn.GELU(approximate='tanh'),
            nn.Linear(ffn_dim, dim))

        # modulation
        self.modulation = nn.Parameter(torch.randn(1, 6, dim) / dim**0.5)

    def forward(
        self,
        x,
        e,
        seq_lens,
        grid_sizes,
        freqs,
        context,
        context_lens,
        block_mask,
        kv_cache=None,
        crossattn_cache=None,
        current_start=0,
        cache_start=None,
        sink_recache_after_switch=False,
    ):
        r"""
        Args:
            x(Tensor): Shape [B, L, C]
            e(Tensor): Shape [B, F, 6, C]
            seq_lens(Tensor): Shape [B], length of each sequence in batch
            grid_sizes(Tensor): Shape [B, 3], the second dimension contains (F, H, W)
            freqs(Tensor): Rope freqs, shape [1024, C / num_heads / 2]
        """
        num_frames, frame_seqlen = e.shape[1], x.shape[1] // e.shape[1]
        # assert e.dtype == torch.float32
        # with amp.autocast(dtype=torch.float32):
        e = (self.modulation.unsqueeze(1) + e).chunk(6, dim=2)
        # assert e[0].dtype == torch.float32

        if SF_SPARSE["idx"] is not None:
            # Sparse refinement: x is [B, L_hard] (arbitrary token subset), so the per-frame
            # unflatten breaks. The cascade timestep is frame-uniform, so apply the frame-0
            # modulation token-uniformly. self_attn does its own in-place KV write (attend-only)
            # and returns (out, None), so no deferred cache update is produced by this block.
            m = [c[:, 0] for c in e]                       # each [B, 1, C]
            import os as _osf
            y, _ = self.self_attn(self.norm1(x) * (1 + m[1]) + m[0],
                                  seq_lens, grid_sizes, freqs, block_mask,
                                  kv_cache, current_start, cache_start, sink_recache_after_switch)
            x = x + y * m[2]
            x = x + self.cross_attn(self.norm3(x), context, context_lens,
                                    crossattn_cache=crossattn_cache)
            y = self.ffn(self.norm2(x) * (1 + m[4]) + m[3])
            x = x + y * m[5]
            return x

        # self-attention
        import os as _osf2
        _xmod = (self.norm1(x).unflatten(dim=1, sizes=(num_frames, frame_seqlen)) * (1 + e[1]) + e[0]).flatten(1, 2)
        self_attn_result = self.self_attn(
            _xmod,
            seq_lens, grid_sizes,
            freqs, block_mask, kv_cache, current_start, cache_start, sink_recache_after_switch)
        
        if kv_cache is not None:
            y, cache_update_info = self_attn_result
        else:
            y = self_attn_result
            cache_update_info = None

        x = x + (y.unflatten(dim=1, sizes=(num_frames, frame_seqlen)) * e[2]).flatten(1, 2)

        # cross-attention & ffn function
        def cross_attn_ffn(x, context, context_lens, e, crossattn_cache=None):
            x = x + self.cross_attn(self.norm3(x), context,
                                    context_lens, crossattn_cache=crossattn_cache)
            y = self.ffn(
                (self.norm2(x).unflatten(dim=1, sizes=(num_frames,
                 frame_seqlen)) * (1 + e[4]) + e[3]).flatten(1, 2)
            )
            # with amp.autocast(dtype=torch.float32):
            x = x + (y.unflatten(dim=1, sizes=(num_frames,
                     frame_seqlen)) * e[5]).flatten(1, 2)
            return x

        x = cross_attn_ffn(x, context, context_lens, e, crossattn_cache)

        if cache_update_info is not None:
            # already (current_end, local_end_index, cache_update_info): the caller applies it
            return x, cache_update_info
        return x


class CausalHead(nn.Module):

    def __init__(self, dim, out_dim, patch_size, eps=1e-6):
        super().__init__()
        self.dim = dim
        self.out_dim = out_dim
        self.patch_size = patch_size
        self.eps = eps

        # layers
        out_dim = math.prod(patch_size) * out_dim
        self.norm = WanLayerNorm(dim, eps)
        self.head = nn.Linear(dim, out_dim)

        # modulation
        self.modulation = nn.Parameter(torch.randn(1, 2, dim) / dim**0.5)

    def forward(self, x, e):
        r"""
        Args:
            x(Tensor): Shape [B, L1, C]
            e(Tensor): Shape [B, F, 1, C]
        """
        # assert e.dtype == torch.float32
        # with amp.autocast(dtype=torch.float32):
        num_frames, frame_seqlen = e.shape[1], x.shape[1] // e.shape[1]
        e = (self.modulation.unsqueeze(1) + e).chunk(2, dim=2)
        if SF_SPARSE["idx"] is not None:
            m = [c[:, 0] for c in e]                       # frame-uniform -> token-uniform
            return self.head(self.norm(x) * (1 + m[1]) + m[0])
        x = (self.head(self.norm(x).unflatten(dim=1, sizes=(num_frames, frame_seqlen)) * (1 + e[1]) + e[0]))
        return x


class CausalWanModel(ModelMixin, ConfigMixin):
    r"""
    Wan diffusion backbone supporting both text-to-video and image-to-video.
    """

    ignore_for_config = [
        'patch_size', 'cross_attn_norm', 'qk_norm', 'text_dim'
    ]
    _no_split_modules = ['WanAttentionBlock']

    @register_to_config
    def __init__(self,
                 model_type='t2v',
                 patch_size=(1, 2, 2),
                 text_len=512,
                 in_dim=16,
                 dim=2048,
                 ffn_dim=8192,
                 freq_dim=256,
                 text_dim=4096,
                 out_dim=16,
                 num_heads=16,
                 num_layers=32,
                 local_attn_size=-1,
                 sink_size=0,
                 qk_norm=True,
                 cross_attn_norm=True,
                 eps=1e-6):
        r"""
        Initialize the diffusion model backbone.

        Args:
            model_type (`str`, *optional*, defaults to 't2v'):
                Model variant - 't2v' (text-to-video) or 'i2v' (image-to-video)
            patch_size (`tuple`, *optional*, defaults to (1, 2, 2)):
                3D patch dimensions for video embedding (t_patch, h_patch, w_patch)
            text_len (`int`, *optional*, defaults to 512):
                Fixed length for text embeddings
            in_dim (`int`, *optional*, defaults to 16):
                Input video channels (C_in)
            dim (`int`, *optional*, defaults to 2048):
                Hidden dimension of the transformer
            ffn_dim (`int`, *optional*, defaults to 8192):
                Intermediate dimension in feed-forward network
            freq_dim (`int`, *optional*, defaults to 256):
                Dimension for sinusoidal time embeddings
            text_dim (`int`, *optional*, defaults to 4096):
                Input dimension for text embeddings
            out_dim (`int`, *optional*, defaults to 16):
                Output video channels (C_out)
            num_heads (`int`, *optional*, defaults to 16):
                Number of attention heads
            num_layers (`int`, *optional*, defaults to 32):
                Number of transformer blocks
            local_attn_size (`int`, *optional*, defaults to -1):
                Window size for temporal local attention (-1 indicates global attention)
            sink_size (`int`, *optional*, defaults to 0):
                Size of the attention sink, we keep the first `sink_size` frames unchanged when rolling the KV cache
            qk_norm (`bool`, *optional*, defaults to True):
                Enable query/key normalization
            cross_attn_norm (`bool`, *optional*, defaults to False):
                Enable cross-attention normalization
            eps (`float`, *optional*, defaults to 1e-6):
                Epsilon value for normalization layers
        """

        super().__init__()

        assert model_type in ['t2v', 'i2v']
        self.model_type = model_type

        self.patch_size = patch_size
        self.text_len = text_len
        self.in_dim = in_dim
        self.dim = dim
        self.ffn_dim = ffn_dim
        self.freq_dim = freq_dim
        self.text_dim = text_dim
        self.out_dim = out_dim
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.local_attn_size = local_attn_size
        self.qk_norm = qk_norm
        self.cross_attn_norm = cross_attn_norm
        self.eps = eps

        # embeddings
        self.patch_embedding = nn.Conv3d(
            in_dim, dim, kernel_size=patch_size, stride=patch_size)
        self.text_embedding = nn.Sequential(
            nn.Linear(text_dim, dim), nn.GELU(approximate='tanh'),
            nn.Linear(dim, dim))

        self.time_embedding = nn.Sequential(
            nn.Linear(freq_dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.time_projection = nn.Sequential(
            nn.SiLU(), nn.Linear(dim, dim * 6))

        # blocks
        cross_attn_type = 't2v_cross_attn' if model_type == 't2v' else 'i2v_cross_attn'
        self.blocks = nn.ModuleList([
            CausalWanAttentionBlock(cross_attn_type, dim, ffn_dim, num_heads,
                                    local_attn_size, sink_size, qk_norm, cross_attn_norm, eps)
            for _ in range(num_layers)
        ])

        # head
        self.head = CausalHead(dim, out_dim, patch_size, eps)

        # buffers (don't use register_buffer otherwise dtype will be changed in to())
        assert (dim % num_heads) == 0 and (dim // num_heads) % 2 == 0
        d = dim // num_heads
        self.freqs = torch.cat([
            rope_params(1024, d - 4 * (d // 6)),
            rope_params(1024, 2 * (d // 6)),
            rope_params(1024, 2 * (d // 6))
        ],
            dim=1)

        if model_type == 'i2v':
            self.img_emb = MLPProj(1280, dim)

        # initialize weights
        self.init_weights()

        self.gradient_checkpointing = False

        self.block_mask = None

        self.num_frame_per_block = 1
        self.independent_first_frame = False

    def _set_gradient_checkpointing(self, module=None, value=False, enable=None, gradient_checkpointing_func=None):
        # diffusers>=0.34 passes enable=/gradient_checkpointing_func= kwargs (installed diffusers is 0.39).
        if enable is not None:
            value = enable
        self.gradient_checkpointing = value

    @staticmethod
    def _prepare_blockwise_causal_attn_mask(
        device: torch.device | str, num_frames: int = 21,
        frame_seqlen: int = 1560, num_frame_per_block=1, local_attn_size=-1
    ) -> BlockMask:
        """
        we will divide the token sequence into the following format
        [1 latent frame] [1 latent frame] ... [1 latent frame]
        We use flexattention to construct the attention mask
        """
        total_length = num_frames * frame_seqlen

        # we do right padding to get to a multiple of 128
        padded_length = math.ceil(total_length / 128) * 128 - total_length

        ends = torch.zeros(total_length + padded_length,
                           device=device, dtype=torch.long)

        # Block-wise causal mask will attend to all elements that are before the end of the current chunk
        frame_indices = torch.arange(
            start=0,
            end=total_length,
            step=frame_seqlen * num_frame_per_block,
            device=device
        )

        for tmp in frame_indices:
            ends[tmp:tmp + frame_seqlen * num_frame_per_block] = tmp + \
                frame_seqlen * num_frame_per_block

        def attention_mask(b, h, q_idx, kv_idx):
            if local_attn_size == -1:
                return (kv_idx < ends[q_idx]) | (q_idx == kv_idx)
            else:
                return ((kv_idx < ends[q_idx]) & (kv_idx >= (ends[q_idx] - local_attn_size * frame_seqlen))) | (q_idx == kv_idx)
            # return ((kv_idx < total_length) & (q_idx < total_length))  | (q_idx == kv_idx) # bidirectional mask

        block_mask = create_block_mask(attention_mask, B=None, H=None, Q_LEN=total_length + padded_length,
                                       KV_LEN=total_length + padded_length, _compile=False, device=device)

        import torch.distributed as dist
        if (not dist.is_initialized() or dist.get_rank() == 0) and DEBUG:
            pass

        # import imageio
        # import numpy as np
        # from torch.nn.attention.flex_attention import create_mask

        # mask = create_mask(attention_mask, B=None, H=None, Q_LEN=total_length +
        #                    padded_length, KV_LEN=total_length + padded_length, device=device)
        # import cv2
        # mask = cv2.resize(mask[0, 0].cpu().float().numpy(), (1024, 1024))
        # imageio.imwrite("mask_%d.jpg" % (0), np.uint8(255. * mask))

        return block_mask

    @staticmethod
    def _prepare_teacher_forcing_mask(
        device: torch.device | str, num_frames: int = 21,
        frame_seqlen: int = 1560, num_frame_per_block=1
    ) -> BlockMask:
        """
        we will divide the token sequence into the following format
        [1 latent frame] [1 latent frame] ... [1 latent frame]
        We use flexattention to construct the attention mask
        """
        # # debug
        # DEBUG = False
        # if DEBUG:
        #     num_frames = 9
        #     frame_seqlen = 256

        total_length = num_frames * frame_seqlen * 2

        # we do right padding to get to a multiple of 128
        padded_length = math.ceil(total_length / 128) * 128 - total_length

        clean_ends = num_frames * frame_seqlen
        # for clean context frames, we can construct their flex attention mask based on a [start, end] interval
        context_ends = torch.zeros(total_length + padded_length, device=device, dtype=torch.long)
        # for noisy frames, we need two intervals to construct the flex attention mask [context_start, context_end] [noisy_start, noisy_end]
        noise_context_starts = torch.zeros(total_length + padded_length, device=device, dtype=torch.long)
        noise_context_ends = torch.zeros(total_length + padded_length, device=device, dtype=torch.long)
        noise_noise_starts = torch.zeros(total_length + padded_length, device=device, dtype=torch.long)
        noise_noise_ends = torch.zeros(total_length + padded_length, device=device, dtype=torch.long)

        # Block-wise causal mask will attend to all elements that are before the end of the current chunk
        attention_block_size = frame_seqlen * num_frame_per_block
        frame_indices = torch.arange(
            start=0,
            end=num_frames * frame_seqlen,
            step=attention_block_size,
            device=device, dtype=torch.long
        )

        # attention for clean context frames
        for start in frame_indices:
            context_ends[start:start + attention_block_size] = start + attention_block_size

        noisy_image_start_list = torch.arange(
            num_frames * frame_seqlen, total_length,
            step=attention_block_size,
            device=device, dtype=torch.long
        )
        noisy_image_end_list = noisy_image_start_list + attention_block_size

        # attention for noisy frames
        for block_index, (start, end) in enumerate(zip(noisy_image_start_list, noisy_image_end_list)):
            # attend to noisy tokens within the same block
            noise_noise_starts[start:end] = start
            noise_noise_ends[start:end] = end
            # attend to context tokens in previous blocks
            # noise_context_starts[start:end] = 0
            noise_context_ends[start:end] = block_index * attention_block_size

        def attention_mask(b, h, q_idx, kv_idx):
            # first design the mask for clean frames
            clean_mask = (q_idx < clean_ends) & (kv_idx < context_ends[q_idx])
            # then design the mask for noisy frames
            # noisy frames will attend to all clean preceeding clean frames + itself
            C1 = (kv_idx < noise_noise_ends[q_idx]) & (kv_idx >= noise_noise_starts[q_idx])
            C2 = (kv_idx < noise_context_ends[q_idx]) & (kv_idx >= noise_context_starts[q_idx])
            noise_mask = (q_idx >= clean_ends) & (C1 | C2)

            eye_mask = q_idx == kv_idx
            return eye_mask | clean_mask | noise_mask

        block_mask = create_block_mask(attention_mask, B=None, H=None, Q_LEN=total_length + padded_length,
                                       KV_LEN=total_length + padded_length, _compile=False, device=device)

        if DEBUG:
            import imageio
            import numpy as np
            from torch.nn.attention.flex_attention import create_mask

            mask = create_mask(attention_mask, B=None, H=None, Q_LEN=total_length +
                               padded_length, KV_LEN=total_length + padded_length, device=device)
            import cv2
            mask = cv2.resize(mask[0, 0].cpu().float().numpy(), (1024, 1024))
            imageio.imwrite("mask_%d.jpg" % (0), np.uint8(255. * mask))

        return block_mask

    @staticmethod
    def _prepare_blockwise_causal_attn_mask_i2v(
        device: torch.device | str, num_frames: int = 21,
        frame_seqlen: int = 1560, num_frame_per_block=4, local_attn_size=-1
    ) -> BlockMask:
        """
        we will divide the token sequence into the following format
        [1 latent frame] [N latent frame] ... [N latent frame]
        The first frame is separated out to support I2V generation
        We use flexattention to construct the attention mask
        """
        total_length = num_frames * frame_seqlen

        # we do right padding to get to a multiple of 128
        padded_length = math.ceil(total_length / 128) * 128 - total_length

        ends = torch.zeros(total_length + padded_length,
                           device=device, dtype=torch.long)

        # special handling for the first frame
        ends[:frame_seqlen] = frame_seqlen

        # Block-wise causal mask will attend to all elements that are before the end of the current chunk
        frame_indices = torch.arange(
            start=frame_seqlen,
            end=total_length,
            step=frame_seqlen * num_frame_per_block,
            device=device
        )

        for idx, tmp in enumerate(frame_indices):
            ends[tmp:tmp + frame_seqlen * num_frame_per_block] = tmp + \
                frame_seqlen * num_frame_per_block

        def attention_mask(b, h, q_idx, kv_idx):
            if local_attn_size == -1:
                return (kv_idx < ends[q_idx]) | (q_idx == kv_idx)
            else:
                return ((kv_idx < ends[q_idx]) & (kv_idx >= (ends[q_idx] - local_attn_size * frame_seqlen))) | \
                    (q_idx == kv_idx)

        block_mask = create_block_mask(attention_mask, B=None, H=None, Q_LEN=total_length + padded_length,
                                       KV_LEN=total_length + padded_length, _compile=False, device=device)

        if not dist.is_initialized() or dist.get_rank() == 0:
            pass

        # import imageio
        # import numpy as np
        # from torch.nn.attention.flex_attention import create_mask

        # mask = create_mask(attention_mask, B=None, H=None, Q_LEN=total_length +
        #                    padded_length, KV_LEN=total_length + padded_length, device=device)
        # import cv2
        # mask = cv2.resize(mask[0, 0].cpu().float().numpy(), (1024, 1024))
        # imageio.imwrite("mask_%d.jpg" % (0), np.uint8(255. * mask))

        return block_mask

    def _apply_cache_updates(self, kv_cache, cache_update_infos):
        """
        Applies cache updates collected from multiple blocks.
        Args:
            kv_cache: List of cache dictionaries for each block
            cache_update_infos: List of (block_index, cache_update_info) tuples
        """
        for block_index, (current_end, local_end_index, update_info) in cache_update_infos:
            if update_info is not None:
                cache = kv_cache[block_index]
                
                if update_info["action"] == "roll_and_insert":
                    # Apply rolling update
                    sink_tokens = update_info["sink_tokens"]
                    num_rolled_tokens = update_info["num_rolled_tokens"]
                    num_evicted_tokens = update_info["num_evicted_tokens"]
                    local_start_index = update_info["local_start_index"]
                    local_end_index = update_info["local_end_index"]
                    write_start_index = update_info.get("write_start_index", local_start_index)
                    write_end_index = update_info.get("write_end_index", local_end_index)
                    new_k = update_info["new_k"]
                    new_v = update_info["new_v"]
                    
                    # Perform the rolling operation
                    cache["k"][:, sink_tokens:sink_tokens + num_rolled_tokens] = \
                        cache["k"][:, sink_tokens + num_evicted_tokens:sink_tokens + num_evicted_tokens + num_rolled_tokens].clone()
                    cache["v"][:, sink_tokens:sink_tokens + num_rolled_tokens] = \
                        cache["v"][:, sink_tokens + num_evicted_tokens:sink_tokens + num_evicted_tokens + num_rolled_tokens].clone()

                    # Insert new key/value
                    if write_end_index > write_start_index and new_k.shape[1] == (write_end_index - write_start_index):
                        cache["k"][:, write_start_index:write_end_index] = new_k
                        cache["v"][:, write_start_index:write_end_index] = new_v

                elif update_info["action"] == "direct_insert":
                    # Direct insert
                    local_start_index = update_info["local_start_index"]
                    local_end_index = update_info["local_end_index"]
                    write_start_index = update_info.get("write_start_index", local_start_index)
                    write_end_index = update_info.get("write_end_index", local_end_index)
                    new_k = update_info["new_k"]
                    new_v = update_info["new_v"]
                    
                    # Insert new key/value
                    if write_end_index > write_start_index and new_k.shape[1] == (write_end_index - write_start_index):
                        cache["k"][:, write_start_index:write_end_index] = new_k
                        cache["v"][:, write_start_index:write_end_index] = new_v

            # Update indices: do not roll back pointers during recomputation
            is_recompute = False if update_info is None else update_info.get("is_recompute", False)
            if not is_recompute:
                kv_cache[block_index]["global_end_index"].fill_(current_end)
                kv_cache[block_index]["local_end_index"].fill_(local_end_index)

    @torch.no_grad()
    def sf_l29_probe(self, h_sub, idx, kv_cache, crossattn_cache):
        """L29-probe (copy-judge experiment): re-run ONLY the final block on a token subset.

        h_sub [B, Lc, D] is the block input (a cached pre-L29 hidden for the probe rows), idx the
        rows' positions in the full chunk. Uses the probe_ctx captured by the immediately preceding
        forward (same e0/grid/context/current_start), the sparse attend-only self-attn path (RoPE at
        the true positions), and probe_nokv so NOTHING is written to the KV cache — the probe reads
        the cache exactly as step-0 left it (fresh active K/V + transplanted copy K/V + history).
        Returns the final-block output hidden [B, Lc, D] (same feature the route-layer head reads)."""
        ctx = SF_SPARSE.get("probe_ctx")
        assert ctx is not None, "sf_l29_probe: no probe_ctx captured (set SF_SPARSE['prel29_capture'])"
        old_idx = SF_SPARSE["idx"]
        SF_SPARSE["idx"] = idx
        SF_SPARSE["probe_nokv"] = True
        try:
            li = len(self.blocks) - 1
            x = self.blocks[li](
                h_sub, e=ctx["e0"], seq_lens=ctx["seq_lens"], grid_sizes=ctx["grid_sizes"],
                freqs=self.freqs, context=ctx["context"], context_lens=ctx["context_lens"],
                block_mask=ctx["block_mask"], kv_cache=kv_cache[li],
                crossattn_cache=crossattn_cache[li], current_start=ctx["current_start"],
                cache_start=ctx["cache_start"],
                sink_recache_after_switch=ctx["sink_recache_after_switch"])
            if isinstance(x, tuple):
                x = x[0]
            return x.detach()
        finally:
            SF_SPARSE["idx"] = old_idx
            SF_SPARSE["probe_nokv"] = False

    @torch.no_grad()
    def sf_prefix_probe(self, idx, kv_cache, crossattn_cache, depths):
        """Prefix probe (copy-judge depth sweep): run blocks 0..max(depths)-1 on a token subset,
        starting from the TRUE layer-0 input (the full patch embedding stashed by the preceding
        forward) — exact prefix computation, no stale substitutes. Sparse attend-only path with
        probe_nokv (RoPE at true positions, reads the cache exactly as step-0 left it, writes
        nothing). Returns {depth: hidden [B, Lc, D]} where depth d = output of block d-1."""
        ctx = SF_SPARSE.get("probe_ctx")
        xe = SF_SPARSE.get("x_embed")
        assert ctx is not None and xe is not None, "sf_prefix_probe: enable prel29_capture first"
        old_idx = SF_SPARSE["idx"]
        SF_SPARSE["idx"] = idx
        SF_SPARSE["probe_nokv"] = True
        out = {}
        try:
            x = xe.index_select(1, idx.to(xe.device))
            for li in range(max(depths)):
                x = self.blocks[li](
                    x, e=ctx["e0"], seq_lens=ctx["seq_lens"], grid_sizes=ctx["grid_sizes"],
                    freqs=self.freqs, context=ctx["context"], context_lens=ctx["context_lens"],
                    block_mask=ctx["block_mask"], kv_cache=kv_cache[li],
                    crossattn_cache=crossattn_cache[li], current_start=ctx["current_start"],
                    cache_start=ctx["cache_start"],
                    sink_recache_after_switch=ctx["sink_recache_after_switch"])
                if isinstance(x, tuple):
                    x = x[0]
                if (li + 1) in depths:
                    out[li + 1] = x.detach()
            # probe yields the model's committed estimate for the probed rows (patch-pixel space),
            # enabling the OBSERVATION |x-hat0_probe - x1| instead of a hidden-only judge.
            return out
        finally:
            SF_SPARSE["idx"] = old_idx
            SF_SPARSE["probe_nokv"] = False

    def _forward_inference(
        self,
        x,
        t,
        context,
        seq_len,
        clip_fea=None,
        y=None,
        kv_cache: dict = None,
        crossattn_cache: dict = None,
        current_start: int = 0,
        cache_start: int = 0,
        sink_recache_after_switch=False
    ):
        r"""
        Run the diffusion model with kv caching.
        See Algorithm 2 of CausVid paper https://arxiv.org/abs/2412.07772 for details.
        This function will be run for num_frame times.
        Process the latent frames one by one (1560 tokens each)

        Args:
            x (List[Tensor]):
                List of input video tensors, each with shape [C_in, F, H, W]
            t (Tensor):
                Diffusion timesteps tensor of shape [B]
            context (List[Tensor]):
                List of text embeddings each with shape [L, C]
            seq_len (`int`):
                Maximum sequence length for positional encoding
            clip_fea (Tensor, *optional*):
                CLIP image features for image-to-video mode
            y (List[Tensor], *optional*):
                Conditional video inputs for image-to-video mode, same shape as x

        Returns:
            List[Tensor]:
                List of denoised video tensors with original input shapes [C_out, F, H / 8, W / 8]
        """

        if self.model_type == 'i2v':
            assert clip_fea is not None and y is not None
        # params
        device = self.patch_embedding.weight.device
        if self.freqs.device != device:
            self.freqs = self.freqs.to(device)

        if y is not None:
            x = [torch.cat([u, v], dim=0) for u, v in zip(x, y)]
        
        # print(f"x.device: {x[0].device}, t.device: {t.device}, context.device: {context.device}, seq_len: {seq_len}")

        # embeddings
        x = [self.patch_embedding(u.unsqueeze(0)) for u in x]
        # print("patch embedding done")
        grid_sizes = torch.stack(
            [torch.tensor(u.shape[2:], dtype=torch.long) for u in x])
        x = [u.flatten(2).transpose(1, 2) for u in x]
        seq_lens = torch.tensor([u.size(1) for u in x], dtype=torch.long)
        assert seq_lens.max() <= seq_len
        x = torch.cat(x)
        # cascade: tag each block's self_attn with its layer id (for step-0 mass capture)
        # and, when refining, keep only the active tokens so the whole DiT runs on the subset.
        for _i, _blk in enumerate(self.blocks):
            _blk.self_attn._sf_layer = _i
        _sf_full_L = x.shape[1]
        _sf_idx = SF_SPARSE["idx"]
        # prefix-probe: stash the FULL patch embedding (all tokens incl. the sparse-skipped ones)
        # so sf_prefix_probe can later run blocks 0..K-1 on any token subset from the TRUE layer-0
        # input (fresh noisy latent) — the one depth where no stale substitute is needed.
        if SF_SPARSE.get("prel29_capture"):
            SF_SPARSE["x_embed"] = x.detach()
        if _sf_idx is not None:
            x = x.index_select(1, _sf_idx.to(x.device))
        # FASTSPARSE (SF_FASTSPARSE=1): hoist the sparse-path per-block constants to ONE
        # computation + ONE device sync per forward (the per-block local_end_index.item()
        # sync was 30x1.25ms = the dominant eager launch floor; see TPROF 2026-08-19).
        if _sf_idx is not None and kv_cache is not None \
                and not SF_SPARSE.get("ctx_ext"):
            _fs_ = int(math.prod([int(v) for v in grid_sizes[0][1:].tolist()]))
            _csf_ = current_start // _fs_
            _hd_ = self.dim // self.num_heads
            _idxd_ = _sf_idx.to(x.device)
            _fq_ = causal_rope_freqs(grid_sizes, self.freqs, _csf_, self.num_heads,
                                     _hd_, x.device)[_idxd_].unsqueeze(0)
            _lend_ = int(kv_cache[0]["local_end_index"].item())
            _Lf_ = int(grid_sizes[0][0].item()) * _fs_
            _fqf_ = _fq_.reshape(_fq_.shape[1], -1)
            SF_SPARSE["ctx"] = {"fq": _fq_, "lend": _lend_, "slots": (_lend_ - _Lf_) + _idxd_,
                                "cos": _fqf_.real.float().contiguous(),
                                "sin": _fqf_.imag.float().contiguous()}
        elif not SF_SPARSE.get("ctx_ext"):
            SF_SPARSE.pop("ctx", None)
        SF_SPARSE.pop("dctx", None)
        """
        torch.cat([
            torch.cat([u, u.new_zeros(1, seq_len - u.size(1), u.size(2))],
                      dim=1) for u in x
        ])
        """

        # time embeddings
        # with amp.autocast(dtype=torch.float32):
        e = self.time_embedding(
            sinusoidal_embedding_1d(self.freq_dim, t.flatten()).type_as(x))
        e0 = self.time_projection(e).unflatten(
            1, (6, self.dim)).unflatten(dim=0, sizes=t.shape)
        # assert e.dtype == torch.float32 and e0.dtype == torch.float32
        # print("time embedding done")
        # context
        context_lens = None
        context = self.text_embedding(
            torch.stack([
                torch.cat(
                    [u, u.new_zeros(self.text_len - u.size(0), u.size(1))])
                for u in context
            ]))
        # print("text embedding done")
        if clip_fea is not None:
            context_clip = self.img_emb(clip_fea)  # bs x 257 x dim
            context = torch.concat([context_clip, context], dim=1)

        # arguments
        kwargs = dict(
            e=e0,
            seq_lens=seq_lens,
            grid_sizes=grid_sizes,
            freqs=self.freqs,
            context=context,
            context_lens=context_lens,
            block_mask=self.block_mask,
            sink_recache_after_switch=sink_recache_after_switch
        )
        # print("kwargs done")
        def create_custom_forward(module):
            def custom_forward(*inputs, **kwargs):
                return module(*inputs, **kwargs)
            return custom_forward

        cache_update_infos = []  # Collect cache update info for all blocks
        _route_layer = SF_SPARSE.get("route_layer", -1) if SF_SPARSE.get("route_capture") else -1
        # L29-probe: stash the final-block call context so sf_l29_probe can replay ONLY that block
        # on a token subset after this forward returns (kv_cache/crossattn_cache passed at probe time).
        if SF_SPARSE.get("prel29_capture"):
            SF_SPARSE["probe_ctx"] = {
                "e0": e0, "seq_lens": seq_lens, "grid_sizes": grid_sizes,
                "context": context, "context_lens": context_lens, "block_mask": self.block_mask,
                "current_start": current_start, "cache_start": cache_start,
                "sink_recache_after_switch": sink_recache_after_switch,
                "e_head": e.unflatten(dim=0, sizes=t.shape).unsqueeze(2).detach()}
        # Adaptive-cascade sparse refinement must NOT gradient-checkpoint: the token subset (SF_SPARSE
        # ["idx"]) is a module-global reset before backward, so a checkpoint recompute would take the
        # dense path on a subset-sized x and crash. The aux rollout sets no_checkpoint for all its
        # forwards; this gate is checked at the exact same site so it is FSDP-object-identity robust.
        _no_ckpt = bool(SF_SPARSE.get("no_checkpoint"))
        for block_index, block in enumerate(self.blocks):
            # print(f"block_index: {block_index}")
            if torch.is_grad_enabled() and self.gradient_checkpointing and not _no_ckpt:
                kwargs.update(
                    {
                        "kv_cache": kv_cache[block_index],
                        "current_start": current_start,
                        "cache_start": cache_start
                    }
                )
                # print(f"forward checkpointing")
                result = torch.utils.checkpoint.checkpoint(
                    create_custom_forward(block),
                    x, **kwargs,
                    use_reentrant=False,
                )
                # Handle the result
                if kv_cache is not None and isinstance(result, tuple):
                    x, block_cache_update_info = result
                    cache_update_infos.append((block_index, block_cache_update_info))
                    # Extract base info for subsequent blocks (without concrete cache update details)
                    cache_update_info = block_cache_update_info[:2]  # (current_end, local_end_index)
                else:
                    x = result
            else:
                kwargs.update(
                    {
                        "kv_cache": kv_cache[block_index],
                        "crossattn_cache": crossattn_cache[block_index],
                        "current_start": current_start,
                        "cache_start": cache_start
                    }
                )
                # print(f"forward no checkpointing")
                result = block(x, **kwargs)
                # Handle the result
                if kv_cache is not None and isinstance(result, tuple):
                    x, block_cache_update_info = result
                    cache_update_infos.append((block_index, block_cache_update_info))
                    # Extract base info for subsequent blocks (without concrete cache update details)
                    cache_update_info = block_cache_update_info[:2]  # (current_end, local_end_index)
                else:
                    x = result
            # adaptive-cascade router hook: capture the route-layer hidden on the step-0 forward.
            # step-0 SPARSE (copy tokens skipped) — scatter active rows into a full-length buffer
            # (zeros at copy rows; the pipeline backfills them from the previous chunk's hidden).
            if _route_layer >= 0 and block_index == _route_layer:
                if _sf_idx is None:
                    SF_SPARSE["route_hidden"] = x.detach()
                else:
                    _fh = x.new_zeros(x.shape[0], _sf_full_L, x.shape[2])
                    _fh.index_copy_(1, _sf_idx.to(x.device), x.detach())
                    SF_SPARSE["route_hidden"] = _fh
            # layer-exit oracle (SF_LAYER_ORACLE="6,12,..."): apply the final head to the running
            # hidden at chosen layers during a FULL forward -> per-layer early-exit flow prediction.
            import os as _os_lo
            # temporal-pair copy judge (SF_CLPF): capture the depth-2 hidden (output of block 1) so
            # the pipeline can pair the CLEAN pass's shallow feature with the next chunk's step-0
            # shallow feature. Scatter to full length when the forward is sparse.
            if SF_SPARSE.get("d2_capture") and block_index == 1:
                if _sf_idx is None:
                    SF_SPARSE["d2_hidden"] = x.detach()
                else:
                    _dh2 = x.new_zeros(x.shape[0], _sf_full_L, x.shape[2])
                    _dh2.index_copy_(1, _sf_idx.to(x.device), x.detach())
                    SF_SPARSE["d2_hidden"] = _dh2
            # L29-probe: capture the INPUT to the final block (= output of block N-2), scattered to
            # full length (zeros at skipped rows) so the pipeline can maintain per-row hidden caches.
            if SF_SPARSE.get("prel29_capture") and block_index == len(self.blocks) - 2:
                if _sf_idx is None:
                    SF_SPARSE["prel29"] = x.detach()
                else:
                    _ph = x.new_zeros(x.shape[0], _sf_full_L, x.shape[2])
                    _ph.index_copy_(1, _sf_idx.to(x.device), x.detach())
                    SF_SPARSE["prel29"] = _ph
        # log_gpu_memory(f"in _forward_inference: {x[0].device}")
        # After all blocks are processed, apply cache updates in a single pass
        if kv_cache is not None and cache_update_infos:
            self._apply_cache_updates(kv_cache, cache_update_infos)

        # head
        x = self.head(x, e.unflatten(dim=0, sizes=t.shape).unsqueeze(2))
        if _sf_idx is not None:
            # scatter refined tokens back into a full-length buffer (zeros elsewhere); the
            # pipeline overwrites only the active positions and keeps the frozen tokens.
            full = x.new_zeros(x.shape[0], _sf_full_L, x.shape[2])
            full.index_copy_(1, _sf_idx.to(x.device), x)
            x = full
        # unpatchify
        x = self.unpatchify(x, grid_sizes)
        return torch.stack(x)

    def _forward_train(
        self,
        x,
        t,
        context,
        seq_len,
        clean_x=None,
        aug_t=None,
        clip_fea=None,
        y=None,
    ):
        r"""
        Forward pass through the diffusion model

        Args:
            x (List[Tensor]):
                List of input video tensors, each with shape [C_in, F, H, W]
            t (Tensor):
                Diffusion timesteps tensor of shape [B]
            context (List[Tensor]):
                List of text embeddings each with shape [L, C]
            seq_len (`int`):
                Maximum sequence length for positional encoding
            clip_fea (Tensor, *optional*):
                CLIP image features for image-to-video mode
            y (List[Tensor], *optional*):
                Conditional video inputs for image-to-video mode, same shape as x

        Returns:
            List[Tensor]:
                List of denoised video tensors with original input shapes [C_out, F, H / 8, W / 8]
        """
        pass
        raise NotImplementedError()
    
        if self.model_type == 'i2v':
            assert clip_fea is not None and y is not None
        # params
        device = self.patch_embedding.weight.device
        if self.freqs.device != device:
            self.freqs = self.freqs.to(device)

        # Construct blockwise causal attn mask
        if self.block_mask is None:
            if clean_x is not None:
                if self.independent_first_frame:
                    raise NotImplementedError()
                else:
                    self.block_mask = self._prepare_teacher_forcing_mask(
                        device, num_frames=x.shape[2],
                        frame_seqlen=x.shape[-2] * x.shape[-1] // (self.patch_size[1] * self.patch_size[2]),
                        num_frame_per_block=self.num_frame_per_block
                    )
            else:
                if self.independent_first_frame:
                    self.block_mask = self._prepare_blockwise_causal_attn_mask_i2v(
                        device, num_frames=x.shape[2],
                        frame_seqlen=x.shape[-2] * x.shape[-1] // (self.patch_size[1] * self.patch_size[2]),
                        num_frame_per_block=self.num_frame_per_block,
                        local_attn_size=self.local_attn_size
                    )
                else:
                    self.block_mask = self._prepare_blockwise_causal_attn_mask(
                        device, num_frames=x.shape[2],
                        frame_seqlen=x.shape[-2] * x.shape[-1] // (self.patch_size[1] * self.patch_size[2]),
                        num_frame_per_block=self.num_frame_per_block,
                        local_attn_size=self.local_attn_size
                    )

        if y is not None:
            x = [torch.cat([u, v], dim=0) for u, v in zip(x, y)]

        # embeddings
        x = [self.patch_embedding(u.unsqueeze(0)) for u in x]

        grid_sizes = torch.stack(
            [torch.tensor(u.shape[2:], dtype=torch.long) for u in x])
        x = [u.flatten(2).transpose(1, 2) for u in x]

        seq_lens = torch.tensor([u.size(1) for u in x], dtype=torch.long)
        assert seq_lens.max() <= seq_len
        x = torch.cat([
            torch.cat([u, u.new_zeros(1, seq_lens[0] - u.size(1), u.size(2))],
                      dim=1) for u in x
        ])

        # time embeddings
        # with amp.autocast(dtype=torch.float32):
        e = self.time_embedding(
            sinusoidal_embedding_1d(self.freq_dim, t.flatten()).type_as(x))
        e0 = self.time_projection(e).unflatten(
            1, (6, self.dim)).unflatten(dim=0, sizes=t.shape)
        # assert e.dtype == torch.float32 and e0.dtype == torch.float32

        # context
        context_lens = None
        context = self.text_embedding(
            torch.stack([
                torch.cat(
                    [u, u.new_zeros(self.text_len - u.size(0), u.size(1))])
                for u in context
            ]))

        if clip_fea is not None:
            context_clip = self.img_emb(clip_fea)  # bs x 257 x dim
            context = torch.concat([context_clip, context], dim=1)

        if clean_x is not None:
            clean_x = [self.patch_embedding(u.unsqueeze(0)) for u in clean_x]
            clean_x = [u.flatten(2).transpose(1, 2) for u in clean_x]

            seq_lens_clean = torch.tensor([u.size(1) for u in clean_x], dtype=torch.long)
            assert seq_lens_clean.max() <= seq_len
            clean_x = torch.cat([
                torch.cat([u, u.new_zeros(1, seq_lens_clean[0] - u.size(1), u.size(2))], dim=1) for u in clean_x
            ])

            x = torch.cat([clean_x, x], dim=1)
            if aug_t is None:
                aug_t = torch.zeros_like(t)
            e_clean = self.time_embedding(
                sinusoidal_embedding_1d(self.freq_dim, aug_t.flatten()).type_as(x))
            e0_clean = self.time_projection(e_clean).unflatten(
                1, (6, self.dim)).unflatten(dim=0, sizes=t.shape)
            e0 = torch.cat([e0_clean, e0], dim=1)

        # arguments
        kwargs = dict(
            e=e0,
            seq_lens=seq_lens,
            grid_sizes=grid_sizes,
            freqs=self.freqs,
            context=context,
            context_lens=context_lens,
            block_mask=self.block_mask)

        def create_custom_forward(module):
            def custom_forward(*inputs, **kwargs):
                return module(*inputs, **kwargs)
            return custom_forward

        for block in self.blocks:
            if torch.is_grad_enabled() and self.gradient_checkpointing:
                x = torch.utils.checkpoint.checkpoint(
                    create_custom_forward(block),
                    x, **kwargs,
                    use_reentrant=False,
                )
            else:
                x = block(x, **kwargs)
        if clean_x is not None:
            x = x[:, x.shape[1] // 2:]

        # head
        x = self.head(x, e.unflatten(dim=0, sizes=t.shape).unsqueeze(2))

        # unpatchify
        x = self.unpatchify(x, grid_sizes)
        return torch.stack(x)

    def forward(
        self,
        *args,
        **kwargs
    ):
        if kwargs.get('kv_cache', None) is not None:
            return self._forward_inference(*args, **kwargs)
        else:
            return self._forward_train(*args, **kwargs)

    def unpatchify(self, x, grid_sizes):
        r"""
        Reconstruct video tensors from patch embeddings.

        Args:
            x (List[Tensor]):
                List of patchified features, each with shape [L, C_out * prod(patch_size)]
            grid_sizes (Tensor):
                Original spatial-temporal grid dimensions before patching,
                    shape [B, 3] (3 dimensions correspond to F_patches, H_patches, W_patches)

        Returns:
            List[Tensor]:
                Reconstructed video tensors with shape [C_out, F, H / 8, W / 8]
        """

        c = self.out_dim
        out = []
        for u, v in zip(x, grid_sizes.tolist()):
            u = u[:math.prod(v)].view(*v, *self.patch_size, c)
            u = torch.einsum('fhwpqrc->cfphqwr', u)
            u = u.reshape(c, *[i * j for i, j in zip(v, self.patch_size)])
            out.append(u)
        return out

    def init_weights(self):
        r"""
        Initialize model parameters using Xavier initialization.
        """

        # basic init
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

        # init embeddings
        nn.init.xavier_uniform_(self.patch_embedding.weight.flatten(1))
        for m in self.text_embedding.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=.02)
        for m in self.time_embedding.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=.02)

        # init output layer
        nn.init.zeros_(self.head.head.weight)
