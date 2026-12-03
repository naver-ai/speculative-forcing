# Adopted from https://github.com/guandeh17/Self-Forcing
# SPDX-License-Identifier: Apache-2.0
import argparse
import torch
import os
import glob as _glob
from omegaconf import OmegaConf
from tqdm import tqdm
from torchvision import transforms
from torchvision.io import write_video
from einops import rearrange
import torch.distributed as dist
from torch.utils.data import DataLoader, SequentialSampler
from torch.utils.data.distributed import DistributedSampler

from pipeline import (
    CausalInferencePipeline,
)
from utils.dataset import TextDataset
from utils.misc import set_seed

from utils.memory import gpu, get_cuda_free_memory_gb, DynamicSwapInstaller, log_gpu_memory

parser = argparse.ArgumentParser()
parser.add_argument("--config_path", type=str, help="Path to the config file")
args = parser.parse_args()

config = OmegaConf.load(args.config_path)

# Initialize distributed inference
if "LOCAL_RANK" in os.environ:
    os.environ["NCCL_CROSS_NIC"] = "1"
    os.environ["NCCL_DEBUG"] = os.environ.get("NCCL_DEBUG", "INFO")
    os.environ["NCCL_TIMEOUT"] = os.environ.get("NCCL_TIMEOUT", "1800")

    local_rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", str(local_rank)))

    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")

    if not dist.is_initialized():
        dist.init_process_group(
            backend="nccl",
            rank=rank,
            world_size=world_size,
            timeout=torch.distributed.constants.default_pg_timeout,
        )
    set_seed(config.seed + local_rank)
    config.distributed = True  # Mark as distributed for pipeline
    if rank == 0:
        print(f"[Rank {rank}] Initialized distributed processing on device {device}")
else:
    local_rank = 0
    rank = 0
    device = torch.device("cuda")
    set_seed(config.seed)
    config.distributed = False  # Mark as non-distributed
    print(f"Single GPU mode on device {device}")

print(f'Free VRAM {get_cuda_free_memory_gb(device)} GB')
low_memory = get_cuda_free_memory_gb(device) < 40
low_memory = True

torch.set_grad_enabled(False)

# Bit-reproducible mode: pins kernel selection, atomics and TF32.
# SF_DET_NOISE alone was not enough (measured: 60% -> 88% identical pixels). The rest of the
# difference comes from cuDNN/cuBLAS picking a different algorithm per run: a token sitting at
# the routing threshold flips tier on that tiny numeric difference and the rollout diverges
# from there. Slightly slower, so enable it only for reproduction runs.
if os.environ.get("SF_DETERMINISTIC"):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try: torch.use_deterministic_algorithms(True, warn_only=True)
    except Exception as _e: print("[det] use_deterministic_algorithms:", _e, flush=True)
    print("[det] deterministic kernels ON (cudnn.deterministic / TF32 off)", flush=True)


# Initialize pipeline
# Note: checkpoint loading is now handled inside the pipeline __init__ method
pipeline = CausalInferencePipeline(config, device=device)

# Load generator checkpoint
if config.generator_ckpt:
    state_dict = torch.load(config.generator_ckpt, map_location="cpu")
    if "generator" in state_dict or "generator_ema" in state_dict:
        raw_gen_state_dict = state_dict["generator_ema" if config.use_ema else "generator"]
    elif "model" in state_dict:
        raw_gen_state_dict = state_dict["model"]
    else:
        raise ValueError(f"Generator state dict not found in {config.generator_ckpt}")
    if config.use_ema:
        def _clean_key(name: str) -> str:
            """Remove FSDP / checkpoint wrapper prefixes from parameter names."""
            name = name.replace("_fsdp_wrapped_module.", "")
            return name

        cleaned_state_dict = { _clean_key(k): v for k, v in raw_gen_state_dict.items() }
        missing, unexpected = pipeline.generator.load_state_dict(cleaned_state_dict, strict=False)
        if local_rank == 0:
            if len(missing) > 0:
                print(f"[Warning] {len(missing)} parameters are missing when loading checkpoint: {missing[:8]} ...")
            if len(unexpected) > 0:
                print(f"[Warning] {len(unexpected)} unexpected parameters encountered when loading checkpoint: {unexpected[:8]} ...")
    else:
        pipeline.generator.load_state_dict(raw_gen_state_dict)

# --------------------------- LoRA support (optional) ---------------------------
from utils.lora_utils import configure_lora_for_model
import peft

pipeline.is_lora_enabled = False
if getattr(config, "adapter", None) and configure_lora_for_model is not None:
    if local_rank == 0:
        print(f"LoRA enabled with config: {config.adapter}")
        print("Applying LoRA to generator (inference)...")
    # 在加载基础权重后，对 generator 的 transformer 模型应用 LoRA 包装
    pipeline.generator.model = configure_lora_for_model(
        pipeline.generator.model,
        model_name="generator",
        lora_config=config.adapter,
        is_main_process=(local_rank == 0),
    )

    # 加载 LoRA 权重（如果提供了 lora_ckpt）
    lora_ckpt_path = getattr(config, "lora_ckpt", None)
    if lora_ckpt_path:
        if local_rank == 0:
            print(f"Loading LoRA checkpoint from {lora_ckpt_path}")
        lora_checkpoint = torch.load(lora_ckpt_path, map_location="cpu")
        # 兼容包含 `generator_lora` 键或直接是 LoRA state dict 两种格式
        if isinstance(lora_checkpoint, dict) and "generator_lora" in lora_checkpoint:
            peft.set_peft_model_state_dict(pipeline.generator.model, lora_checkpoint["generator_lora"])  # type: ignore
        else:
            peft.set_peft_model_state_dict(pipeline.generator.model, lora_checkpoint)  # type: ignore
        if local_rank == 0:
            print("LoRA weights loaded for generator")
    else:
        if local_rank == 0:
            print("No LoRA checkpoint specified; using base weights with LoRA adapters initialized")

    pipeline.is_lora_enabled = True

    # SF_LORA_MERGE=1: fold LoRA (rank 256, 300 Linears) into the base weights. Removes the peft
    # per-Linear python wrapper + 2 extra GEMMs per Linear per forward — the measured eager-dispatch
    # floor (aten::mm/addmm self-CPU ~26 ms per sparse forward). Not bit-identical to runtime-added
    # LoRA (bf16 rounding) — TIERS drift must be verified before adopting.
    pipeline.generator.model = pipeline.generator.model.merge_and_unload()
    if local_rank == 0:
        print("[LORA_MERGE] adapters merged into base weights", flush=True)


pipeline = pipeline.to(dtype=torch.bfloat16)
if low_memory:
    DynamicSwapInstaller.install_model(pipeline.text_encoder, device=device)
pipeline.generator.to(device=device)
pipeline.vae.to(device=device)

extended_prompt_path = config.data_path
dataset = TextDataset(prompt_path=config.data_path, extended_prompt_path=extended_prompt_path)
num_prompts = len(dataset)
print(f"Number of prompts: {num_prompts}")

if dist.is_initialized():
    sampler = DistributedSampler(dataset, shuffle=False, drop_last=True)
else:
    sampler = SequentialSampler(dataset)
dataloader = DataLoader(dataset, batch_size=1, sampler=sampler, num_workers=0, drop_last=False)

# Create output directory (only on main process to avoid race conditions)
if local_rank == 0:
    os.makedirs(config.output_folder, exist_ok=True)

if dist.is_initialized():
    dist.barrier()


def encode(self, videos: torch.Tensor) -> torch.Tensor:
    device, dtype = videos[0].device, videos[0].dtype
    scale = [self.mean.to(device=device, dtype=dtype),
             1.0 / self.std.to(device=device, dtype=dtype)]
    output = [
        self.model.encode(u.unsqueeze(0), scale).float().squeeze(0)
        for u in videos
    ]

    output = torch.stack(output, dim=0)
    return output


for i, batch_data in tqdm(enumerate(dataloader), disable=(local_rank != 0)):
    idx = batch_data['idx'].item()

    # For DataLoader batch_size=1, the batch_data is already a single item, but in a batch container
    # Unpack the batch data for convenience
    if isinstance(batch_data, dict):
        batch = batch_data
    elif isinstance(batch_data, list):
        batch = batch_data[0]  # First (and only) item in the batch

    all_video = []
    num_generated_frames = 0                    # generated latent frames, for the FPS line

    # For text-to-video, batch is just the text prompt
    prompt = batch['prompts'][0]
    extended_prompt = batch['extended_prompts'][0] if 'extended_prompts' in batch else None
    if extended_prompt is not None:
        prompts = [extended_prompt] * config.num_samples
    else:
        prompts = [prompt] * config.num_samples

    # per-prompt reseed so the INITIAL noise is independent of routing history. Without this,
    # sampled_noise is drawn from the evolving global RNG, which the graded cascade advances by a
    # routing-dependent amount (early-break skips torch.randn_like), so a config with aggressive
    # routing (e.g. eps25 oracle_sm) shifts the noise of all *subsequent* prompts. Reseeding here
    # (config.seed + idx) makes every config share identical per-prompt initial noise. Env-gated.
    if os.environ.get("SF_RESEED_PP"):
        set_seed(config.seed + idx)
    _sf_hw = [int(x) for x in os.environ.get("SF_LATENT_HW", "60,104").split(",")]
    # Expose the prompt index to the pipeline: SF_DET_NOISE keys the noise on it.
    os.environ["SF_PROMPT_IDX"] = str(idx)
    _shape = [config.num_samples, config.num_output_frames, 16, _sf_hw[0], _sf_hw[1]]
    sampled_noise = torch.randn(_shape, device=device, dtype=torch.bfloat16)

    print("sampled_noise.device", sampled_noise.device)
    # print("initial_latent.device", initial_latent.device)
    print("prompts", prompts)
    # Generate 81 frames
    # print('sampled_noise.shape', sampled_noise.shape, 'prompts', prompts)
    # print('pipeline.generator', pipeline.generator)
    # print('pipeline.text_encoder', pipeline.text_encoder)
    # print('pipeline.vae', pipeline.vae)

    # analysis dump: give each prompt its own subfolder (mirrors SF's {sample}/ layout)
    # so per-chunk s{k}/mass dumps from different prompts don't collide on the same start frames.
    _sf_an_base = os.environ.get("SF_ANALYZE_OUT_BASE") or os.environ.get("SF_ANALYZE_OUT")
    if _sf_an_base:
        os.environ["SF_ANALYZE_OUT_BASE"] = _sf_an_base
        os.environ["SF_ANALYZE_OUT"] = os.path.join(_sf_an_base, f"{idx:04d}")
    # shard: "N,R" -> this process handles only prompts with idx % N == R.
    # idx stays numbered against the full list, so sharding does not shift output names.
    _sh = os.environ.get("SF_IDX_MOD")
    if _sh:
        _n, _r = (int(x) for x in _sh.split(","))
        if idx % _n != _r: continue
    # SF_IDX_LIST="12,13,25" runs only those indices. The prompt file is left as-is, so each
    # prompt keeps the index (and therefore the seed) it has in the full list.
    _il = os.environ.get("SF_IDX_LIST")
    if _il and idx not in {int(x) for x in _il.split(",")}: continue
    # resume: skip prompts already fully generated (mp4 exists) so a restarted shard after an
    # OOM/crash on a shared GPU does not redo completed work. idx numbering preserved => no collision.
    if os.environ.get("SF_RESUME") and _glob.glob(os.path.join(config.output_folder, f"rank*-{idx}-0*.mp4")):
        print(f"[resume] idx {idx} already done, skip", flush=True)
        continue
    # per-prompt subdirectory for the training dump (so need/hid files of different
    # prompts with identical chunk start frames do not collide)
    for _v in ("SF_HID_DUMP",):
        _b = os.environ.get(_v + "_BASE") or os.environ.get(_v)
        if _b:
            os.environ[_v + "_BASE"] = _b
            os.environ[_v] = os.path.join(_b, f"{idx:04d}")

    import time as _time
    torch.cuda.synchronize(); _t0 = _time.time()
    video, latents = pipeline.inference(
        noise=sampled_noise,
        text_prompts=prompts,
        return_latents=True,
        low_memory=low_memory,
        profile=False,
    )
    torch.cuda.synchronize()
    _gen = _time.time() - _t0
    _nf = video.shape[1]
    print(f"[TIMING] generate {_nf} frames in {_gen:.2f}s -> {_nf / _gen:.2f} FPS (incl VAE decode)")
    try:
        from pipeline.causal_inference import SF_TIERS
        if SF_TIERS:
            print(f"[TIERS] {SF_TIERS}")
    except Exception:
        pass
    if os.environ.get("SF_NO_DECODE"):
        num_generated_frames += latents.shape[1]     # throughput pass: no decode, no write
        continue
    current_video = rearrange(video, 'b t c h w -> b t h w c').cpu()
    all_video.append(current_video)
    num_generated_frames += latents.shape[1]

    # Final output video
    video = 255.0 * torch.cat(all_video, dim=1)

    # Clear VAE cache
    pipeline.vae.model.clear_cache()

    if dist.is_initialized():
        rank = dist.get_rank()
    else:
        rank = 0

    # Save the video if the current prompt is not a dummy prompt
    if idx < num_prompts:
        # Determine model type for filename
        if hasattr(pipeline, 'is_lora_enabled') and pipeline.is_lora_enabled:
            model_type = "lora"
        elif getattr(config, 'use_ema', False):
            model_type = "ema"
        else:
            model_type = "regular"
            
        for seed_idx in range(config.num_samples):
            # All processes save their videos
            if config.save_with_index:
                output_path = os.path.join(config.output_folder, f'rank{rank}-{idx}-{seed_idx}_{model_type}.mp4')
            else:
                output_path = os.path.join(config.output_folder, f'rank{rank}-{prompt[:100]}-{seed_idx}.mp4')
            write_video(output_path, video[seed_idx], fps=16)

    if config.inference_iter != -1 and i >= config.inference_iter:
        break
if dist.is_initialized():
    dist.destroy_process_group()