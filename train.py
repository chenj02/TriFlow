#!/usr/bin/env python3
"""
Clean Z-Image TriFlow Training Script (FSDP2).

Trains a single ZImageTransformer2DModel across three disjoint time intervals:
  - [0, 1] (`t`):       Consistency Model (CM) loss with DDE + DMD optimization
  - [1, 2] (`2 - t`):   Real Flow Matching (FM) anchor loss (frozen teacher CFG)
  - [2, 3] (`2 + t`):   Fake score loss (on off-policy student [0, 1] predictions)

Launch with `torchrun` (see `scripts/train.sh`).
"""

import argparse
import gc
import json
import logging
import math
import os
import random
import shutil
import time
from datetime import datetime
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.distributed as dist
from PIL import Image
from torch.distributed.checkpoint.state_dict import (
    StateDictOptions,
    get_model_state_dict,
    get_optimizer_state_dict,
    set_model_state_dict,
    set_optimizer_state_dict,
)
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
from torch.distributed.tensor import DTensor
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import ConcatDataset, DataLoader
from torch.utils.data.distributed import DistributedSampler
from tqdm.auto import tqdm

from diffusers import AutoencoderKL, FlowMatchEulerDiscreteScheduler
from diffusers.optimization import get_scheduler
from transformers import AutoTokenizer, Qwen3ForCausalLM

from src.data import ImageBatchSampler, ZImageDataset
from src.loss import TriFlowLoss
from src.models import (
    FLASH_ATTN_2_AVAILABLE,
    FLASH_ATTN_3_AVAILABLE,
    SAGE_ATTENTION_AVAILABLE,
    ZImageTransformer2DModel,
)
from src.sampler import (
    cm_sampler,
    create_grid,
    create_text_image,
    decode_latents,
    fm_sampler,
    tensor_to_pil,
)


logging.basicConfig(
    format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
    datefmt="%m/%d/%Y %H:%M:%S",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)

STATE_DICT_SAVE_OPTS = StateDictOptions(full_state_dict=True, cpu_offload=True)
STATE_DICT_LOAD_OPTS = StateDictOptions(full_state_dict=True, broadcast_from_rank0=True)


# ==================== Distributed & Utility Helpers ====================


def sync_distributed():
    if dist.is_available() and dist.is_initialized():
        dist.barrier()


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def parse_list_arg(arg: Optional[str]) -> List[Optional[str]]:
    if arg is None:
        return [None]
    arg = arg.strip()
    if arg.startswith("["):
        return json.loads(arg)
    return [arg]


def log_to_file(output_dir: str, message: str, is_main_process: bool = True):
    if not is_main_process or not output_dir:
        return
    os.makedirs(output_dir, exist_ok=True)
    log_path = os.path.join(output_dir, "train_log.txt")
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(f"[{timestamp}] {message}\n")


def publish_local_dir(local_dir: str, final_dir: str):
    """Move or copy a locally staged directory to its final output location."""
    if os.path.abspath(local_dir) == os.path.abspath(final_dir):
        return
    os.makedirs(os.path.dirname(final_dir), exist_ok=True)
    if os.path.exists(final_dir):
        shutil.rmtree(final_dir)
    shutil.copytree(local_dir, final_dir)
    shutil.rmtree(local_dir, ignore_errors=True)


# ==================== Prompt & Weight Helpers ====================


def encode_prompt(
    prompt: Union[str, List[str]],
    device: torch.device,
    text_encoder,
    tokenizer,
    max_sequence_length: int = 512,
) -> List[torch.Tensor]:
    if isinstance(prompt, str):
        prompt = [prompt]
    formatted = []
    for item in prompt:
        messages = [{"role": "user", "content": item}]
        formatted.append(
            tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=True,
            )
        )
    text_inputs = tokenizer(
        formatted,
        padding="max_length",
        max_length=max_sequence_length,
        truncation=True,
        return_tensors="pt",
    )
    input_ids = text_inputs.input_ids.to(device)
    prompt_masks = text_inputs.attention_mask.to(device).bool()
    hidden = text_encoder(
        input_ids=input_ids,
        attention_mask=prompt_masks,
        output_hidden_states=True,
    ).hidden_states[-2]
    return [hidden[i][prompt_masks[i]] for i in range(len(hidden))]


def load_precomputed_prompt_embed(path: str) -> torch.Tensor:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(payload, dict):
        for key in ("prompt_embeds", "negative_prompt_embeds", "text_embed", "text_embeds"):
            if key in payload:
                return payload[key]
        raise KeyError(f"No prompt embedding tensor found in {path}.")
    if torch.is_tensor(payload):
        return payload
    raise TypeError(f"Unsupported prompt embedding payload type in {path}: {type(payload)}")


def save_precomputed_prompt_embed(path: str, prompt: str, prompt_embed: torch.Tensor):
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    tmp_path = f"{path}.tmp"
    torch.save({"prompt": prompt, "prompt_embeds": prompt_embed.detach().cpu()}, tmp_path)
    os.replace(tmp_path, path)


def load_transformer_state_dict(path: str) -> Dict[str, torch.Tensor]:
    """Load a student transformer state dict from a file or checkpoint directory."""
    if os.path.isdir(path):
        candidate = os.path.join(path, "student.pt")
        if not os.path.exists(candidate):
            raise FileNotFoundError(f"Expected student.pt inside directory {path}")
        path = candidate
    if path.endswith(".safetensors"):
        from safetensors.torch import load_file
        state_dict = load_file(path)
    else:
        state_dict = torch.load(path, map_location="cpu")
    if isinstance(state_dict, dict) and "state_dict" in state_dict:
        state_dict = state_dict["state_dict"]
    return state_dict


# ==================== FSDP2 Sharding & Checkpointing ====================


def apply_fsdp2_to_transformer(
    model: ZImageTransformer2DModel,
    fsdp_mesh,
    param_dtype: torch.dtype = torch.bfloat16,
    reduce_dtype: torch.dtype = torch.float32,
    use_mp_policy: bool = False,
):
    fsdp_kwargs = {
        "mesh": fsdp_mesh,
        "reshard_after_forward": True,
    }
    if use_mp_policy:
        fsdp_kwargs["mp_policy"] = MixedPrecisionPolicy(
            param_dtype=param_dtype,
            reduce_dtype=reduce_dtype,
        )
    for layer in model.layers:
        fully_shard(layer, **fsdp_kwargs)
    for layer in model.noise_refiner:
        fully_shard(layer, **fsdp_kwargs)
    for layer in model.context_refiner:
        fully_shard(layer, **fsdp_kwargs)
    fully_shard(model.t_embedder, **fsdp_kwargs)
    fully_shard(model, **fsdp_kwargs)
    return model


def apply_fsdp2_to_text_encoder(text_encoder, fsdp_mesh):
    """Shard only internal Qwen layers so `output_hidden_states=True` stays valid."""
    fsdp_kwargs = {"mesh": fsdp_mesh, "reshard_after_forward": True}
    if hasattr(text_encoder, "model") and hasattr(text_encoder.model, "layers"):
        for layer in text_encoder.model.layers:
            fully_shard(layer, **fsdp_kwargs)
    return text_encoder


def save_checkpoint(
    model,
    ema_params,
    optimizer,
    lr_scheduler,
    step: int,
    checkpoint_dir: str,
    rank: int,
    epoch: int = 0,
    local_output_dir: Optional[str] = None,
):
    """Save FSDP2 checkpoint (all ranks participate in collective gathers; rank 0 writes)."""
    staging_dir = (
        os.path.join(local_output_dir, os.path.basename(checkpoint_dir))
        if local_output_dir
        else checkpoint_dir
    )
    if rank == 0:
        if os.path.exists(staging_dir) and local_output_dir:
            shutil.rmtree(staging_dir)
        os.makedirs(staging_dir, exist_ok=True)
        logger.info(f"Saving checkpoint (step={step}, epoch={epoch}) to {checkpoint_dir}")

    sync_distributed()

    student_state = get_model_state_dict(model, options=STATE_DICT_SAVE_OPTS)
    if rank == 0:
        torch.save(student_state, os.path.join(staging_dir, "student.pt"))
    del student_state

    if ema_params is not None:
        param_names = list(dict(model.named_parameters()).keys())
        ema_state = {}
        for i, name in enumerate(param_names):
            if i < len(ema_params):
                param = ema_params[i]
                full_param = param.full_tensor() if isinstance(param, DTensor) else param
                if rank == 0:
                    ema_state[name] = full_param.cpu()
                del full_param
        if rank == 0:
            torch.save(ema_state, os.path.join(staging_dir, "ema.pt"))
        del ema_state

    opt_state = get_optimizer_state_dict(model, optimizer, options=STATE_DICT_SAVE_OPTS)
    if rank == 0:
        torch.save(opt_state, os.path.join(staging_dir, "optimizer.pt"))
    del opt_state

    if rank == 0:
        torch.save(
            {
                "step": step,
                "epoch": epoch,
                "lr_scheduler": lr_scheduler.state_dict() if lr_scheduler is not None else None,
            },
            os.path.join(staging_dir, "training_state.pt"),
        )
        if local_output_dir:
            publish_local_dir(staging_dir, checkpoint_dir)

    sync_distributed()
    if rank == 0:
        logger.info(f"Checkpoint saved: {checkpoint_dir}")


def load_checkpoint(
    model,
    ema_params,
    optimizer,
    lr_scheduler,
    checkpoint_dir: str,
    rank: int,
    world_size: int,
) -> Tuple[int, int]:
    """Load FSDP2 checkpoint from `checkpoint_dir` and return `(step, epoch)`."""
    if rank == 0:
        logger.info(f"Resuming checkpoint from {checkpoint_dir}")

    step = 0
    first_epoch = 0
    state_path = os.path.join(checkpoint_dir, "training_state.pt")
    if os.path.exists(state_path):
        state = torch.load(state_path, map_location="cpu")
        step = int(state.get("step", 0))
        first_epoch = int(state.get("epoch", 0))
        if lr_scheduler is not None and state.get("lr_scheduler") is not None:
            lr_scheduler.load_state_dict(state["lr_scheduler"])

    student_path = os.path.join(checkpoint_dir, "student.pt")
    if os.path.exists(student_path):
        student_state = torch.load(student_path, map_location="cpu") if rank == 0 else {}
        set_model_state_dict(model, student_state, options=STATE_DICT_LOAD_OPTS)
        del student_state

    ema_path = os.path.join(checkpoint_dir, "ema.pt")
    if ema_params is not None and os.path.exists(ema_path):
        ema_state = torch.load(ema_path, map_location="cpu")
        param_names = [n for n, _ in model.named_parameters()]
        for i, name in enumerate(param_names):
            if name in ema_state and i < len(ema_params):
                full_t = ema_state[name]
                if isinstance(ema_params[i], DTensor):
                    local_t = ema_params[i]._local_tensor
                    shard = torch.tensor_split(full_t, world_size, dim=0)[rank]
                    local_t.copy_(shard.to(device=local_t.device, dtype=local_t.dtype))
                else:
                    ema_params[i].copy_(full_t.to(device=ema_params[i].device, dtype=ema_params[i].dtype))
        del ema_state

    opt_path = os.path.join(checkpoint_dir, "optimizer.pt")
    if optimizer is not None and os.path.exists(opt_path):
        opt_state = torch.load(opt_path, map_location="cpu") if rank == 0 else {}
        set_optimizer_state_dict(model, optimizer, opt_state, options=STATE_DICT_LOAD_OPTS)
        del opt_state

    sync_distributed()
    if rank == 0:
        logger.info(f"Resumed checkpoint: step={step}, epoch={first_epoch}")
    return step, first_epoch


# ==================== Validation ====================


def sample_validation_prompts_from_dataset(
    train_dataset,
    num_samples: int,
    default_negative_prompt: str,
    seed: int = 42,
) -> Tuple[List[str], List[str], List[Optional[str]]]:
    """Deterministically sample prompts (and optional GT paths) from the dataset."""
    entries = getattr(train_dataset, "dataset", None)
    if not entries:
        return [], [], []
    rng = random.Random(seed)
    indices = rng.sample(range(len(entries)), min(num_samples, len(entries)))
    prompts, neg_prompts, gt_paths = [], [], []
    for idx in indices:
        entry = entries[idx]
        prompts.append(entry.get("text", ""))
        neg = entry.get("negative_prompt") or default_negative_prompt
        neg_prompts.append(neg)
        fp = entry.get("file_path")
        if fp and hasattr(train_dataset, "_resolve_path"):
            fp = train_dataset._resolve_path(fp)
        gt_paths.append(fp)
    return prompts, neg_prompts, gt_paths


def run_validation(
    vae,
    text_encoder,
    tokenizer,
    student_model,
    teacher_model,
    args,
    rank: int,
    device: torch.device,
    weight_dtype: torch.dtype,
    global_step: int,
    validation_prompts: List[str],
    validation_negative_prompts: List[str],
    gt_image_paths: Optional[List[Optional[str]]] = None,
    default_negative_prompt_embed: Optional[torch.Tensor] = None,
):
    """
    Generate a 3x3 validation grid per prompt:
      Row 1: GT | Teacher-FM 50step | Student-FM (2-t) 50step
      Row 2: Student-FM (t) 50step | Prompt | Fake-FM (2+t) 50step
      Row 3: CM 2step | CM 4step | CM 8step
    """
    if not validation_prompts or vae is None or text_encoder is None or tokenizer is None:
        return

    val_dir = os.path.join(args.output_dir, "validation", f"step_{global_step}")
    if rank == 0:
        os.makedirs(val_dir, exist_ok=True)
    sync_distributed()

    vae_scale_factor = (
        2 ** (len(vae.config.block_out_channels) - 1)
        if hasattr(vae, "config") and hasattr(vae.config, "block_out_channels")
        else 8
    )
    vae_scale = vae_scale_factor * 2
    latent_h = 2 * (args.image_sample_size // vae_scale)
    latent_w = 2 * (args.image_sample_size // vae_scale)
    latent_channels = student_model.in_channels

    cm_steps_list = (
        (2, 4, 8)
        if args.dmd_num_steps in (0, 2, 4, 8)
        else (2, args.dmd_num_steps, 8)
    )
    titles = [
        "GT",
        "Teacher-FM 50step",
        "Student-FM (2-t) 50step",
        "Student-FM (t) 50step",
        "Prompt",
        "Fake-FM (2+t) 50step",
        f"CM {cm_steps_list[0]}step",
        f"CM {cm_steps_list[1]}step",
        f"CM {cm_steps_list[2]}step",
    ]

    with torch.no_grad(), torch.amp.autocast("cuda", dtype=weight_dtype):
        generator = torch.Generator(device=device)
        if args.seed is not None:
            generator.manual_seed(args.seed)

        for i, prompt in enumerate(validation_prompts):
            neg_prompt = (
                validation_negative_prompts[i]
                if i < len(validation_negative_prompts)
                else args.negative_prompt
            )
            prompt_embeds = encode_prompt([prompt], device=device, text_encoder=text_encoder, tokenizer=tokenizer)
            if default_negative_prompt_embed is not None and neg_prompt == args.negative_prompt:
                neg_embeds = [default_negative_prompt_embed.to(device=device, dtype=weight_dtype)]
            else:
                neg_embeds = encode_prompt([neg_prompt], device=device, text_encoder=text_encoder, tokenizer=tokenizer)

            init_latents = torch.randn(
                (1, latent_channels, latent_h, latent_w),
                generator=generator,
                device=device,
                dtype=torch.float32,
            )

            # Panel 1: GT
            gt_pil = None
            if gt_image_paths and i < len(gt_image_paths) and gt_image_paths[i] and os.path.exists(gt_image_paths[i]):
                try:
                    gt_pil = Image.open(gt_image_paths[i]).convert("RGB").resize(
                        (args.image_sample_size, args.image_sample_size)
                    )
                except Exception:
                    gt_pil = None
            if gt_pil is None:
                gt_pil = create_text_image("GT not available", args.image_sample_size, args.image_sample_size)

            # Panel 2: Teacher FM (50 steps, CFG)
            teacher_lat = fm_sampler(
                model=teacher_model,
                latents=init_latents,
                prompt_embeds=prompt_embeds,
                negative_prompt_embeds=neg_embeds,
                num_steps=50,
                guidance_scale=args.validation_teacher_cfg_scale,
                time_mode="teacher",
                weight_dtype=weight_dtype,
                shift=args.fm_shift,
            )
            teacher_pil = tensor_to_pil(decode_latents(vae, teacher_lat))[0]

            # Panel 3: Student Real Anchor FM (2 - t, 50 steps)
            real_lat = fm_sampler(
                model=student_model,
                latents=init_latents,
                prompt_embeds=prompt_embeds,
                num_steps=50,
                time_mode="real",
                weight_dtype=weight_dtype,
                shift=args.fm_shift,
            )
            real_pil = tensor_to_pil(decode_latents(vae, real_lat))[0]

            # Panel 4: Student Native FM (t, 50 steps)
            native_lat = fm_sampler(
                model=student_model,
                latents=init_latents,
                prompt_embeds=prompt_embeds,
                num_steps=50,
                time_mode="native",
                weight_dtype=weight_dtype,
                shift=args.fm_shift,
            )
            native_pil = tensor_to_pil(decode_latents(vae, native_lat))[0]

            # Panel 5: Prompt text
            prompt_pil = create_text_image(prompt, args.image_sample_size, args.image_sample_size)

            # Panel 6: Student Fake FM (2 + t, 50 steps)
            fake_lat = fm_sampler(
                model=student_model,
                latents=init_latents,
                prompt_embeds=prompt_embeds,
                num_steps=50,
                time_mode="fake",
                weight_dtype=weight_dtype,
                shift=args.fm_shift,
            )
            fake_pil = tensor_to_pil(decode_latents(vae, fake_lat))[0]

            # Panels 7-9: CM few-step panels on [0, 1]
            cm_pils = []
            for n_steps in cm_steps_list:
                cm_lat = cm_sampler(
                    model=student_model,
                    latents=init_latents,
                    prompt_embeds=prompt_embeds,
                    num_steps=n_steps,
                    weight_dtype=weight_dtype,
                    shift=args.cm_shift,
                )
                cm_pils.append(tensor_to_pil(decode_latents(vae, cm_lat))[0])

            if rank == 0:
                grid = create_grid(
                    [gt_pil, teacher_pil, real_pil, native_pil, prompt_pil, fake_pil, *cm_pils],
                    rows=3,
                    cols=3,
                    titles=titles,
                )
                grid.save(os.path.join(val_dir, f"sample_{i}.png"))

    sync_distributed()
    torch.cuda.empty_cache()


# ==================== CLI Arguments ====================


def parse_args():
    parser = argparse.ArgumentParser(description="Clean Z-Image TriFlow Training (FSDP2)")

    # Paths (replace placeholders with your actual paths)
    parser.add_argument(
        "--pretrained_model_name_or_path",
        type=str,
        default="your_model_path/Z-Image",
        help="Path to base Z-Image pretrained directory (transformer, vae, text_encoder, tokenizer, scheduler).",
    )
    parser.add_argument(
        "--transformer_path",
        type=str,
        default=None,
        help="Optional initial student transformer checkpoint (.pt, .safetensors, or dir containing student.pt).",
    )
    parser.add_argument(
        "--teacher_transformer_path",
        type=str,
        default=None,
        help="Optional frozen teacher transformer checkpoint (.pt, .safetensors, or dir containing student.pt). Defaults to base model transformer.",
    )
    parser.add_argument(
        "--train_data_dir",
        type=str,
        default="your_data_path/images",
        help="Root directory (or JSON list of directories) containing training images / precomputed latents.",
    )
    parser.add_argument(
        "--train_data_meta",
        type=str,
        default="your_data_path/metadata.json",
        help="Path (or JSON list of paths) to training annotation JSON/CSV.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="your_output_path/z_image_triflow",
        help="Final output directory for checkpoints, logs, and validation grids.",
    )
    parser.add_argument(
        "--local_output_dir",
        type=str,
        default=None,
        help="Optional fast local staging directory before publishing checkpoints to --output_dir.",
    )
    parser.add_argument(
        "--precomputed_negative_prompt_embed_path",
        type=str,
        default=None,
        help="Optional path to precomputed default negative prompt embedding (.pt).",
    )

    # Dataset & DataLoader
    parser.add_argument("--use_precomputed_latents", action="store_true", help="Load precomputed VAE latents and text embeds.")
    parser.add_argument("--precomputed_vae_latent_suffix", type=str, default=".vae_latent.pt")
    parser.add_argument("--precomputed_text_embed_suffix", type=str, default=".text_embed.pt")
    parser.add_argument("--image_sample_size", type=int, default=1024)
    parser.add_argument("--train_batch_size", type=int, default=4, help="Per-GPU batch size (must be >= 3).")
    parser.add_argument("--vae_mini_batch", type=int, default=2, help="Mini-batch size for online VAE encoding.")
    parser.add_argument("--dataloader_num_workers", type=int, default=8)
    parser.add_argument("--text_drop_ratio", type=float, default=0.0)

    # Optimization & Schedule
    parser.add_argument("--num_train_epochs", type=int, default=10)
    parser.add_argument("--max_train_steps", type=int, default=None)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=1)
    parser.add_argument("--learning_rate", type=float, default=6e-5)
    parser.add_argument(
        "--lr_scheduler",
        type=str,
        default="constant_with_warmup",
        choices=["linear", "cosine", "cosine_with_restarts", "polynomial", "constant", "constant_with_warmup"],
    )
    parser.add_argument("--lr_warmup_steps", type=int, default=0)
    parser.add_argument("--adam_beta1", type=float, default=0.0)
    parser.add_argument("--adam_beta2", type=float, default=0.999)
    parser.add_argument("--adam_weight_decay", type=float, default=0.0)
    parser.add_argument("--adam_epsilon", type=float, default=1e-8)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--mixed_precision", type=str, default="bf16", choices=["bf16", "fp16", "no"])
    parser.add_argument("--gradient_checkpointing", action="store_true")
    parser.add_argument("--allow_tf32", action="store_true")
    parser.add_argument("--seed", type=int, default=42)

    # EMA
    parser.add_argument("--use_ema", action="store_true")
    parser.add_argument("--ema_decay", type=float, default=0.9999)

    # TriFlow Loss Hyperparameters (0-1 CM, 1-2 Real FM anchor, 2-3 Fake score, DMD)
    parser.add_argument("--fm_weight", type=float, default=1.0, help="Weight for [1, 2] real FM anchor loss (lambda_FA).")
    parser.add_argument("--cm_weight", type=float, default=1.0, help="Weight for [0, 1] CM loss (lambda_CM).")
    parser.add_argument("--fake_weight", type=float, default=1.0, help="Weight for [2, 3] fake score loss (lambda_Fake).")
    parser.add_argument("--dmd_weight", type=float, default=2.0, help="Weight for DMD loss optimizing [0, 1] (lambda_DA).")
    parser.add_argument(
        "--dmd_space",
        type=str,
        default="v",
        choices=["v", "x0"],
        help="DMD loss space: 'v' for velocity-space contrast (Eq. 7-8, default), 'x0' for normalized x0-space DMD2.",
    )
    parser.add_argument(
        "--dmd_num_steps",
        type=int,
        default=4,
        help="Fixed NFE for DMD2-style on-policy rollout from pure noise (e.g. 4). Set 0 for off-policy single-step mode.",
    )
    parser.add_argument("--dmd_ratio", type=int, default=3, help="Run full-batch DMD every N global steps.")
    parser.add_argument("--cfgw", type=float, default=2.0, help="Teacher CFG scale for FM and CM targets.")
    parser.add_argument("--glow", type=float, default=0.0, help="Lower timestep bound for applying teacher CFG.")
    parser.add_argument("--ghigh", type=float, default=1.0, help="Upper timestep bound for applying teacher CFG.")
    parser.add_argument(
        "--negative_prompt",
        type=str,
        default="bad detailed, blurry, low quality, empty, bad composition",
    )
    parser.add_argument("--delta_t", type=float, default=0.005, help="Finite-difference step size for DDE.")
    parser.add_argument("--p", type=float, default=0.5, help="Exponent for alpha = 1 - t^p in CM target.")
    parser.add_argument("--t_mean", type=float, default=0.8, help="Log-normal mean for continuous t sampling.")
    parser.add_argument("--t_std", type=float, default=1.6, help="Log-normal std for continuous t sampling.")
    parser.add_argument("--facm_uniform_start_step", type=int, default=50000, help="Start step for annealing t toward uniform (<0 disables).")
    parser.add_argument("--facm_uniform_end_step", type=int, default=100000, help="End step for annealing t toward uniform (<0 disables).")
    parser.add_argument("--train_shift", type=float, default=3.0, help="Fixed sigma shift for uniform discrete resampling.")
    parser.add_argument("--train_sampling_steps", type=int, default=1000)
    parser.add_argument("--weighting_scheme", type=str, default="none", choices=["none", "sigma_sqrt", "logit_normal", "mode", "cosmap"])

    # Checkpointing, Logging & Validation
    parser.add_argument("--checkpointing_steps", type=int, default=500)
    parser.add_argument("--resume_from_checkpoint", type=str, default=None, help="'latest' or path to checkpoint directory.")
    parser.add_argument("--log_interval", type=int, default=10)
    parser.add_argument("--loss_grad_norm_steps", type=int, default=1000, help="Log per-loss raw grad norms for first N steps (0 disables).")
    parser.add_argument("--enable_validation", action="store_true")
    parser.add_argument("--validation_steps", type=int, default=100)
    parser.add_argument("--num_validation_samples", type=int, default=4)
    parser.add_argument("--validation_prompts", type=str, nargs="+", default=None)
    parser.add_argument("--validation_teacher_cfg_scale", type=float, default=3.0)
    parser.add_argument("--fm_shift", type=float, default=3.0, help="Sigma shift for FM validation sampling.")
    parser.add_argument("--cm_shift", type=float, default=3.0, help="Sigma shift for CM validation sampling.")

    args = parser.parse_args()
    if args.train_batch_size < 3:
        raise ValueError("--train_batch_size must be >= 3 for the 1:1:1 FM/FMF/CM batch split.")
    if args.dmd_ratio <= 0:
        raise ValueError("--dmd_ratio must be > 0.")
    if args.dmd_num_steps < 0:
        raise ValueError("--dmd_num_steps must be >= 0 (0 = off-policy single-step, >0 = N-step on-policy rollout).")
    return args


# ==================== Main Training Loop ====================


def main():
    args = parse_args()

    # Initialize PyTorch Distributed
    if not dist.is_initialized():
        dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")

    if args.allow_tf32:
        torch.backends.cuda.matmul.allow_tf32 = True

    if args.mixed_precision == "bf16":
        weight_dtype = torch.bfloat16
    elif args.mixed_precision == "fp16":
        weight_dtype = torch.float16
    else:
        weight_dtype = torch.float32

    if args.seed is not None:
        set_seed(args.seed + rank)

    if rank == 0:
        os.makedirs(args.output_dir, exist_ok=True)
        if args.local_output_dir:
            os.makedirs(args.local_output_dir, exist_ok=True)
        attn_backend = (
            "FlashAttention 3"
            if FLASH_ATTN_3_AVAILABLE
            else ("FlashAttention 2" if FLASH_ATTN_2_AVAILABLE else "PyTorch SDPA")
        )
        log_to_file(args.output_dir, "=" * 72)
        log_to_file(args.output_dir, f"Z-Image TriFlow Training | World Size: {world_size} | Attention: {attn_backend}")
        log_to_file(args.output_dir, f"  Base Model: {args.pretrained_model_name_or_path}")
        log_to_file(args.output_dir, f"  Student Init: {args.transformer_path or 'same as base model'}")
        log_to_file(args.output_dir, f"  Teacher Weights: {args.teacher_transformer_path or 'same as base model'}")
        rollout_desc = f"on-policy {args.dmd_num_steps}-step DMD rollout" if args.dmd_num_steps > 0 else "off-policy single-step"
        log_to_file(args.output_dir, f"  DMD Scores: real=[1, 2] (2 - t), fake=[2, 3] (2 + t), space={args.dmd_space}, mode={rollout_desc}")
        log_to_file(args.output_dir, f"  Weights: FM={args.fm_weight}, CM={args.cm_weight}, FMF={args.fake_weight}, DMD={args.dmd_weight} (ratio={args.dmd_ratio})")
        log_to_file(args.output_dir, f"  LR={args.learning_rate} ({args.lr_scheduler}), Batch/GPU={args.train_batch_size}, MixedPrecision={args.mixed_precision}")
        log_to_file(args.output_dir, "=" * 72)
    sync_distributed()

    writer = None
    if rank == 0:
        try:
            from torch.utils.tensorboard import SummaryWriter
            writer = SummaryWriter(log_dir=os.path.join(args.output_dir, "tensorboard"))
        except Exception as exc:
            logger.warning(f"TensorBoard SummaryWriter unavailable ({exc}); continuing with train_log.txt only.")

    # 1. Load scheduler
    noise_scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(
        args.pretrained_model_name_or_path, subfolder="scheduler"
    )

    # 2. Load VAE / Text Encoder / Tokenizer when needed
    need_vae = (not args.use_precomputed_latents) or args.enable_validation
    default_neg_embed_path = (
        args.precomputed_negative_prompt_embed_path
        or os.path.join(args.output_dir, "default_negative_prompt_embed.pt")
    )
    need_neg_embed = args.cfgw > 0
    default_neg_embed = None
    if need_neg_embed and os.path.exists(default_neg_embed_path):
        default_neg_embed = load_precomputed_prompt_embed(default_neg_embed_path)
        if rank == 0:
            logger.info(f"Loaded cached default negative prompt embedding from {default_neg_embed_path}")

    need_text_encoder = (
        (not args.use_precomputed_latents)
        or args.enable_validation
        or (need_neg_embed and default_neg_embed is None)
    )

    vae = None
    if need_vae:
        vae = AutoencoderKL.from_pretrained(
            args.pretrained_model_name_or_path, subfolder="vae"
        ).to(device=device, dtype=weight_dtype)
        vae.requires_grad_(False)
        vae.eval()

    tokenizer = None
    text_encoder = None
    if need_text_encoder:
        tokenizer = AutoTokenizer.from_pretrained(
            args.pretrained_model_name_or_path, subfolder="tokenizer"
        )
        text_encoder = Qwen3ForCausalLM.from_pretrained(
            args.pretrained_model_name_or_path,
            subfolder="text_encoder",
            torch_dtype=weight_dtype,
            low_cpu_mem_usage=True,
        ).to(device)
        text_encoder.requires_grad_(False)
        text_encoder.eval()

        if need_neg_embed and default_neg_embed is None:
            with torch.no_grad():
                default_neg_embed = encode_prompt(
                    [args.negative_prompt],
                    device=device,
                    text_encoder=text_encoder,
                    tokenizer=tokenizer,
                )[0].detach().cpu()
            if rank == 0:
                save_precomputed_prompt_embed(default_neg_embed_path, args.negative_prompt, default_neg_embed)
                logger.info(f"Saved default negative prompt embedding to {default_neg_embed_path}")
            sync_distributed()

        # Free text encoder if it was only needed to compute the cached negative prompt embedding
        if args.use_precomputed_latents and not args.enable_validation:
            del text_encoder, tokenizer
            text_encoder, tokenizer = None, None
            gc.collect()
            torch.cuda.empty_cache()

    # 3. Load student and frozen teacher Z-Image transformers
    student_model = ZImageTransformer2DModel.from_pretrained(
        args.pretrained_model_name_or_path,
        subfolder="transformer",
        torch_dtype=weight_dtype,
        low_cpu_mem_usage=True,
    )
    if args.transformer_path is not None:
        if rank == 0:
            logger.info(f"Loading initial student weights from {args.transformer_path}")
        state_dict = load_transformer_state_dict(args.transformer_path)
        missing, unexpected = student_model.load_state_dict(state_dict, strict=False)
        if rank == 0:
            logger.info(f"Loaded student init weights: missing={len(missing)}, unexpected={len(unexpected)}")
        del state_dict

    teacher_model = ZImageTransformer2DModel.from_pretrained(
        args.pretrained_model_name_or_path,
        subfolder="transformer",
        torch_dtype=weight_dtype,
        low_cpu_mem_usage=True,
    )
    if args.teacher_transformer_path is not None:
        if rank == 0:
            logger.info(f"Loading frozen teacher weights from {args.teacher_transformer_path}")
        teacher_state = load_transformer_state_dict(args.teacher_transformer_path)
        missing, unexpected = teacher_model.load_state_dict(teacher_state, strict=False)
        if rank == 0:
            logger.info(f"Loaded teacher weights: missing={len(missing)}, unexpected={len(unexpected)}")
        del teacher_state
    teacher_model.requires_grad_(False)
    teacher_model.eval()

    student_model.requires_grad_(True)
    if args.gradient_checkpointing:
        student_model.enable_gradient_checkpointing()

    # 4. Apply FSDP2 sharding BEFORE optimizer creation
    fsdp_mesh = init_device_mesh("cuda", (world_size,))
    student_model = apply_fsdp2_to_transformer(
        student_model.to(device), fsdp_mesh, param_dtype=weight_dtype, reduce_dtype=torch.float32, use_mp_policy=False
    )
    teacher_model = apply_fsdp2_to_transformer(
        teacher_model.to(device), fsdp_mesh, param_dtype=weight_dtype, reduce_dtype=torch.float32, use_mp_policy=False
    )
    if text_encoder is not None:
        text_encoder = apply_fsdp2_to_text_encoder(text_encoder, fsdp_mesh)

    ema_params = None
    if args.use_ema:
        ema_params = [p.data.clone().to(torch.float32) for p in student_model.parameters()]

    # 5. Build optimizer
    trainable_params = [p for p in student_model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=args.learning_rate,
        betas=(args.adam_beta1, args.adam_beta2),
        weight_decay=args.adam_weight_decay,
        eps=args.adam_epsilon,
    )

    # 6. Build dataset & dataloader
    data_dirs = parse_list_arg(args.train_data_dir)
    data_metas = parse_list_arg(args.train_data_meta)
    if len(data_dirs) != len(data_metas):
        raise ValueError("Number of --train_data_dir entries must match --train_data_meta entries.")

    datasets = [
        ZImageDataset(
            ann_path=meta,
            data_root=root,
            image_sample_size=args.image_sample_size,
            text_drop_ratio=args.text_drop_ratio,
            use_precomputed_latents=args.use_precomputed_latents,
            precomputed_vae_latent_suffix=args.precomputed_vae_latent_suffix,
            precomputed_text_embed_suffix=args.precomputed_text_embed_suffix,
        )
        for root, meta in zip(data_dirs, data_metas)
    ]
    if len(datasets) == 1:
        train_dataset = datasets[0]
    else:
        train_dataset = ConcatDataset(datasets)
        combined_entries = []
        for ds, root in zip(datasets, data_dirs):
            for entry in ds.dataset:
                item = dict(entry)
                if root and "file_path" in item and not os.path.isabs(item["file_path"]):
                    item["file_path"] = os.path.join(root, item["file_path"])
                combined_entries.append(item)
        train_dataset.dataset = combined_entries

    distributed_sampler = DistributedSampler(
        train_dataset,
        num_replicas=world_size,
        rank=rank,
        shuffle=True,
        seed=args.seed if args.seed is not None else 0,
        drop_last=False,
    )
    batch_sampler = ImageBatchSampler(
        sampler=distributed_sampler,
        batch_size=args.train_batch_size,
        drop_last=True,
    )

    def collate_fn(examples):
        neg_prompts = [ex.get("negative_prompt") or args.negative_prompt for ex in examples]
        if args.use_precomputed_latents:
            return {
                "vae_latents": torch.stack([ex["vae_latents"] for ex in examples]),
                "prompt_embeds": [ex["prompt_embeds"] for ex in examples],
                "text": [ex["text"] for ex in examples],
                "negative_prompt": neg_prompts,
                "idx": torch.tensor([ex["idx"] for ex in examples], dtype=torch.long),
            }
        return {
            "pixel_values": torch.stack([ex["pixel_values"] for ex in examples]),
            "text": [ex["text"] for ex in examples],
            "negative_prompt": neg_prompts,
            "idx": torch.tensor([ex["idx"] for ex in examples], dtype=torch.long),
        }

    def worker_init_fn(worker_id: int):
        worker_seed = ((args.seed or 0) + rank) * 256 + worker_id
        np.random.seed(worker_seed % (2**32 - 1))
        random.seed(worker_seed)

    train_dataloader = DataLoader(
        train_dataset,
        batch_sampler=batch_sampler,
        collate_fn=collate_fn,
        num_workers=args.dataloader_num_workers,
        persistent_workers=args.dataloader_num_workers > 0,
        worker_init_fn=worker_init_fn,
    )

    # 7. LR scheduler & TriFlow loss
    num_update_steps_per_epoch = math.ceil(len(train_dataloader) / args.gradient_accumulation_steps)
    if args.max_train_steps is None:
        args.max_train_steps = args.num_train_epochs * num_update_steps_per_epoch
    args.num_train_epochs = math.ceil(args.max_train_steps / max(1, num_update_steps_per_epoch))

    lr_scheduler = get_scheduler(
        args.lr_scheduler,
        optimizer=optimizer,
        num_warmup_steps=args.lr_warmup_steps,
        num_training_steps=args.max_train_steps,
    )
    triflow_loss = TriFlowLoss(args=args, noise_scheduler=noise_scheduler)

    # 8. Optional resume from checkpoint
    global_step = 0
    first_epoch = 0
    if args.resume_from_checkpoint:
        if args.resume_from_checkpoint == "latest":
            candidates = [
                d for d in os.listdir(args.output_dir)
                if d.startswith("checkpoint-") and os.path.isdir(os.path.join(args.output_dir, d))
            ]
            candidates.sort(key=lambda name: int(name.split("-")[1]))
            ckpt_dir = os.path.join(args.output_dir, candidates[-1]) if candidates else None
        else:
            ckpt_dir = args.resume_from_checkpoint
        if ckpt_dir and os.path.exists(ckpt_dir):
            global_step, first_epoch = load_checkpoint(
                model=student_model,
                ema_params=ema_params,
                optimizer=optimizer,
                lr_scheduler=lr_scheduler,
                checkpoint_dir=ckpt_dir,
                rank=rank,
                world_size=world_size,
            )

    if default_neg_embed is not None:
        default_neg_embed = default_neg_embed.to(device=device, dtype=weight_dtype)

    # Prepare validation prompts
    val_prompts, val_neg_prompts, val_gt_paths = [], [], []
    if args.enable_validation:
        if args.validation_prompts:
            val_prompts = list(args.validation_prompts)
            val_neg_prompts = [args.negative_prompt] * len(val_prompts)
            val_gt_paths = [None] * len(val_prompts)
        else:
            val_prompts, val_neg_prompts, val_gt_paths = sample_validation_prompts_from_dataset(
                train_dataset=train_dataset,
                num_samples=args.num_validation_samples,
                default_negative_prompt=args.negative_prompt,
                seed=args.seed or 42,
            )

    def _compute_loss_grad_norm(loss_tensor: torch.Tensor) -> float:
        if loss_tensor is None or not getattr(loss_tensor, "requires_grad", False):
            return 0.0
        saved_grads = [p.grad.clone() if p.grad is not None else None for p in trainable_params]
        for p in trainable_params:
            p.grad = None
        loss_tensor.backward(retain_graph=True)
        sq_norm = torch.zeros((), device=device, dtype=torch.float32)
        for p in trainable_params:
            if p.grad is not None:
                sq_norm += p.grad.detach().float().pow(2).sum()
        for p, g in zip(trainable_params, saved_grads):
            p.grad = g
        dist.all_reduce(sq_norm, op=dist.ReduceOp.SUM)
        return sq_norm.sqrt().item()

    def _compute_current_grad_norm() -> float:
        sq_norm = torch.zeros((), device=device, dtype=torch.float32)
        for p in trainable_params:
            if p.grad is not None:
                sq_norm += p.grad.detach().float().pow(2).sum()
        dist.all_reduce(sq_norm, op=dist.ReduceOp.SUM)
        return sq_norm.sqrt().item()

    def _run_validation_with_ema():
        student_model.eval()
        orig_params = None
        if args.use_ema and ema_params is not None:
            orig_params = [p.data.clone() for p in student_model.parameters()]
            for p, ema_p in zip(student_model.parameters(), ema_params):
                p.data.copy_(ema_p.data.to(p.dtype))
        run_validation(
            vae=vae,
            text_encoder=text_encoder,
            tokenizer=tokenizer,
            student_model=student_model,
            teacher_model=teacher_model,
            args=args,
            rank=rank,
            device=device,
            weight_dtype=weight_dtype,
            global_step=global_step,
            validation_prompts=val_prompts,
            validation_negative_prompts=val_neg_prompts,
            gt_image_paths=val_gt_paths,
            default_negative_prompt_embed=default_neg_embed,
        )
        if orig_params is not None:
            for p, orig_p in zip(student_model.parameters(), orig_params):
                p.data.copy_(orig_p)
        student_model.train()

    # Initial validation before training
    if args.enable_validation and val_prompts:
        _run_validation_with_ema()

    torch_rng = torch.Generator(device=device).manual_seed((args.seed or 42) + rank)
    progress_bar = tqdm(
        range(global_step, args.max_train_steps),
        initial=global_step,
        total=args.max_train_steps,
        desc="Steps",
        disable=(rank != 0),
    )

    student_model.train()
    for epoch in range(first_epoch, args.num_train_epochs):
        distributed_sampler.set_epoch(epoch)
        accum_counter = 0

        for step, batch in enumerate(train_dataloader):
            step_t0 = time.time()

            # Prepare latents and text embeddings
            if args.use_precomputed_latents:
                latents = batch["vae_latents"].to(device=device, dtype=weight_dtype)
                if latents.ndim == 4:
                    latents = latents.unsqueeze(2)
                prompt_embeds = [pe.to(device=device, dtype=weight_dtype) for pe in batch["prompt_embeds"]]
            else:
                pixel_values = batch["pixel_values"].to(device=device, dtype=weight_dtype).squeeze(1)
                with torch.no_grad():
                    chunks = []
                    for start in range(0, pixel_values.shape[0], args.vae_mini_batch):
                        chunk = pixel_values[start : start + args.vae_mini_batch]
                        chunks.append(vae.encode(chunk)[0].sample())
                    latents = torch.cat(chunks, dim=0).unsqueeze(2)
                    latents = ((latents - vae.config.shift_factor) * vae.config.scaling_factor).to(dtype=weight_dtype)
                    prompt_embeds = encode_prompt(
                        batch["text"], device=device, text_encoder=text_encoder, tokenizer=tokenizer
                    )

            negative_prompt_embeds = (
                [default_neg_embed] * latents.shape[0] if default_neg_embed is not None else None
            )

            # Forward & TriFlow loss
            with torch.amp.autocast("cuda", dtype=weight_dtype):
                total_loss, fm_loss, cm_loss, fmf_loss, dmd_loss, metrics = triflow_loss(
                    model=student_model,
                    teacher_model=teacher_model,
                    latents=latents,
                    prompt_embeds=prompt_embeds,
                    negative_prompt_embeds=negative_prompt_embeds,
                    device=device,
                    weight_dtype=weight_dtype,
                    generator=torch_rng,
                    global_step=global_step,
                )

            accum_counter += 1
            sync_grads = (accum_counter % args.gradient_accumulation_steps == 0)

            loss_grad_norms = None
            if (
                args.loss_grad_norm_steps > 0
                and global_step < args.loss_grad_norm_steps
                and sync_grads
            ):
                scale = float(args.gradient_accumulation_steps)
                loss_grad_norms = {
                    "fm": _compute_loss_grad_norm(fm_loss / scale),
                    "cm": _compute_loss_grad_norm(cm_loss / scale),
                    "fmf": _compute_loss_grad_norm(fmf_loss / scale),
                    "dmd": _compute_loss_grad_norm(dmd_loss / scale),
                }

            (total_loss / args.gradient_accumulation_steps).backward()

            if sync_grads:
                grad_norm = _compute_current_grad_norm()
                clip_grad_norm_(trainable_params, args.max_grad_norm)
                optimizer.step()
                lr_scheduler.step()
                optimizer.zero_grad()

                if args.use_ema and ema_params is not None:
                    with torch.no_grad():
                        for p, ema_p in zip(student_model.parameters(), ema_params):
                            ema_p.data.mul_(args.ema_decay).add_(p.data.to(torch.float32), alpha=1.0 - args.ema_decay)

                global_step += 1
                progress_bar.update(1)
                step_time = time.time() - step_t0

                if rank == 0 and (global_step % args.log_interval == 0 or global_step == 1):
                    lr = lr_scheduler.get_last_lr()[0]
                    msg = (
                        f"Step {global_step:6d} | Epoch {epoch} | "
                        f"Total: {metrics['total_loss']:.6f} | "
                        f"FM: {metrics['fm_loss']:.6f} | "
                        f"CM: {metrics['cm_loss']:.6f} | "
                        f"FMF: {metrics['fmf_loss']:.6f} | "
                        f"DMD: {metrics['dmd_loss']:.6f} | "
                        f"GradNorm: {grad_norm:.4f} | LR: {lr:.2e} | {step_time:.2f}s"
                    )
                    if loss_grad_norms is not None:
                        msg += (
                            f" | GNorm(FM={loss_grad_norms['fm']:.3f}, CM={loss_grad_norms['cm']:.3f}, "
                            f"FMF={loss_grad_norms['fmf']:.3f}, DMD={loss_grad_norms['dmd']:.3f})"
                        )
                    log_to_file(args.output_dir, msg)
                    progress_bar.set_postfix(
                        loss=f"{metrics['total_loss']:.4f}",
                        fm=f"{metrics['fm_loss']:.4f}",
                        cm=f"{metrics['cm_loss']:.4f}",
                        fmf=f"{metrics['fmf_loss']:.4f}",
                        dmd=f"{metrics['dmd_loss']:.4f}",
                    )
                    if writer is not None:
                        writer.add_scalar("train/total_loss", metrics["total_loss"], global_step)
                        writer.add_scalar("train/fm_loss", metrics["fm_loss"], global_step)
                        writer.add_scalar("train/cm_loss", metrics["cm_loss"], global_step)
                        writer.add_scalar("train/fmf_loss", metrics["fmf_loss"], global_step)
                        writer.add_scalar("train/dmd_loss", metrics["dmd_loss"], global_step)
                        writer.add_scalar("train/grad_norm", grad_norm, global_step)
                        writer.add_scalar("train/lr", lr, global_step)

                if args.enable_validation and val_prompts and global_step % args.validation_steps == 0:
                    _run_validation_with_ema()

                if args.checkpointing_steps > 0 and global_step % args.checkpointing_steps == 0:
                    save_checkpoint(
                        model=student_model,
                        ema_params=ema_params,
                        optimizer=optimizer,
                        lr_scheduler=lr_scheduler,
                        step=global_step,
                        checkpoint_dir=os.path.join(args.output_dir, f"checkpoint-{global_step}"),
                        rank=rank,
                        epoch=epoch,
                        local_output_dir=args.local_output_dir,
                    )

                if global_step >= args.max_train_steps:
                    break

        if global_step >= args.max_train_steps:
            break

    # Save final checkpoint
    save_checkpoint(
        model=student_model,
        ema_params=ema_params,
        optimizer=optimizer,
        lr_scheduler=lr_scheduler,
        step=global_step,
        checkpoint_dir=os.path.join(args.output_dir, f"checkpoint-{global_step}"),
        rank=rank,
        epoch=args.num_train_epochs,
        local_output_dir=args.local_output_dir,
    )

    if writer is not None:
        writer.close()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
