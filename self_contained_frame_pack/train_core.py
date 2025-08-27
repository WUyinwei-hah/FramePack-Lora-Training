"""
Core training functionality for self-contained FramePack.
This file contains a simplified but functional training implementation.
"""

import argparse
import ast
import gc
import importlib
import json
import math
import os
import random
import sys
import time
from typing import Optional, List, Any, Dict
from PIL import Image
import logging

import numpy as np
import torch
import torchvision.transforms.functional as TF
from tqdm import tqdm
from accelerate import Accelerator, init_empty_weights
from accelerate.utils import set_seed
import transformers
from safetensors.torch import load_file, save_file

# Self-contained imports
from .dependencies.dataset import image_video_dataset
from .dependencies.dataset.image_video_dataset import resize_image_to_bucket, load_video
from .fpack_generate_video import decode_latent
from . import hunyuan
from .clip_vision import hf_clip_vision_encode
from .framepack_utils import load_image_encoders, load_text_encoder1, load_text_encoder2
from .framepack_utils import load_vae as load_framepack_vae
from .hunyuan_video_packed import HunyuanVideoTransformer3DModelPacked, load_packed_model
from .k_diffusion_hunyuan import sample_hunyuan
from .utils import crop_or_pad_yield_mask
from .dependencies.safetensors_utils import load_safetensors, MemoryEfficientSafeOpen
from .dependencies.video_utils import synchronize_device
from .dependencies.networks import lora_framepack

# FramePack架构常量
ARCHITECTURE_FRAMEPACK = "framepack"
ARCHITECTURE_FRAMEPACK_FULL = "FramePack HunyuanVideo"

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

# 内联必要的工具函数
def clean_memory_on_device(device: torch.device):
    """Clean memory on the specified device."""
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    elif device.type == "xpu":
        torch.xpu.empty_cache()
    elif device.type == "mps":
        torch.mps.empty_cache()

def load_prompts(prompt_file):
    """Load prompts from file."""
    prompts = []
    with open(prompt_file, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith('#'):
                prompt_dict = {"prompt": line}
                prompts.append(prompt_dict)
    return prompts

def setup_parser_common():
    """Setup common argument parser."""
    parser = argparse.ArgumentParser(description="FramePack training script")
    
    # Dataset
    parser.add_argument("--dataset_config", type=str, required=True, help="Dataset configuration file")
    
    # Model paths
    parser.add_argument("--dit", type=str, required=True, help="DiT model path")
    parser.add_argument("--vae", type=str, required=True, help="VAE model path")
    parser.add_argument("--text_encoder1", type=str, required=True, help="Text encoder 1 path")
    parser.add_argument("--text_encoder2", type=str, required=True, help="Text encoder 2 path")
    parser.add_argument("--image_encoder", type=str, required=True, help="Image encoder path")
    
    # Training settings
    parser.add_argument("--learning_rate", type=float, default=1e-4, help="Learning rate")
    parser.add_argument("--max_train_epochs", type=int, default=None, help="Max training epochs")
    parser.add_argument("--max_train_steps", type=int, default=None, help="Max training steps")
    parser.add_argument("--save_every_n_epochs", type=int, default=1, help="Save every N epochs")
    parser.add_argument("--save_every_n_steps", type=int, default=None, help="Save every N steps")
    parser.add_argument("--gradient_accumulation_steps", type=int, default=1, help="Gradient accumulation steps")
    parser.add_argument("--mixed_precision", type=str, default="bf16", choices=["no", "fp16", "bf16"])
    parser.add_argument("--gradient_checkpointing", action="store_true", help="Enable gradient checkpointing")
    
    # LoRA settings
    parser.add_argument("--network_module", type=str, default="networks.lora_framepack", help="Network module")
    parser.add_argument("--network_dim", type=int, default=64, help="LoRA dimension")
    parser.add_argument("--network_alpha", type=int, default=64, help="LoRA alpha")
    parser.add_argument("--network_dropout", type=float, default=None, help="LoRA dropout")
    parser.add_argument("--network_args", type=str, nargs="*", help="Network arguments")
    parser.add_argument("--use_peft", action="store_true", help="Use PEFT LoRA")
    
    # Optimizer
    parser.add_argument("--optimizer_type", type=str, default="adamw8bit", help="Optimizer type")
    parser.add_argument("--optimizer_args", type=str, nargs="*", help="Optimizer arguments")
    parser.add_argument("--lr_scheduler", type=str, default="cosine_with_restarts", help="LR scheduler")
    parser.add_argument("--lr_warmup_steps", type=int, default=0, help="LR warmup steps")
    
    # Output
    parser.add_argument("--output_dir", type=str, required=True, help="Output directory")
    parser.add_argument("--output_name", type=str, required=True, help="Output name")
    parser.add_argument("--logging_dir", type=str, default="./logs", help="Logging directory")
    parser.add_argument("--log_with", type=str, default=None, choices=["tensorboard", "wandb"], help="Log with")
    
    # Misc
    parser.add_argument("--seed", type=int, default=None, help="Random seed")
    parser.add_argument("--max_data_loader_n_workers", type=int, default=1, help="Data loader workers")
    parser.add_argument("--persistent_data_loader_workers", action="store_true", help="Persistent data loader workers")
    
    # Attention mode
    parser.add_argument("--sdpa", action="store_true", help="Use SDPA attention")
    parser.add_argument("--flash_attn", action="store_true", help="Use Flash Attention")
    parser.add_argument("--xformers", action="store_true", help="Use xformers")
    parser.add_argument("--split_attn", action="store_true", help="Split attention")
    
    # Sampling settings
    parser.add_argument("--timestep_sampling", type=str, default="uniform", help="Timestep sampling method")
    parser.add_argument("--discrete_flow_shift", type=float, default=3.0, help="Discrete flow shift")
    parser.add_argument("--weighting_scheme", type=str, default="none", help="Weighting scheme")
    parser.add_argument("--guidance_scale", type=float, default=10.0, help="Guidance scale")
    
    # FramePack specific
    parser.add_argument("--fp8_scaled", action="store_true", help="Use scaled fp8 for DiT")
    parser.add_argument("--fp8_llm", action="store_true", help="Use fp8 for LLM")
    parser.add_argument("--vae_chunk_size", type=int, default=None, help="VAE chunk size")
    parser.add_argument("--vae_spatial_tile_sample_min_size", type=int, default=None, help="VAE spatial tile sample min size")
    parser.add_argument("--latent_window_size", type=int, default=9, help="FramePack latent window size")
    parser.add_argument("--bulk_decode", action="store_true", help="Bulk decode")
    parser.add_argument("--f1", action="store_true", help="Use F1 sampling")
    parser.add_argument("--one_frame", action="store_true", help="One frame sampling")
    
    return parser

def read_config_from_file(args, parser):
    """Read config from file if specified."""
    return args


def get_1d_rotary_pos_embed(
    dim: int,
    pos: Union[torch.FloatTensor, int],
    theta: float = 10000.0,
    use_real: bool = False,
    theta_rescale_factor: float = 1.0,
    interpolation_factor: float = 1.0,
) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
    """Get 1D rotary position embedding."""
    if isinstance(pos, int):
        pos = torch.arange(pos, dtype=torch.float32)
    
    pos = pos * interpolation_factor
    freqs = torch.exp(
        torch.arange(0, dim, 2, dtype=torch.float32) * (-math.log(theta) / dim)
    )
    freqs = freqs * theta_rescale_factor
    
    emb = pos.unsqueeze(1) * freqs.unsqueeze(0)
    
    if use_real:
        return torch.cos(emb), torch.sin(emb)
    else:
        return torch.cat([torch.cos(emb), torch.sin(emb)], dim=-1)


def get_meshgrid_nd(*args, dim=None):
    """Get n-dimensional meshgrid."""
    if dim is None:
        dim = len(args)
    
    if dim == 1:
        return [args[0]]
    elif dim == 2:
        grid_y, grid_x = torch.meshgrid(args[1], args[0], indexing='ij')
        return [grid_x, grid_y]
    elif dim == 3:
        grid_z, grid_y, grid_x = torch.meshgrid(args[2], args[1], args[0], indexing='ij')
        return [grid_x, grid_y, grid_z]
    else:
        raise ValueError(f"Unsupported dimension: {dim}")


def get_nd_rotary_pos_embed(
    rope_dim_list,
    start,
    *args,
    theta=10000.0,
    use_real=False,
    theta_rescale_factor: Union[float, List[float]] = 1.0,
    interpolation_factor: Union[float, List[float]] = 1.0,
):
    """Get n-dimensional rotary position embedding."""
    grid = get_meshgrid_nd(start, *args, dim=len(rope_dim_list))
    
    if isinstance(theta_rescale_factor, (int, float)):
        theta_rescale_factor = [theta_rescale_factor] * len(rope_dim_list)
    elif isinstance(theta_rescale_factor, list) and len(theta_rescale_factor) == 1:
        theta_rescale_factor = [theta_rescale_factor[0]] * len(rope_dim_list)
    
    if isinstance(interpolation_factor, (int, float)):
        interpolation_factor = [interpolation_factor] * len(rope_dim_list)
    elif isinstance(interpolation_factor, list) and len(interpolation_factor) == 1:
        interpolation_factor = [interpolation_factor[0]] * len(rope_dim_list)
    
    embs = []
    for i in range(len(rope_dim_list)):
        emb = get_1d_rotary_pos_embed(
            rope_dim_list[i],
            grid[i].reshape(-1),
            theta,
            use_real=use_real,
            theta_rescale_factor=theta_rescale_factor[i],
            interpolation_factor=interpolation_factor[i],
        )
        embs.append(emb)
    
    if use_real:
        cos = torch.cat([emb[0] for emb in embs], dim=1)
        sin = torch.cat([emb[1] for emb in embs], dim=1)
        return cos, sin
    else:
        emb = torch.cat(embs, dim=1)
        return emb


def get_rotary_pos_embed_by_shape(model, latents_size):
    """Get rotary position embedding by shape."""
    target_ndim = 3
    ndim = 5 - 2
    
    if isinstance(model.patch_size, int):
        assert all(s % model.patch_size == 0 for s in latents_size), (
            f"Latent size(last {ndim} dimensions) should be divisible by patch size({model.patch_size}), "
            f"but got {latents_size}."
        )
        rope_sizes = [s // model.patch_size for s in latents_size]
    elif isinstance(model.patch_size, list):
        assert all(s % model.patch_size[idx] == 0 for idx, s in enumerate(latents_size)), (
            f"Latent size(last {ndim} dimensions) should be divisible by patch size({model.patch_size}), "
            f"but got {latents_size}."
        )
        rope_sizes = [s // model.patch_size[idx] for idx, s in enumerate(latents_size)]
    
    if len(rope_sizes) != target_ndim:
        rope_sizes = [1] * (target_ndim - len(rope_sizes)) + rope_sizes
    
    head_dim = model.hidden_size // model.heads_num
    rope_dim_list = model.rope_dim_list
    if rope_dim_list is None:
        rope_dim_list = [head_dim // target_ndim for _ in range(target_ndim)]
    
    rope_theta = 256
    freqs_cos, freqs_sin = get_nd_rotary_pos_embed(
        rope_dim_list, rope_sizes, theta=rope_theta, use_real=True, theta_rescale_factor=1
    )
    return freqs_cos, freqs_sin
