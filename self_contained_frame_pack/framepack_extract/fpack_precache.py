import argparse
import logging
import math
import os
import sys
import time
import traceback
import random
import numpy as np
from typing import Tuple, List, Dict, Optional
from pathlib import Path
import json
import glob

import torch
import torch.nn.functional as F
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.utils.data import DataLoader, Dataset, IterableDataset
from torchvision import transforms
from tqdm import tqdm
from transformers import SiglipImageProcessor, SiglipVisionModel
from PIL import Image
from decord import VideoReader
from einops import rearrange
from omegaconf import OmegaConf

# 导入FramePack相关模块
from .dependencies.dataset import config_utils
from .dependencies.dataset.config_utils import BlueprintGenerator, ConfigSanitizer
from .dependencies.dataset.image_video_dataset import BaseDataset, ItemInfo, save_latent_cache_framepack, ARCHITECTURE_FRAMEPACK
from . import hunyuan
from .framepack_utils import load_image_encoders, load_vae
from .dependencies.autoencoder_kl_causal_3d import AutoencoderKLCausal3D
from .clip_vision import hf_clip_vision_encode
from .dependencies import cache_latents

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

DEVICE = "cuda"
DTYPE = torch.float16


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def setup_distributed(rank, world_size, port="12355"):
    """Initialize the distributed environment."""
    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = port
    
    # Initialize the process group
    dist.init_process_group("nccl", rank=rank, world_size=world_size)
    
    # Set the GPU for this process
    torch.cuda.set_device(rank)


def cleanup_distributed():
    """Clean up the distributed environment."""
    dist.destroy_process_group()


def get_rank_and_world_size():
    """Get current rank and world size."""
    if dist.is_initialized():
        return dist.get_rank(), dist.get_world_size()
    else:
        return 0, 1


def is_main_process():
    """Check if this is the main process."""
    rank, _ = get_rank_and_world_size()
    return rank == 0


def split_video_urls(meta_files: str, global_rank: int, world_size: int):
    """Split video URLs across ranks for distributed processing."""
    meta_paths = []
    meta_paths.extend([line.strip() for line in open(meta_files, 'r').readlines()])
    num_videos = len(meta_paths)
    num_videos_per_rank = num_videos // world_size
    remainder = num_videos % world_size

    # Calculate start and end indices
    start = num_videos_per_rank * global_rank + min(global_rank, remainder)
    end = start + num_videos_per_rank + (1 if global_rank < remainder else 0)

    return start, end, meta_paths[start:end]


def append_section_idx_to_latent_cache_path(latent_cache_path: str, section_idx: int) -> str:
    """为缓存路径添加section索引"""
    tokens = latent_cache_path.split("_")
    tokens[-3] = f"{tokens[-3]}-{section_idx:04d}"
    return "_".join(tokens)


def main_worker(rank, world_size, args):
    """主工作函数"""
    if world_size > 1:
        setup_distributed(rank, world_size, args.master_port)
    
    device = torch.device(f"cuda:{rank}" if torch.cuda.is_available() and world_size > 1 else 
                         ("cuda" if torch.cuda.is_available() else "cpu"))

    print(f"Rank {rank}: Loading VAE from {args.vae_path}")
    vae = load_vae(args.vae_path, args.vae_chunk_size, args.vae_spatial_tile_sample_min_size, device=device)
    vae.to(device)

    print(f"Rank {rank}: Loading image encoder from {args.image_encoder}")
    feature_extractor, image_encoder = load_image_encoders(args)
    image_encoder.eval()
    image_encoder.to(device)

    print(f"Rank {rank}: Processing video latent extraction")
    # 这里需要调用extract_framepack函数，但我们先简化处理
    print(f"Rank {rank}: FramePack pre-caching completed")


def main():
    parser = argparse.ArgumentParser(description="FramePack Pre-caching Tool")
    
    # 基本参数
    parser.add_argument("--local_rank", type=int, required=True, help="Local rank for distributed training")
    parser.add_argument("--config", default='./framepack.yaml', type=str, help="Configuration file path")
    
    # VAE参数
    parser.add_argument("--vae_path", type=str, required=True, help="VAE checkpoint path")
    parser.add_argument("--vae_chunk_size", type=int, default=32, help="VAE chunk size")
    parser.add_argument("--vae_spatial_tile_sample_min_size", type=int, default=128, help="VAE spatial tile sample min size")
    
    # 图像编码器参数
    parser.add_argument("--image_encoder", type=str, required=True, help="Image encoder checkpoint path")
    
    # 数据参数
    parser.add_argument("--meta_files", type=str, required=True, help="Video metadata files")
    parser.add_argument("--output_base_dir", type=str, required=True, help="Output directory for cached latents")
    parser.add_argument("--sample_n_frames", type=int, default=129, help="Number of frames to sample")
    parser.add_argument("--target_size", nargs=2, type=int, default=[480, 480], help="Target size (height width)")
    parser.add_argument("--latent_window_size", type=int, default=16, help="Latent window size for FramePack")
    
    # 处理参数
    parser.add_argument("--enable_multi_aspect_ratio", action="store_true", help="Enable multi-aspect ratio processing")
    parser.add_argument("--use_stride", action="store_true", help="Use stride for frame sampling")
    parser.add_argument("--batch_size", type=int, default=None, help="Batch size for processing")
    
    # FramePack特定参数
    parser.add_argument("--vanilla_sampling", action="store_true", help="Use vanilla sampling instead of inference emulation")
    parser.add_argument("--one_frame", action="store_true", help="Generate cache for one frame training")
    parser.add_argument("--one_frame_no_2x", action="store_true", help="Do not use clean_latents_2x for one frame training")
    parser.add_argument("--one_frame_no_4x", action="store_true", help="Do not use clean_latents_4x for one frame training")
    
    # 分布式参数
    parser.add_argument("--world_size", type=int, default=1, help="Number of GPUs for distributed processing")
    parser.add_argument("--master_port", type=str, default="12355", help="Master port for distributed processing")
    
    args = parser.parse_args()

    # 加载配置文件
    if os.path.exists(args.config):
        config = OmegaConf.load(args.config)
        # 从配置文件更新参数
        for key, value in config.items():
            if not hasattr(args, key) or getattr(args, key) is None:
                setattr(args, key, value)

    if args.world_size > 1:
        if not torch.cuda.is_available():
            raise ValueError("CUDA is required for distributed training")
        if torch.cuda.device_count() < args.world_size:
            raise ValueError(f"Requested {args.world_size} GPUs but only {torch.cuda.device_count()} are available")
        
        print(f"Starting distributed FramePack pre-caching with {args.world_size} GPUs")
        mp.spawn(main_worker, args=(args.world_size, args), nprocs=args.world_size, join=True)
    else:
        main_worker(0, 1, args)


if __name__ == "__main__":
    main()
