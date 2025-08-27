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


class FramePackVideoDataset(Dataset):
    """FramePack专用的视频数据集，处理视频切分和缓存逻辑"""
    
    def __init__(
        self,
        meta_files: List[str],
        latent_cache_dir: str,
        sample_size: Tuple[int, int],
        sample_n_frames: int,
        latent_window_size: int = 16,
        is_center_crop: bool = True,
        enable_multi_aspect_ratio: bool = False,
        vae_time_compression_ratio: int = 4,
        use_stride: bool = False,
        vanilla_sampling: bool = False,
        one_frame: bool = False,
    ):
        self.latent_cache_dir = latent_cache_dir
        self.sample_n_frames = sample_n_frames
        self.sample_size = tuple(sample_size)
        self.is_center_crop = is_center_crop
        self.vae_time_compression_ratio = vae_time_compression_ratio
        self.enable_multi_aspect_ratio = enable_multi_aspect_ratio
        self.dataset = meta_files
        self.length = len(self.dataset)
        self.use_stride = use_stride
        self.latent_window_size = latent_window_size
        self.vanilla_sampling = vanilla_sampling
        self.one_frame = one_frame

        # 创建缓存目录
        if not Path(latent_cache_dir).exists():
            Path(latent_cache_dir).mkdir(parents=True, exist_ok=True)

        # 图像预处理
        if not enable_multi_aspect_ratio:
            self.train_crop = transforms.CenterCrop(self.sample_size) if self.is_center_crop else transforms.RandomCrop(self.sample_size)

    def preprocess_url(self, data_json_path):
        """预处理JSON数据文件"""
        with open(data_json_path, "r") as f:
            data_dict = json.load(f)

        video_path = data_dict['video_path']
        video_id = video_path.split('/')[-1].split('.')[0]
        prompt = data_dict['raw_caption']["long caption"]

        item = {"video_path": video_path, "videoid": video_id, "prompt": prompt}
        return item

    def get_item(self, idx):
        """获取单个视频项"""
        data_json_path = self.dataset[idx]
        video_item = self.preprocess_url(data_json_path)

        # 检查是否已存在缓存
        if self._check_cache_exists(video_item['videoid']):
            return None, None, None, None, False

        try:
            video_reader = VideoReader(video_item["video_path"])
            fps = video_reader.get_avg_fps()

            # 计算stride
            stride = 1
            if self.use_stride:
                if int(fps) >= 50:
                    stride = 2
                else:
                    stride = 1

            video_length = len(video_reader)
            if video_length < self.sample_n_frames * stride:
                sample_n_frames = video_length - (video_length - 1) % (self.vae_time_compression_ratio * stride)
            else:
                sample_n_frames = self.sample_n_frames * stride

            start_idx = 0
            batch_index = list(range(start_idx, start_idx + sample_n_frames, stride))

            if len(batch_index) == 0:
                print(f"get video len=0, skip for {video_item['video_path']}")
                return None, video_item["videoid"], video_item["video_path"], video_item["prompt"], False

            # 读取帧
            video_images = video_reader.get_batch(batch_index).asnumpy()
            pixel_values = torch.from_numpy(video_images).permute(0, 3, 1, 2).contiguous()
            del video_reader

            return pixel_values, video_item["videoid"], video_item["video_path"], video_item["prompt"], True

        except Exception as e:
            print(f'Error processing video: {e}, video_path: {video_item["video_path"]}')
            return None, video_item["videoid"], video_item["video_path"], video_item["prompt"], False

    def _check_cache_exists(self, video_id):
        """检查FramePack缓存是否已存在"""
        if self.one_frame:
            # 单帧模式：检查单个缓存文件
            cache_path = Path(self.latent_cache_dir) / f"{video_id}_framepack.safetensors"
            return cache_path.exists()
        else:
            # 多帧模式：检查所有section缓存文件
            # 这里需要根据实际的frame_count来计算section数量
            # 暂时返回False，让处理逻辑决定
            return False

    def preprocess_train(self, frames):
        """预处理训练数据"""
        height, width = frames.shape[-2:]
        
        # 调整大小和裁剪
        if self.enable_multi_aspect_ratio:
            # 多宽高比处理逻辑
            sample_size = self.sample_size
            target_size = self._get_target_size(frames, sample_size)
            train_crop = transforms.CenterCrop(sample_size) if self.is_center_crop else transforms.RandomCrop(sample_size)
        else:
            sample_size = self.sample_size
            target_size = self._get_target_size(frames, sample_size)
            train_crop = self.train_crop

        frames = transforms.Resize(target_size, interpolation=transforms.InterpolationMode.BILINEAR, antialias=True)(frames)
        frames = train_crop(frames)
        
        return frames

    def _get_target_size(self, frames, target_size):
        """计算目标尺寸"""
        T, C, H, W = frames.shape
        th, tw = target_size
        r = max(th / H, tw / W)
        target_size = int(H * r), int(W * r)
        return target_size

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        try:
            pixel, videoid, video_path, prompt, valid = self.get_item(idx)
            if pixel is not None and valid:
                pixel = self.preprocess_train(pixel)
            sample = dict(
                pixel_values=pixel, 
                videoid=videoid, 
                video_path=video_path, 
                prompt=prompt,
                valid=valid
            )
            return sample
        except Exception as e:
            print(f"Error in __getitem__: {e}")
            return dict(pixel_values=None, videoid=None, video_path=None, prompt=None, valid=False)


class MultiBucketDataset(IterableDataset):
    """多桶数据集，用于批处理"""
    
    def __init__(self, source: Dataset, batch_size: int, max_buf=64):
        super().__init__()
        self.source = source
        self.batch_size = batch_size
        self.buffer = {}
        self.max_buf = max_buf
        self.size = 0

    @staticmethod
    def collate_fn(samples):
        """批处理函数"""
        pixel_values = torch.stack([sample["pixel_values"] for sample in samples]).contiguous()
        videoid = [sample["videoid"] for sample in samples]
        valid = [sample["valid"] for sample in samples]
        video_path = [sample["video_path"] for sample in samples]
        prompt = [sample["prompt"] for sample in samples]
        
        batch = {
            "pixel_values": pixel_values, 
            "videoid": videoid, 
            "valid": valid,
            "video_path": video_path,
            "prompt": prompt
        }
        return batch

    def __iter__(self):
        # 分割数据集
        worker_info = torch.utils.data.get_worker_info()
        if worker_info is None:
            iter_start = 0
            iter_end = len(self.source)
        else:
            worker_id = int(worker_info.id)
            per_worker = len(self.source) // int(worker_info.num_workers)
            per_worker += int(worker_id < len(self.source) % int(worker_info.num_workers))
            if worker_id >= len(self.source) % int(worker_info.num_workers):
                iter_start = worker_id * per_worker + len(self.source) % int(worker_info.num_workers)
            else:
                iter_start = worker_id * per_worker
            iter_end = iter_start + per_worker

        # 桶化处理
        for i in range(iter_start, iter_end):
            sample = self.source[i]
            if sample["valid"] is False:
                continue
            T, C, H, W = sample["pixel_values"].shape
            if (T, H, W) not in self.buffer:
                self.buffer[(T, H, W)] = []
            self.buffer[(T, H, W)].append(sample)
            self.size += 1
            if len(self.buffer[(T, H, W)]) == self.batch_size:
                yield self.buffer[(T, H, W)]
                self.size -= self.batch_size
                self.buffer[(T, H, W)] = []
            if self.size > self.max_buf and (len(self.buffer[(T, H, W)]) > 0):
                self.size -= len(self.buffer[(T, H, W)])
                yield self.buffer[(T, H, W)]
                self.buffer[(T, H, W)] = []
        
        # 输出剩余的批次
        for bucket, samples in self.buffer.items():
            if len(samples) > 0:
                yield samples


def append_section_idx_to_latent_cache_path(latent_cache_path: str, section_idx: int) -> str:
    """为缓存路径添加section索引"""
    tokens = latent_cache_path.split("_")
    tokens[-3] = f"{tokens[-3]}-{section_idx:04d}"
    return "_".join(tokens)


@torch.no_grad()
def extract_framepack(
    vae: AutoencoderKLCausal3D,
    feature_extractor: SiglipImageProcessor,
    image_encoder: SiglipVisionModel,
    meta_files: List[str],
    output_base_dir: str,
    sample_n_frames: int,
    target_size: Tuple[int, int],
    latent_window_size: int = 16,
    enable_multi_aspect_ratio: bool = False,
    use_stride: bool = False,
    batch_size: Optional[int] = None,
    vanilla_sampling: bool = False,
    one_frame: bool = False,
    one_frame_no_2x: bool = False,
    one_frame_no_4x: bool = False,
):
    """FramePack专用的提取函数
    
    这个函数负责：
    1. 加载和预处理视频数据
    2. 生成FramePack所需的所有数据结构：
       - clean_latents: 起始帧 + 历史帧
       - clean_latent_indices: clean_latents的索引
       - clean_latents_2x: 2x历史帧
       - clean_latent_2x_indices: 2x历史帧索引
       - clean_latents_4x: 4x历史帧
       - clean_latent_4x_indices: 4x历史帧索引
       - latent_indices: 目标帧索引
       - image_embeddings: 图像编码
    3. 按section保存缓存文件
    """
    
    dataset = FramePackVideoDataset(
        meta_files=meta_files,
        latent_cache_dir=output_base_dir,
        sample_size=target_size,
        sample_n_frames=sample_n_frames,
        latent_window_size=latent_window_size,
        is_center_crop=True,
        enable_multi_aspect_ratio=enable_multi_aspect_ratio,
        vae_time_compression_ratio=vae.time_compression_ratio,
        use_stride=use_stride,
        vanilla_sampling=vanilla_sampling,
        one_frame=one_frame,
    )
    
    if batch_size is not None:
        dataset = MultiBucketDataset(dataset, batch_size=batch_size)

    dataloader = DataLoader(
        dataset,
        batch_size=None,
        collate_fn=dataset.collate_fn if batch_size is not None else None,
        shuffle=False,
        num_workers=8,
        prefetch_factor=4,
        pin_memory=False,
    )

    normalize_fn = transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5], inplace=True)

    # 创建JSON保存目录
    save_json_path = Path(output_base_dir) / "json_path"
    if not os.path.exists(save_json_path):
        os.makedirs(save_json_path, exist_ok=True)

    for i, item in enumerate(dataloader):
        print(f"Processing FramePack latent extraction {i}")
        
        if batch_size is None:
            if item.get("valid", True) is False:
                continue
            item["videoid"] = [item["videoid"]]
            item["valid"] = [item["valid"]]
            item["prompt"] = [item["prompt"]]
            item["video_path"] = [item["video_path"]]

        try:
            pixel_values = item["pixel_values"]
            pixel_values = pixel_values.to(device=vae.device, dtype=vae.dtype)
            pixel_values = pixel_values / 255.
            pixel_values = normalize_fn(pixel_values)
            
            if pixel_values.ndim == 4:
                pixel_values = pixel_values.unsqueeze(0)
            pixel_values = rearrange(pixel_values, "b f c h w -> b c f h w")
            
            # 转换为FramePack格式
            contents = pixel_values * 127.5 + 127.5  # 转换回[0, 255]范围
            contents = contents.to(torch.uint8)
            contents = contents.permute(0, 2, 3, 4, 1).contiguous()  # B, F, H, W, C
            
            # 创建ItemInfo对象
            batch_items = []
            for k in range(contents.shape[0]):
                if not item["valid"][k]:
                    continue
                    
                # 创建ItemInfo对象
                item_info = ItemInfo(
                    item_key=item["videoid"][k],
                    content=contents[k].cpu().numpy(),  # F, H, W, C
                    frame_count=contents.shape[1],
                    original_size=(contents.shape[3], contents.shape[2]),
                    latent_cache_path=f"{item['videoid'][k]}_framepack.safetensors",
                    fp_latent_window_size=latent_window_size,
                    fp_1f_clean_indices=[0] if one_frame else None,
                    fp_1f_target_index=latent_window_size if one_frame else None,
                    fp_1f_no_post=False,
                )
                batch_items.append(item_info)
            
            if not batch_items:
                continue
                
            # 使用FramePack的编码和保存逻辑
            # 这里会生成所有FramePack所需的数据结构
            encode_and_save_batch_framepack(
                vae=vae,
                feature_extractor=feature_extractor,
                image_encoder=image_encoder,
                batch=batch_items,
                vanilla_sampling=vanilla_sampling,
                one_frame=one_frame,
                one_frame_no_2x=one_frame_no_2x,
                one_frame_no_4x=one_frame_no_4x,
            )
            
            # 保存元数据
            for k, item_info in enumerate(batch_items):
                data = {
                    "video_id": item["videoid"][k],
                    "video_path": item["video_path"][k],
                    "prompt": item["prompt"][k],
                    "frame_count": item_info.frame_count,
                    "latent_window_size": latent_window_size,
                    "vanilla_sampling": vanilla_sampling,
                    "one_frame": one_frame,
                }
                json_path = save_json_path / f"{item['videoid'][k]}.json"
                with open(json_path, "w", encoding='utf-8') as f:
                    json.dump(data, f, ensure_ascii=False)
                    
        except Exception as e:
            print(f"Error processing batch {i}: {e}")
            traceback.print_exc()


def encode_and_save_batch_framepack(
    vae: AutoencoderKLCausal3D,
    feature_extractor: SiglipImageProcessor,
    image_encoder: SiglipVisionModel,
    batch: List[ItemInfo],
    vanilla_sampling: bool = False,
    one_frame: bool = False,
    one_frame_no_2x: bool = False,
    one_frame_no_4x: bool = False,
):
    """FramePack专用的编码和保存函数
    
    这个函数负责生成FramePack所需的所有数据结构：
    
    1. 基础数据：
       - latents: VAE编码后的latent frames
       - image_embeddings: 图像编码器输出的特征
    
    2. FramePack特定数据结构：
       - clean_latents: 起始帧 + 历史帧 (用于条件生成)
       - clean_latent_indices: clean_latents对应的索引
       - clean_latents_2x: 2x历史帧 (用于2x下采样历史)
       - clean_latent_2x_indices: 2x历史帧索引
       - clean_latents_4x: 4x历史帧 (用于4x下采样历史)
       - clean_latent_4x_indices: 4x历史帧索引
       - latent_indices: 目标帧的索引
    
    3. 两种模式：
       - 推理模式 (vanilla_sampling=False): 使用Inverted anti-drifting策略
       - Vanilla模式 (vanilla_sampling=True): 使用传统自回归采样
    """
    
    if one_frame:
        # 单帧模式处理
        encode_and_save_batch_one_frame_framepack(
            vae, feature_extractor, image_encoder, batch, vanilla_sampling, one_frame_no_2x, one_frame_no_4x
        )
        return

    latent_window_size = batch[0].fp_latent_window_size

    # 堆叠批次数据
    contents = torch.stack([torch.from_numpy(item.content) for item in batch])
    if len(contents.shape) == 4:
        contents = contents.unsqueeze(1)

    contents = contents.permute(0, 4, 1, 2, 3).contiguous()  # B, C, F, H, W
    contents = contents.to(vae.device, dtype=vae.dtype)
    contents = contents / 127.5 - 1.0  # 归一化到[-1, 1]

    height, width = contents.shape[3], contents.shape[4]
    if height < 8 or width < 8:
        item = batch[0]
        raise ValueError(f"Image or video size too small: {item.item_key} and {len(batch) - 1} more, size: {item.original_size}")

    # 计算latent帧数 (4n+1格式)
    latent_f = (batch[0].frame_count - 1) // 4 + 1

    # 计算section数量
    total_latent_sections = math.floor((latent_f - 1) / latent_window_size)
    if total_latent_sections < 1:
        min_frames_needed = latent_window_size * 4 + 1
        print(f"⚠️  Skipping batch with insufficient frames: {batch[0].frame_count} frames ({latent_f} latent frames), minimum required: {min_frames_needed} frames ({latent_window_size+1} latent frames)")
        return

    # 对齐的latent帧数
    latent_f_aligned = total_latent_sections * latent_window_size + 1

    # 对齐的视频帧数
    frame_count_aligned = (latent_f_aligned - 1) * 4 + 1
    if frame_count_aligned != batch[0].frame_count:
        print(f"Frame count mismatch: required={frame_count_aligned} != actual={batch[0].frame_count}, trimming to {frame_count_aligned}")
        contents = contents[:, :, :frame_count_aligned, :, :]

    latent_f = latent_f_aligned

    # VAE编码 - 生成基础latents
    latents = hunyuan.vae_encode(contents, vae)
    latents = latents.to("cpu")  # (B, C, latent_f, H/8, W/8)

    # 图像编码 - 生成image_embeddings
    images = np.stack([item.content[0] for item in batch], axis=0)  # B, H, W, C

    image_embeddings = []
    with torch.no_grad():
        for image in images:
            if image.shape[-1] == 4:
                image = image[..., :3]
            image_encoder_output = hf_clip_vision_encode(image, feature_extractor, image_encoder)
            image_embeddings.append(image_encoder_output.last_hidden_state)
    image_embeddings = torch.cat(image_embeddings, dim=0)  # B, LEN, 1152
    image_embeddings = image_embeddings.to("cpu")

    if not vanilla_sampling:
        # 推理模式处理 - 使用Inverted anti-drifting策略
        print(f"使用推理模式处理 {total_latent_sections} 个sections")
        
        # padding是反向的，用于推理 (从未来到过去)
        latent_paddings = list(reversed(range(total_latent_sections)))
        # 注意：推理的padding技巧，详见论文
        if total_latent_sections > 4:
            latent_paddings = [3] + [2] * (total_latent_sections - 3) + [1, 0]

        for b, item in enumerate(batch):
            original_latent_cache_path = item.latent_cache_path
            video_lat = latents[b : b + 1]

            # 模拟推理步骤 (历史latents)
            # 注意：在推理中，history_latents存储*生成的*未来latents
            # 这里，对于缓存，我们只需要它的形状和类型用于clean_* tensors
            # 实际内容不太重要，因为clean_*会被覆盖
            history_latents = torch.zeros(
                (1, video_lat.shape[1], 1 + 2 + 16, video_lat.shape[3], video_lat.shape[4]), dtype=video_lat.dtype
            )  # C=16 for HY

            latent_f_index = latent_f - latent_window_size  # 从最后一个section开始
            section_index = total_latent_sections - 1

            for latent_padding in latent_paddings:
                is_last_section = section_index == 0  # 推理顺序中的最后一个section == 时间上的第一个section
                latent_padding_size = latent_padding * latent_window_size
                if is_last_section:
                    assert latent_f_index == 1, "Last section should be starting from frame 1"

                # 生成索引 (与推理相同)
                indices = torch.arange(0, sum([1, latent_padding_size, latent_window_size, 1, 2, 16])).unsqueeze(0)
                (
                    clean_latent_indices_pre,  # 起始latent的索引
                    blank_indices,             # padding的索引 (推理中的未来上下文)
                    latent_indices,            # 要预测的目标latents的索引
                    clean_latent_indices_post, # 最近历史帧的索引
                    clean_latent_2x_indices,   # 接下来2个历史帧的索引
                    clean_latent_4x_indices,   # 接下来16个历史帧的索引
                ) = indices.split([1, latent_padding_size, latent_window_size, 1, 2, 16], dim=1)

                # clean_latents的索引 (起始 + 最近历史)
                clean_latent_indices = torch.cat([clean_latent_indices_pre, clean_latent_indices_post], dim=1)

                # 准备clean latents (模拟推理)
                clean_latents_pre = video_lat[:, :, 0:1, :, :]  # 总是第一帧 (start_latent)
                clean_latents_post, clean_latents_2x, clean_latents_4x = history_latents[:, :, : 1 + 2 + 16, :, :].split(
                    [1, 2, 16], dim=2
                )
                clean_latents = torch.cat([clean_latents_pre, clean_latents_post], dim=2)  # 组合起始帧 + 占位符

                # 这个section的目标latents (ground truth)
                target_latents = video_lat[:, :, latent_f_index : latent_f_index + latent_window_size, :, :]

                # 保存缓存 (文件路径在item.latent_cache_path模式内)，移除batch维度
                item.latent_cache_path = append_section_idx_to_latent_cache_path(original_latent_cache_path, section_index)
                save_latent_cache_framepack(
                    item_info=item,
                    latent=target_latents.squeeze(0),  # 这个section的ground truth
                    latent_indices=latent_indices.squeeze(0),  # ground truth section的索引
                    clean_latents=clean_latents.squeeze(0),  # 起始帧 + 历史占位符
                    clean_latent_indices=clean_latent_indices.squeeze(0),  # 起始帧 + 历史占位符的索引
                    clean_latents_2x=clean_latents_2x.squeeze(0),  # 历史占位符
                    clean_latent_2x_indices=clean_latent_2x_indices.squeeze(0),  # 历史占位符的索引
                    clean_latents_4x=clean_latents_4x.squeeze(0),  # 历史占位符
                    clean_latent_4x_indices=clean_latent_4x_indices.squeeze(0),  # 历史占位符的索引
                    image_embeddings=image_embeddings[b],
                )

                if is_last_section:  # 如果这是推理中生成的第一个section (时间=0)
                    # 历史获得起始帧 + 生成的第一个section
                    generated_latents_for_history = video_lat[:, :, : latent_window_size + 1, :, :]
                else:
                    # 历史获得生成的当前section
                    generated_latents_for_history = target_latents  # 使用真实latents作为生成的替代

                history_latents = torch.cat([generated_latents_for_history, history_latents], dim=2)

                section_index -= 1
                latent_f_index -= latent_window_size

    else:
        # Vanilla采样模式处理
        print(f"使用Vanilla采样模式处理 {total_latent_sections} 个sections")
        
        for b, item in enumerate(batch):
            original_latent_cache_path = item.latent_cache_path
            video_lat = latents[b : b + 1]  # 保持batch维度: 1, C, F_aligned, H, W
            img_emb = image_embeddings[b]  # LEN, 1152

            for section_index in range(total_latent_sections):
                target_start_f = section_index * latent_window_size + 1
                target_end_f = target_start_f + latent_window_size
                target_latents = video_lat[:, :, target_start_f:target_end_f, :, :]
                start_latent = video_lat[:, :, 0:1, :, :]

                # 准备clean latents (Vanilla)
                clean_latents_total_count = 1 + 2 + 16
                history_latents = torch.zeros(
                    size=(1, 16, clean_latents_total_count, video_lat.shape[-2], video_lat.shape[-1]),
                    device=video_lat.device,
                    dtype=video_lat.dtype,
                )

                history_start_f = 0
                video_start_f = target_start_f - clean_latents_total_count
                copy_count = clean_latents_total_count
                if video_start_f < 0:
                    history_start_f = -video_start_f
                    copy_count = clean_latents_total_count - history_start_f
                    video_start_f = 0
                if copy_count > 0:
                    history_latents[:, :, history_start_f:] = video_lat[:, :, video_start_f : video_start_f + copy_count, :, :]

                # 生成索引 (Vanilla): 从FramePack-F1复制
                indices = torch.arange(0, sum([1, 16, 2, 1, latent_window_size])).unsqueeze(0)
                (
                    clean_latent_indices_start,
                    clean_latent_4x_indices,
                    clean_latent_2x_indices,
                    clean_latent_1x_indices,
                    latent_indices,
                ) = indices.split([1, 16, 2, 1, latent_window_size], dim=1)
                clean_latent_indices = torch.cat([clean_latent_indices_start, clean_latent_1x_indices], dim=1)

                clean_latents_4x, clean_latents_2x, clean_latents_1x = history_latents.split([16, 2, 1], dim=2)
                clean_latents = torch.cat([start_latent, clean_latents_1x], dim=2)

                # 保存缓存
                item.latent_cache_path = append_section_idx_to_latent_cache_path(original_latent_cache_path, section_index)
                save_latent_cache_framepack(
                    item_info=item,
                    latent=target_latents.squeeze(0),
                    latent_indices=latent_indices.squeeze(0),  # 目标section i的索引
                    clean_latents=clean_latents.squeeze(0),  # 过去的clean frames
                    clean_latent_indices=clean_latent_indices.squeeze(0),  # clean_latents_pre/post的索引
                    clean_latents_2x=clean_latents_2x.squeeze(0),  # 过去的clean frames (2x)
                    clean_latent_2x_indices=clean_latent_2x_indices.squeeze(0),  # clean_latents_2x的索引
                    clean_latents_4x=clean_latents_4x.squeeze(0),  # 过去的clean frames (4x)
                    clean_latent_4x_indices=clean_latent_4x_indices.squeeze(0),  # clean_latents_4x的索引
                    image_embeddings=img_emb,
                    # 注意：我们不显式保存past_offset_indices，
                    # 但其大小影响其他索引的绝对值。
                )


def encode_and_save_batch_one_frame_framepack(
    vae: AutoencoderKLCausal3D,
    feature_extractor: SiglipImageProcessor,
    image_encoder: SiglipVisionModel,
    batch: List[ItemInfo],
    vanilla_sampling: bool = False,
    one_frame_no_2x: bool = False,
    one_frame_no_4x: bool = False,
):
    """单帧模式的编码和保存函数"""
    
    # 预处理内容
    contents = torch.stack([torch.from_numpy(item.content) for item in batch])
    contents = contents.permute(0, 4, 1, 2, 3).contiguous()  # B, C, F, H, W
    contents = contents.to(vae.device, dtype=vae.dtype)
    contents = contents / 127.5 - 1.0  # 归一化到[-1, 1]

    # VAE编码
    latents = [hunyuan.vae_encode(contents[:, :, idx : idx + 1], vae).to("cpu") for idx in range(contents.shape[2])]
    latents = torch.cat(latents, dim=2)  # B, C, F, H/8, W/8

    # 图像编码
    images = [item.content[0] for item in batch]

    image_embeddings = []
    with torch.no_grad():
        for image in images:
            if image.shape[-1] == 4:
                image = image[..., :3]
            image_encoder_output = hf_clip_vision_encode(image, feature_extractor, image_encoder)
            image_embeddings.append(image_encoder_output.last_hidden_state)
    image_embeddings = torch.cat(image_embeddings, dim=0)  # B, LEN, 1152
    image_embeddings = image_embeddings.to("cpu")

    # 保存缓存
    for b, item in enumerate(batch):
        clean_latent_indices = item.fp_1f_clean_indices
        if clean_latent_indices is None or len(clean_latent_indices) == 0:
            logger.warning(f"Item {item.item_key} has no clean_latent_indices defined, using default indices for one frame training.")
            clean_latent_indices = [0]

        if not item.fp_1f_no_post:
            clean_latent_indices = clean_latent_indices + [1 + item.fp_latent_window_size]
        clean_latent_indices = torch.Tensor(clean_latent_indices).long()

        latent_index = torch.Tensor([item.fp_1f_target_index]).long()

        clean_latents_2x = None
        clean_latents_4x = None

        if one_frame_no_2x:
            clean_latent_2x_indices = None
        else:
            index = 1 + item.fp_latent_window_size + 1
            clean_latent_2x_indices = torch.arange(index, index + 2)

        if one_frame_no_4x:
            clean_latent_4x_indices = None
        else:
            index = 1 + item.fp_latent_window_size + 1 + 2
            clean_latent_4x_indices = torch.arange(index, index + 16)

        # 准备clean latents
        clean_latents = latents[b, :, :-1]  # C, F, H, W
        if not item.fp_1f_no_post:
            clean_latents = F.pad(clean_latents, (0, 0, 0, 0, 0, 1), value=0.0)  # C, F+1, H, W

        # 目标latents
        target_latents = latents[b, :, -1:]  # C, 1, H, W

        print(f"Saving cache for item {item.item_key} at {item.latent_cache_path}. no_post: {item.fp_1f_no_post}")
        print(f"  Clean latent indices: {clean_latent_indices}, latent index: {latent_index}")
        print(f"  Clean latents: {clean_latents.shape}, target latents: {target_latents.shape}")
        print(f"  Clean latents 2x indices: {clean_latent_2x_indices}, clean latents 4x indices: {clean_latent_4x_indices}")
        print(f"  Clean latents 2x: {clean_latents_2x.shape if clean_latents_2x is not None else 'None'}, "
              f"Clean latents 4x: {clean_latents_4x.shape if clean_latents_4x is not None else 'None'}")
        print(f"  Image embeddings: {image_embeddings[b].shape}")

        # 保存缓存
        save_latent_cache_framepack(
            item_info=item,
            latent=target_latents,
            latent_indices=latent_index,
            clean_latents=clean_latents,
            clean_latent_indices=clean_latent_indices,
            clean_latents_2x=clean_latents_2x,
            clean_latent_2x_indices=clean_latent_2x_indices,
            clean_latents_4x=clean_latents_4x,
            clean_latent_4x_indices=clean_latent_4x_indices,
            image_embeddings=image_embeddings[b],
        )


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
    extract_framepack(
        vae=vae,
        feature_extractor=feature_extractor,
        image_encoder=image_encoder,
        meta_files=args.meta_files,
        output_base_dir=args.output_base_dir,
        sample_n_frames=args.sample_n_frames,
        target_size=args.target_size,
        latent_window_size=args.latent_window_size,
        enable_multi_aspect_ratio=args.enable_multi_aspect_ratio,
        use_stride=args.use_stride,
        batch_size=args.batch_size,
        vanilla_sampling=args.vanilla_sampling,
        one_frame=args.one_frame,
        one_frame_no_2x=args.one_frame_no_2x,
        one_frame_no_4x=args.one_frame_no_4x,
    )

    if world_size > 1:
        cleanup_distributed()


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
