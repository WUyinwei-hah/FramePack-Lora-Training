#!/usr/bin/env python3
"""
FramePack统一缓存脚本 - Latent和Text一起处理

这个脚本将latent缓存和text encoder缓存合并到一个统一的处理逻辑中。
每个样本同时处理VAE编码、CLIP视觉编码和文本编码，避免同步问题。

新增功能：
1. Checkpoint支持 - 可以保存和恢复处理进度
2. 多GPU支持 - 使用torch.distributed进行分布式处理  
3. 错误处理 - 可以跳过异常数据并记录详细错误信息
"""

import argparse
import json
import logging
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler
from torchvision import transforms
from tqdm import tqdm

# FramePack imports
from musubi_tuner.dataset import config_utils
from musubi_tuner.dataset.config_utils import BlueprintGenerator, ConfigSanitizer
from musubi_tuner.dataset.image_video_dataset import BaseDataset, ItemInfo
from musubi_tuner.frame_pack import hunyuan
from musubi_tuner.frame_pack.framepack_utils import load_image_encoders, load_vae
from musubi_tuner.hunyuan_model.autoencoder_kl_causal_3d import AutoencoderKLCausal3D
from musubi_tuner.frame_pack.clip_vision import hf_clip_vision_encode
from musubi_tuner.cache_latents import preprocess_contents
from transformers import SiglipImageProcessor, SiglipVisionModel, CLIPTextModel, T5EncoderModel

# 设置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class UnifiedCacheProcessor:
    """统一的缓存处理器，同时处理latent和text"""
    
    def __init__(self, args):
        self.args = args
        self.rank = int(os.environ.get('LOCAL_RANK', 0)) if args.multi_gpu else 0
        self.world_size = int(os.environ.get('WORLD_SIZE', 1)) if args.multi_gpu else 1
        self.device = torch.device(f'cuda:{self.rank}')
        
        # 错误处理相关
        self.error_count = 0
        self.error_log = []
        
        # 初始化分布式训练
        if args.multi_gpu:
            self.init_distributed()
        
        # 加载模型
        self.load_models()
        
        # 加载数据集
        self.load_dataset()
    
    def init_distributed(self):
        """初始化分布式训练"""
        dist.init_process_group(
            backend='nccl',
            init_method=f'tcp://localhost:{self.args.master_port}',
            rank=self.rank,
            world_size=self.world_size
        )
        torch.cuda.set_device(self.rank)
        
        if self.rank == 0:
            logger.info(f"初始化分布式训练，world_size={self.world_size}")
    
    def load_models(self):
        """加载所有必要的模型"""
        logger.info("正在加载模型...")
        
        # 设置设备
        device_str = "cpu"  # 先加载到CPU，稍后移动到GPU
        
        # 加载VAE
        self.vae = load_vae(
            self.args.vae, 
            self.args.vae_chunk_size, 
            self.args.vae_spatial_tile_sample_min_size, 
            self.device
        )
        
        if self.args.multi_gpu:
            self.vae = DDP(self.vae, device_ids=[self.rank])
        
        # 加载CLIP视觉编码器
        self.feature_extractor, self.image_encoder = load_image_encoders(self.args)
        self.image_encoder.to(self.device)
        
        if self.args.multi_gpu:
            self.image_encoder = DDP(self.image_encoder, device_ids=[self.rank])
        
        # 加载文本编码器
        from musubi_tuner.frame_pack.framepack_utils import load_text_encoder1, load_text_encoder2
        
        self.tokenizer1, self.text_encoder1 = load_text_encoder1(self.args, self.args.fp8_llm, self.device)
        self.text_encoder1.eval()
        
        if self.args.multi_gpu:
            self.text_encoder1 = DDP(self.text_encoder1, device_ids=[self.rank])
        
        # 如果有第二个文本编码器
        if hasattr(self.args, 'text_encoder2') and self.args.text_encoder2:
            self.tokenizer2, self.text_encoder2 = load_text_encoder2(self.args)
            self.text_encoder2.eval()
            self.text_encoder2.to(self.device)
            
            if self.args.multi_gpu:
                self.text_encoder2 = DDP(self.text_encoder2, device_ids=[self.rank])
        else:
            self.tokenizer2 = None
            self.text_encoder2 = None
        
        # 设置数据类型
        self.weight_dtype = torch.bfloat16 if self.args.mixed_precision == "bf16" else torch.float16 if self.args.mixed_precision == "fp16" else torch.float32
        
        logger.info("模型加载完成")
    
    def load_dataset(self):
        """加载数据集"""
        # 这里需要根据具体的数据集配置来实现
        # 暂时用伪代码表示
        from musubi_tuner import config_util
        
        # 加载配置
        self.dataset_config = config_util.load_config_from_file(self.args.dataset_config)
        
        # 创建数据集
        self.datasets = []
        for dataset_config in self.dataset_config.datasets:
            dataset = train_util.load_arbitrary_dataset(dataset_config)
            self.datasets.append(dataset)
        
        # 创建分布式采样器（如果使用多GPU）
        if self.args.multi_gpu:
            self.samplers = [DistributedSampler(dataset, 
                                              num_replicas=self.world_size,
                                              rank=self.rank,
                                              shuffle=False) for dataset in self.datasets]
        else:
            self.samplers = [None] * len(self.datasets)
        
        # 创建数据加载器
        self.dataloaders = []
        for dataset, sampler in zip(self.datasets, self.samplers):
            dataloader = DataLoader(
                dataset,
                batch_size=self.args.batch_size,
                sampler=sampler,
                num_workers=self.args.num_workers,
                pin_memory=True,
                drop_last=False
            )
            self.dataloaders.append(dataloader)
    
    def save_checkpoint(self, dataset_idx: int, batch_idx: int, processed_items: List[str]):
        """保存checkpoint"""
        if not self.args.checkpoint_dir or self.rank != 0:
            return
        
        os.makedirs(self.args.checkpoint_dir, exist_ok=True)
        
        checkpoint_data = {
            'dataset_idx': dataset_idx,
            'batch_idx': batch_idx,
            'processed_items': processed_items,
            'error_count': self.error_count,
            'timestamp': time.strftime('%Y-%m-%d %H:%M:%S')
        }
        
        checkpoint_file = os.path.join(
            self.args.checkpoint_dir,
            f"checkpoint_unified_dataset_{dataset_idx}.json"
        )
        
        with open(checkpoint_file, 'w') as f:
            json.dump(checkpoint_data, f, indent=2)
        
        logger.info(f"Checkpoint已保存: {checkpoint_file}")
    
    def load_checkpoint(self) -> Tuple[int, int, List[str]]:
        """加载checkpoint"""
        if not self.args.resume_from_checkpoint:
            return 0, 0, []
        
        if not os.path.exists(self.args.resume_from_checkpoint):
            logger.warning(f"Checkpoint文件不存在: {self.args.resume_from_checkpoint}")
            return 0, 0, []
        
        with open(self.args.resume_from_checkpoint, 'r') as f:
            checkpoint_data = json.load(f)
        
        dataset_idx = checkpoint_data.get('dataset_idx', 0)
        batch_idx = checkpoint_data.get('batch_idx', 0)
        processed_items = checkpoint_data.get('processed_items', [])
        self.error_count = checkpoint_data.get('error_count', 0)
        
        logger.info(f"从checkpoint恢复: dataset={dataset_idx}, batch={batch_idx}, "
                   f"processed={len(processed_items)}, errors={self.error_count}")
        
        return dataset_idx, batch_idx, processed_items
    
    def log_error(self, item_key: str, error: str, error_type: str = "processing"):
        """记录错误信息"""
        self.error_count += 1
        
        error_info = {
            'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
            'item_key': item_key,
            'error_type': error_type,
            'error': str(error),
            'traceback': traceback.format_exc()
        }
        
        self.error_log.append(error_info)
        
        # 保存到文件（只有rank 0保存）
        if self.args.error_log_file and self.rank == 0:
            try:
                # 读取现有错误日志
                if os.path.exists(self.args.error_log_file):
                    with open(self.args.error_log_file, 'r') as f:
                        existing_errors = json.load(f)
                else:
                    existing_errors = []
                
                # 添加新错误
                existing_errors.append(error_info)
                
                # 保存更新后的错误日志
                with open(self.args.error_log_file, 'w') as f:
                    json.dump(existing_errors, f, indent=2)
                    
            except Exception as e:
                logger.error(f"保存错误日志失败: {e}")
        
        logger.error(f"处理错误 [{item_key}]: {error}")
    
    def process_sample_unified(self, sample_data) -> Tuple[bool, Dict[str, Any]]:
        """统一处理单个样本的latent和text"""
        try:
            results = {}
            
            # 1. 处理视频latent（VAE编码）
            if 'video' in sample_data:
                video = sample_data['video'].to(self.device, dtype=self.weight_dtype)
                
                with torch.no_grad():
                    # VAE编码
                    if self.args.f1:
                        # FramePack-F1模式
                        latent = self.vae.encode_video_f1(video)
                    elif self.args.one_frame:
                        # 单帧模式
                        latent = self.vae.encode_frame(video[:, 0])  # 只编码第一帧
                    else:
                        # 正常视频编码
                        latent = self.vae.encode_video(
                            video,
                            chunk_size=self.args.vae_chunk_size,
                            tile_sample_min_size=self.args.vae_spatial_tile_sample_min_size
                        )
                
                results['video_latent'] = latent.cpu()
            
            # 2. 处理图像latent（CLIP视觉编码）
            if 'image' in sample_data:
                image = sample_data['image'].to(self.device, dtype=self.weight_dtype)
                
                with torch.no_grad():
                    image_latent = self.clip_vision.encode_image(image)
                
                results['image_latent'] = image_latent.cpu()
            
            # 3. 处理文本编码
            if 'text' in sample_data:
                text = sample_data['text']
                
                with torch.no_grad():
                    # 第一个文本编码器
                    text_embeds1 = self.text_encoder1.encode_text(text)
                    results['text_embeds1'] = text_embeds1.cpu()
                    
                    # 第二个文本编码器（如果存在）
                    if self.text_encoder2:
                        text_embeds2 = self.text_encoder2.encode_text(text)
                        results['text_embeds2'] = text_embeds2.cpu()
            
            return True, results
            
        except Exception as e:
            return False, {'error': str(e)}
    
    def process_batch_safe(self, batch, batch_items: List[str]) -> List[Tuple[str, bool, Dict[str, Any]]]:
        """安全的批处理，包含错误处理"""
        results = []
        
        for i, (sample_data, item_key) in enumerate(zip(batch, batch_items)):
            try:
                success, result = self.process_sample_unified(sample_data)
                
                if success:
                    results.append((item_key, True, result))
                else:
                    if self.args.skip_errors:
                        self.log_error(item_key, result.get('error', 'Unknown error'))
                        results.append((item_key, False, {}))
                    else:
                        raise Exception(f"处理失败: {result.get('error', 'Unknown error')}")
                
            except Exception as e:
                if self.args.skip_errors:
                    self.log_error(item_key, str(e))
                    results.append((item_key, False, {}))
                else:
                    raise e
                
                # 检查错误数量限制
                if self.args.max_errors and self.error_count >= self.args.max_errors:
                    logger.error(f"达到最大错误数量限制 ({self.args.max_errors})，停止处理")
                    break
        
        return results
    
    def save_cache_results(self, results: List[Tuple[str, bool, Dict[str, Any]]]):
        """保存缓存结果"""
        for item_key, success, result_data in results:
            if not success:
                continue
            
            # 构建输出路径
            cache_dir = Path(self.args.output_dir) / "cache"
            cache_dir.mkdir(parents=True, exist_ok=True)
            
            # 保存每个结果
            item_cache_dir = cache_dir / item_key
            item_cache_dir.mkdir(parents=True, exist_ok=True)
            
            for key, data in result_data.items():
                output_file = item_cache_dir / f"{key}.pt"
                torch.save(data, output_file)
    
    def run(self):
        """运行统一缓存处理"""
        logger.info("开始统一缓存处理（latent + text）")
        
        # 加载checkpoint
        start_dataset_idx, start_batch_idx, processed_items = self.load_checkpoint()
        processed_items_set = set(processed_items)
        
        total_processed = 0
        all_processed_items = processed_items.copy()
        
        # 遍历所有数据集
        for dataset_idx, dataloader in enumerate(self.dataloaders):
            # 如果从checkpoint恢复，跳过已处理的数据集
            if dataset_idx < start_dataset_idx:
                continue
            
            logger.info(f"处理数据集 {dataset_idx + 1}/{len(self.dataloaders)}")
            
            # 创建进度条
            pbar = tqdm(dataloader, desc=f"Dataset {dataset_idx}") if self.rank == 0 else dataloader
            
            for batch_idx, batch in enumerate(pbar):
                # 如果从checkpoint恢复，跳过已处理的批次
                if dataset_idx == start_dataset_idx and batch_idx < start_batch_idx:
                    continue
                
                # 生成批次中每个项目的唯一标识
                batch_items = [f"dataset_{dataset_idx}_batch_{batch_idx}_item_{i}" 
                              for i in range(len(batch))]
                
                # 跳过已处理的项目
                unprocessed_batch = []
                unprocessed_items = []
                for item_data, item_key in zip(batch, batch_items):
                    if item_key not in processed_items_set:
                        unprocessed_batch.append(item_data)
                        unprocessed_items.append(item_key)
                
                if not unprocessed_batch:
                    continue
                
                # 安全处理批次
                batch_results = self.process_batch_safe(unprocessed_batch, unprocessed_items)
                
                # 保存结果
                if self.rank == 0:  # 只有主进程保存
                    self.save_cache_results(batch_results)
                
                # 更新已处理项目列表
                for item_key, success, _ in batch_results:
                    if success:
                        all_processed_items.append(item_key)
                        processed_items_set.add(item_key)
                        total_processed += 1
                
                # 保存checkpoint
                if (self.args.save_checkpoint_every and 
                    len(all_processed_items) % self.args.save_checkpoint_every == 0):
                    self.save_checkpoint(dataset_idx, batch_idx + 1, all_processed_items)
                
                # 更新进度条
                if self.rank == 0:
                    pbar.set_postfix({
                        'processed': total_processed,
                        'errors': self.error_count
                    })
        
        # 最终checkpoint
        if self.rank == 0:
            self.save_checkpoint(len(self.dataloaders), 0, all_processed_items)
            logger.info(f"统一缓存处理完成！总处理: {total_processed}, 错误: {self.error_count}")
        
        # 清理分布式训练
        if self.args.multi_gpu:
            dist.destroy_process_group()

def main():
    parser = argparse.ArgumentParser(description="FramePack统一缓存处理")
    
    # 基础参数
    parser.add_argument("--dataset_config", type=str, required=True, help="数据集配置文件")
    parser.add_argument("--output_dir", type=str, default="./cache_output", help="输出目录")
    parser.add_argument("--batch_size", type=int, default=1, help="批大小")
    parser.add_argument("--num_workers", type=int, default=2, help="数据加载器工作进程数")
    
    # 模型路径
    parser.add_argument("--vae", type=str, required=True, help="VAE模型路径")
    parser.add_argument("--image_encoder", type=str, required=True, help="CLIP视觉编码器路径")
    parser.add_argument("--text_encoder1", type=str, required=True, help="第一个文本编码器路径")
    parser.add_argument("--text_encoder2", type=str, help="第二个文本编码器路径（可选）")
    
    # VAE参数
    parser.add_argument("--vae_chunk_size", type=int, default=32, help="VAE分块大小")
    parser.add_argument("--vae_spatial_tile_sample_min_size", type=int, default=128, help="VAE空间瓦片最小大小")
    
    # 训练模式
    parser.add_argument("--f1", action="store_true", help="使用FramePack-F1模式")
    parser.add_argument("--one_frame", action="store_true", help="单帧训练模式")
    
    # 精度设置
    parser.add_argument("--mixed_precision", type=str, default="bf16", choices=["no", "fp16", "bf16"], help="混合精度")
    parser.add_argument("--fp8_llm", action="store_true", help="对LLM使用FP8精度")
    
    # Checkpoint功能
    parser.add_argument("--checkpoint_dir", type=str, help="Checkpoint保存目录")
    parser.add_argument("--resume_from_checkpoint", type=str, help="从指定checkpoint恢复")
    parser.add_argument("--save_checkpoint_every", type=int, default=100, help="每处理多少个样本保存一次checkpoint")
    
    # 多GPU支持
    parser.add_argument("--multi_gpu", action="store_true", help="启用多GPU分布式处理")
    parser.add_argument("--master_port", type=int, default=12355, help="分布式训练主端口")
    
    # 错误处理
    parser.add_argument("--skip_errors", action="store_true", help="跳过处理错误的样本")
    parser.add_argument("--max_errors", type=int, help="最大允许错误数，超过后停止处理")
    parser.add_argument("--error_log_file", type=str, help="错误日志文件路径")
    
    args = parser.parse_args()
    
    # 创建处理器并运行
    processor = UnifiedCacheProcessor(args)
    processor.run()

if __name__ == "__main__":
    main() 