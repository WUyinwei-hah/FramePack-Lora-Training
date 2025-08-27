import argparse
import os
import time
from typing import Optional, Union

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from tqdm import tqdm
from transformers import LlamaTokenizerFast, LlamaModel, CLIPTokenizer, CLIPTextModel
from musubi_tuner.dataset import config_utils
from musubi_tuner.dataset.config_utils import BlueprintGenerator, ConfigSanitizer
from musubi_tuner.dataset.image_video_dataset import ARCHITECTURE_FRAMEPACK, ItemInfo, save_text_encoder_output_cache_framepack
import musubi_tuner.cache_text_encoder_outputs as cache_text_encoder_outputs
from musubi_tuner.frame_pack import hunyuan
from musubi_tuner.frame_pack.framepack_utils import load_text_encoder1, load_text_encoder2

import logging

from musubi_tuner.frame_pack.utils import crop_or_pad_yield_mask

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)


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


def encode_and_save_batch(
    tokenizer1: LlamaTokenizerFast,
    text_encoder1: LlamaModel,
    tokenizer2: CLIPTokenizer,
    text_encoder2: CLIPTextModel,
    batch: list[ItemInfo],
    device: torch.device,
):
    prompts = [item.caption for item in batch]

    # encode prompt
    # FramePack's encode_prompt_conds only supports single prompt, so we need to encode each prompt separately
    list_of_llama_vec = []
    list_of_llama_attention_mask = []
    list_of_clip_l_pooler = []
    for prompt in prompts:
        with torch.autocast(device_type=device.type, dtype=text_encoder1.dtype), torch.no_grad():
            # llama_vec, clip_l_pooler = hunyuan.encode_prompt_conds(prompts, text_encoder1, text_encoder2, tokenizer1, tokenizer2)
            llama_vec, clip_l_pooler = hunyuan.encode_prompt_conds(prompt, text_encoder1, text_encoder2, tokenizer1, tokenizer2)
            llama_vec, llama_attention_mask = crop_or_pad_yield_mask(llama_vec, length=512)

        list_of_llama_vec.append(llama_vec.squeeze(0))
        list_of_llama_attention_mask.append(llama_attention_mask.squeeze(0))
        list_of_clip_l_pooler.append(clip_l_pooler.squeeze(0))

    # save prompt cache
    for item, llama_vec, llama_attention_mask, clip_l_pooler in zip(
        batch, list_of_llama_vec, list_of_llama_attention_mask, list_of_clip_l_pooler
    ):
        # save llama_vec and clip_l_pooler to cache
        save_text_encoder_output_cache_framepack(item, llama_vec, llama_attention_mask, clip_l_pooler)


def process_text_encoder_batches_distributed(
    num_workers: int,
    skip_existing: bool,
    batch_size: int,
    datasets: list,
    all_cache_files_for_dataset: list,
    all_cache_paths_for_dataset: set,
    encode_func: callable,
    args: argparse.Namespace,
):
    """分布式处理text encoder batches"""
    rank, world_size = get_rank_and_world_size()
    
    for dataset_idx, dataset in enumerate(datasets):
        if is_main_process():
            print(f"🚀 Starting text encoder processing for dataset [{dataset_idx}] with {world_size} GPUs")
            print(f"📋 Rank distribution: Each GPU handles every {world_size}th batch")
        
        batch_count = 0
        total_items_processed = 0
        total_batches_seen = 0
        
        if is_main_process():
            print(f"🔍 Rank {rank} started processing...")
        elif world_size > 1:
            print(f"🔍 Rank {rank} started processing...")
        
        # 每个进程只处理属于自己rank的batch
        for batch_idx, batch in enumerate(dataset.retrieve_text_encoder_output_cache_batches(num_workers)):
            total_batches_seen += 1
            
            # 使用batch索引进行分片，每个rank只处理属于自己的batch
            if batch_idx % world_size != rank:
                continue  # 跳过不属于当前rank的batch
                
            batch: list[ItemInfo] = batch
            batch_count += 1
            
            # 过滤已存在的缓存
            filtered_batch = []
            for item in batch:
                if skip_existing and item.text_encoder_output_cache_path and os.path.exists(item.text_encoder_output_cache_path):
                    continue
                filtered_batch.append(item)
            
            if skip_existing and len(filtered_batch) == 0:
                if is_main_process() and batch:
                    print(f"All text encoder caches exist for batch starting with {batch[0].item_key}, skipping")
                continue
            
            if not filtered_batch:
                continue
                
            # 统计当前batch的item数量
            current_batch_items = len(filtered_batch)
            total_items_processed += current_batch_items
            
            # 分批处理
            bs = batch_size if batch_size is not None else len(filtered_batch)
            for i in range(0, len(filtered_batch), bs):
                sub_batch = filtered_batch[i : i + bs]
                encode_func(sub_batch)
            
            # 每处理10个batch显示一次进度（仅本地显示，避免分布式同步问题）
            if batch_count % 10 == 0:
                if world_size > 1:
                    print(f"🔄 Rank {rank} Text Encoder Progress: {batch_count}/{total_batches_seen} batches processed, "
                          f"{total_items_processed} items processed")
                else:
                    # 单GPU模式
                    print(f"🔄 Text Encoder Progress: {batch_count}/{total_batches_seen} batches processed, "
                          f"{total_items_processed} items processed")
        
        # 最终统计汇总
        if dist.is_initialized():
            # 汇总所有进程的最终统计信息
            final_stats = torch.tensor([total_batches_seen, batch_count, total_items_processed], 
                                     dtype=torch.long, device=f'cuda:{rank}' if torch.cuda.is_available() else 'cpu')
            dist.all_reduce(final_stats, op=dist.ReduceOp.SUM)
            
            if is_main_process():
                global_total_batches, global_processed_batches, global_total_items = final_stats.tolist()
                print(f"✅ Text Encoder Dataset [{dataset_idx}] Complete! Total: {global_processed_batches}/{global_total_batches} batches, "
                      f"{global_total_items} items processed across all {world_size} GPUs")
                print(f"📊 Average items per batch: {global_total_items/max(global_processed_batches,1):.1f}")
            
            # 每个进程显示自己的统计
            print(f"Rank {rank}: {batch_count} batches, {total_items_processed} items")
            
            dist.barrier()
        else:
            # 单GPU模式
            print(f"✅ Text Encoder Dataset [{dataset_idx}] Complete! Processed {batch_count} batches, {total_items_processed} items")
            print(f"📊 Average items per batch: {total_items_processed/max(batch_count,1):.1f}")


def main_worker(rank, world_size, args):
    """Main worker function for distributed training."""
    if world_size > 1:
        setup_distributed(rank, world_size, args.master_port)
    
    # Set device for this process
    device = torch.device(f"cuda:{rank}" if torch.cuda.is_available() and world_size > 1 else 
                         (args.device if hasattr(args, "device") and args.device else 
                          ("cuda" if torch.cuda.is_available() else "cpu")))

    # Load dataset config (only log on main process)
    blueprint_generator = BlueprintGenerator(ConfigSanitizer())
    if is_main_process():
        logger.info(f"Load dataset config from {args.dataset_config}")
    user_config = config_utils.load_user_config(args.dataset_config)
    blueprint = blueprint_generator.generate(user_config, args, architecture=ARCHITECTURE_FRAMEPACK)
    train_dataset_group = config_utils.generate_dataset_group_by_blueprint(blueprint.dataset_group)

    datasets = train_dataset_group.datasets

    # prepare cache files and paths: all_cache_files_for_dataset = existing cache files, all_cache_paths_for_dataset = all cache paths in the dataset
    all_cache_files_for_dataset, all_cache_paths_for_dataset = cache_text_encoder_outputs.prepare_cache_files_and_paths(datasets)

    # load text encoder
    if is_main_process():
        logger.info("Loading text encoders...")
    tokenizer1, text_encoder1 = load_text_encoder1(args, args.fp8_llm, device)
    tokenizer2, text_encoder2 = load_text_encoder2(args)
    text_encoder2.to(device)

    # 注意：text encoder缓存时也不需要DDP，因为是推理模式
    
    if is_main_process():
        logger.info(f"Using {world_size} GPUs for text encoder processing")

    # Encode with Text Encoders
    if is_main_process():
        logger.info("Encoding with Text Encoders")

    def encode_for_text_encoder(batch: list[ItemInfo]):
        encode_and_save_batch(tokenizer1, text_encoder1, tokenizer2, text_encoder2, batch, device)

    process_text_encoder_batches_distributed(
        args.num_workers,
        args.skip_existing,
        args.batch_size,
        datasets,
        all_cache_files_for_dataset,
        all_cache_paths_for_dataset,
        encode_for_text_encoder,
        args,
    )

    # 同步所有进程
    if dist.is_initialized():
        dist.barrier()

    # 只有主进程处理文件清理
    if is_main_process():
        # remove cache files not in dataset
        cache_text_encoder_outputs.post_process_cache_files(datasets, all_cache_files_for_dataset, all_cache_paths_for_dataset, args.keep_cache)

    # Clean up distributed environment
    if world_size > 1:
        cleanup_distributed()


def framepack_setup_parser(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    parser.add_argument("--text_encoder1", type=str, required=True, help="Text Encoder 1 directory")
    parser.add_argument("--text_encoder2", type=str, required=True, help="Text Encoder 2 directory")
    parser.add_argument("--fp8_llm", action="store_true", help="use fp8 for Text Encoder 1 (LLM)")
    
    # 分布式训练参数
    parser.add_argument(
        "--world_size", 
        type=int, 
        default=1, 
        help="Number of GPUs to use for distributed processing"
    )
    parser.add_argument(
        "--master_port", 
        type=str, 
        default="12356", 
        help="Master port for distributed processing (different from latent caching)"
    )
    
    return parser


def main():
    parser = cache_text_encoder_outputs.setup_parser_common()
    parser = framepack_setup_parser(parser)

    args = parser.parse_args()

    # Check if we should use distributed training
    if args.world_size > 1:
        if not torch.cuda.is_available():
            raise ValueError("CUDA is required for distributed training")
        if torch.cuda.device_count() < args.world_size:
            raise ValueError(f"Requested {args.world_size} GPUs but only {torch.cuda.device_count()} are available")
        
        logger.info(f"Starting distributed text encoder processing with {args.world_size} GPUs")
        # Use torch.multiprocessing to spawn processes
        mp.spawn(main_worker, args=(args.world_size, args), nprocs=args.world_size, join=True)
    else:
        # Single GPU/CPU training
        main_worker(0, 1, args)


if __name__ == "__main__":
    main() 