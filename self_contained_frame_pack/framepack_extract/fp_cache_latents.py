from typing import Tuple, List, Dict
import sys
from pathlib import Path
import argparse
import time
import os
import traceback
import random
import numpy as np
from einops import rearrange
from safetensors.torch import load_file
import torch
from torch.utils.data import DataLoader
from torchvision import transforms
from dataset import VideoDataset, MultiBucketDataset, split_video_urls
import json
import glob
from omegaconf import OmegaConf
# 直接从hyvideo/hyvae_extract导入load_vae
import sys
import os
from accelerate import Accelerator, init_empty_weights
from transformers import (
    LlamaTokenizerFast,
    LlamaConfig,
    LlamaModel,
    CLIPTokenizer,
    CLIPTextModel,
    CLIPConfig,
    SiglipImageProcessor,
    SiglipVisionModel,
    SiglipVisionConfig,
)
sys.path.append('/project/llmsvgen/yinwei/HunyuanVideo-I2V')
from hyvideo.vae import load_vae

# 导入image encoder相关函数（简化版本，避免复杂的相对导入）
# 在实际应用中，你可能需要加载真正的image encoder
# try:
#     from ..framepack_utils import load_image_encoders
#     from ..clip_vision import hf_clip_vision_encode
# except ImportError:
#     # 当直接运行此文件时，使用绝对导入
#     sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
#     from framepack_utils import load_image_encoders
#     from clip_vision import hf_clip_vision_encode
FEATURE_EXTRACTOR_CONFIG = {
    "do_convert_rgb": None,
    "do_normalize": True,
    "do_rescale": True,
    "do_resize": True,
    "image_mean": [0.5, 0.5, 0.5],
    "image_processor_type": "SiglipImageProcessor",
    "image_std": [0.5, 0.5, 0.5],
    "processor_class": "SiglipProcessor",
    "resample": 3,
    "rescale_factor": 0.00392156862745098,
    "size": {"height": 384, "width": 384},
}
IMAGE_ENCODER_CONFIG = {
    "_name_or_path": "/home/lvmin/.cache/huggingface/hub/models--black-forest-labs--FLUX.1-Redux-dev/snapshots/1282f955f706b5240161278f2ef261d2a29ad649/image_encoder",
    "architectures": ["SiglipVisionModel"],
    "attention_dropout": 0.0,
    "hidden_act": "gelu_pytorch_tanh",
    "hidden_size": 1152,
    "image_size": 384,
    "intermediate_size": 4304,
    "layer_norm_eps": 1e-06,
    "model_type": "siglip_vision_model",
    "num_attention_heads": 16,
    "num_channels": 3,
    "num_hidden_layers": 27,
    "patch_size": 14,
    "torch_dtype": "bfloat16",
    "transformers_version": "4.46.2",
}

DEVICE = "cuda"
DTYPE = torch.float16

def load_image_encoders(image_encoder_path):

    feature_extractor = SiglipImageProcessor(**FEATURE_EXTRACTOR_CONFIG)

    # single file, split file and directory (contains 'image_encoder') support
    if os.path.isdir(image_encoder_path):
        # load from directory, configs are in the directory
        image_encoder = SiglipVisionModel.from_pretrained(image_encoder_path, subfolder="image_encoder", torch_dtype=torch.float16)
    else:
        # load from file, we create the model with the appropriate config
        config = SiglipVisionConfig(**IMAGE_ENCODER_CONFIG)
        with init_empty_weights():
            image_encoder = SiglipVisionModel._from_config(config, torch_dtype=torch.float16)

        state_dict = load_file(image_encoder_path)

        image_encoder.load_state_dict(state_dict, strict=True, assign=True)

    image_encoder.eval()
    return feature_extractor, image_encoder

def hf_clip_vision_encode(image, feature_extractor, image_encoder):
    assert isinstance(image, np.ndarray)
    assert image.ndim == 3 and image.shape[2] == 3
    assert image.dtype == np.uint8

    preprocessed = feature_extractor.preprocess(images=image, return_tensors="pt").to(
        device=image_encoder.device, dtype=image_encoder.dtype
    )
    image_encoder_output = image_encoder(**preprocessed)

    return image_encoder_output



def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

@torch.no_grad()
def extract(
    vae: torch.nn.Module,
    feature_extractor: SiglipImageProcessor,
    image_encoder: SiglipVisionModel,
    meta_files: List[str],
    output_base_dir: str,
    sample_n_frames: int,
    target_size: Tuple[int, int],
    enable_multi_aspect_ratio: bool = False,
    use_stride: bool = False,
    batch_size=None,
):
    dataset = VideoDataset(
        meta_files=meta_files,
        latent_cache_dir=output_base_dir,
        sample_size=target_size,
        sample_n_frames=sample_n_frames,
        is_center_crop=True,
        enable_multi_aspect_ratio=enable_multi_aspect_ratio,
        vae_time_compression_ratio=vae.time_compression_ratio,
        use_stride=use_stride
    )
    if batch_size is not None:
        dataset = MultiBucketDataset(dataset, batch_size=batch_size)

    dataloader = DataLoader(
        dataset,
        batch_size=None,
        collate_fn=dataset.collate_fn if batch_size is not None else None,
        shuffle=False,
        num_workers=1,
        prefetch_factor=4,
        pin_memory=False,
    )
    normalize_fn = transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5], inplace=True)

    save_json_path = Path(output_base_dir) / "json_path"
    if not os.path.exists(save_json_path):
        os.makedirs(save_json_path, exist_ok=True)

    for i, item in enumerate(dataloader):
        print(f"processing video latent extraction {i}")
        if batch_size is None:
            if item.get("valid", True) is False:
                continue
            item["videoid"] = [item["videoid"]]
            item["valid"] = [item["valid"]]
            item["prompt"] = [item["prompt"]]
        try:
            pixel_values = item["pixel_values"]
            pixel_values = pixel_values.to(device=vae.device, dtype=vae.dtype)
            pixel_values = pixel_values / 255.
            pixel_values = normalize_fn(pixel_values)
            if pixel_values.ndim == 4:
                pixel_values = pixel_values.unsqueeze(0)
            pixel_values = rearrange(pixel_values, "b f c h w -> b c f h w")
            
            # TODO
            # FramePack缓存逻辑
            import math
            
            # 设置默认的latent_window_size为9
            latent_window_size = 9
            
            # 计算latent frame数量 (4n+1)
            latent_f = (pixel_values.shape[2] - 1) // 4 + 1
            total_latent_sections = math.floor((latent_f - 1) / latent_window_size)
        
            
            if total_latent_sections >= 1:
                # 对齐latent frame数量到section边界
                latent_f_aligned = total_latent_sections * latent_window_size + 1
                
                # 对齐视频frame数量
                frame_count_aligned = (latent_f_aligned - 1) * 4 + 1
                
                # 如果frame数量不匹配，需要裁剪
                if frame_count_aligned != pixel_values.shape[2]:
                    print(f"Frame count mismatch: required={frame_count_aligned} != actual={pixel_values.shape[2]}, trimming to {frame_count_aligned}")
                    pixel_values = pixel_values[:, :, :frame_count_aligned, :, :]
                
                latent_f = latent_f_aligned
                z = vae.encode(pixel_values).latent_dist.mode()
                z = z.cpu()
                
                images = rearrange(item["pixel_values"], "f c h w -> f h w c").unsqueeze(0)  # B, H, W, C
                images = images[:,0,:,:].numpy()  # B, H, W, C
                image_embeddings = []
                with torch.no_grad():
                    for image in images:
                        if image.shape[-1] == 4:
                            image = image[..., :3]
                        image_encoder_output = hf_clip_vision_encode(image, feature_extractor, image_encoder)
                        image_embeddings.append(image_encoder_output.last_hidden_state)
                image_embeddings = torch.cat(image_embeddings, dim=0)  # B, LEN, 1152
                image_embeddings = image_embeddings.to("cpu")  # Save memory
                
                # 保存z到npy文件
                # save_path = Path(output_base_dir) / f"{item['videoid'][0]}.npy"
                # np.save(save_path, z)
                # 加载image encoder（如果需要的话）
                # 注意：这里我们简化处理，直接使用第一帧作为image embedding
                # 在实际应用中，你可能需要加载image encoder并处理
                
                # 为每个视频生成framepack缓存
                # for b, item in enumerate(item):

                for k in range(z.shape[0]):
                    video_lat = z[k:k+1]  # 保持batch维度: 1, C, F, H, W
                    history_latents = torch.zeros(
                        (1, video_lat.shape[1], 1 + 2 + 16, video_lat.shape[3], video_lat.shape[4]), 
                        dtype=video_lat.dtype
                    )  # C=16 for HY
                    
                    # padding是反向的用于推理（从未来到过去）
                    latent_paddings = list(reversed(range(total_latent_sections)))
                    # 注意：推理的padding技巧。详见论文。
                    # if total_latent_sections > 4:
                    #     latent_paddings = [3] + [2] * (total_latent_sections - 3) + [1, 0]
                    
                    latent_f_index = latent_f - latent_window_size  # 从最后一个section开始
                    section_index = total_latent_sections - 1
                    
                    for latent_padding in latent_paddings:
                        is_last_section = section_index == 0  # 推理顺序中的最后一个section == 时间上的第一个section
                        latent_padding_size = latent_padding * latent_window_size
                        if is_last_section:
                            assert latent_f_index == 1, "Last section should be starting from frame 1"
                        
                        # 生成indices（与推理相同）
                        indices = torch.arange(0, sum([1, latent_padding_size, latent_window_size, 1, 2, 16])).unsqueeze(0)
                        (
                            clean_latent_indices_pre,  # start_latent的索引
                            blank_indices,  # padding的索引（推理中的未来上下文）
                            latent_indices,  # 要预测的目标latents的索引
                            clean_latent_indices_post,  # 最近历史frame的索引
                            clean_latent_2x_indices,  # 接下来2个历史frames的索引
                            clean_latent_4x_indices,  # 接下来16个历史frames的索引
                        ) = indices.split([1, latent_padding_size, latent_window_size, 1, 2, 16], dim=1)
                        
                        # clean_latents的索引（start + 最近历史）
                        clean_latent_indices = torch.cat([clean_latent_indices_pre, clean_latent_indices_post], dim=1)
                        
                        # clean latents准备（模拟推理）
                        clean_latents_pre = video_lat[:, :, 0:1, :, :]  # 总是第一帧（start_latent）
                        clean_latents_post, clean_latents_2x, clean_latents_4x = history_latents[:, :, : 1 + 2 + 16, :, :].split(
                            [1, 2, 16], dim=2
                        )
                        clean_latents = torch.cat([clean_latents_pre, clean_latents_post], dim=2)  # 组合start frame + placeholder
                        
                        # 这个section的目标latents（ground truth）
                        target_latents = video_lat[:, :, latent_f_index : latent_f_index + latent_window_size, :, :]
                        
                        # 创建image embeddings的占位符（在实际应用中需要真正的image encoder处理）
                        # 这里我们创建一个简单的占位符，形状为 (1, 1152) 用于CLIP
                        # image_embedding_placeholder = torch.zeros(1, 1152, dtype=torch.float16)
                        
                        # 保存缓存到npy文件
                        section_save_path = Path(output_base_dir) / f"{item['videoid'][k]}_section_{section_index:04d}.npy"
                        
                        framepack_data = {
                            'latent': target_latents.squeeze(0),  # Ground truth for this section
                            'latent_indices': latent_indices.squeeze(0),  # Indices for the ground truth section
                            'clean_latents': clean_latents.squeeze(0),  # Start frame + history placeholder
                            'clean_latent_indices': clean_latent_indices.squeeze(0),  # Indices for start frame + history placeholder
                            'clean_latents_2x': clean_latents_2x.squeeze(0),  # History placeholder
                            'clean_latent_2x_indices': clean_latent_2x_indices.squeeze(0),  # Indices for history placeholder
                            'clean_latents_4x': clean_latents_4x.squeeze(0),  # History placeholder
                            'clean_latent_4x_indices': clean_latent_4x_indices.squeeze(0),  # Indices for history placeholder
                            'image_embeddings': image_embeddings[k],  # Image embeddings placeholder
                        }

                        np.save(section_save_path, framepack_data)
                        json_save_path = save_json_path / f"{item['videoid'][k]}_section_{section_index:04d}.json"
                        
                        data = {"video_id": item["videoid"][k],
                            "video_path": item["video_path"], 
                            "latent_shape": target_latents.shape,
                            "prompt": item["prompt"][k],
                            "npy_save_path": str(section_save_path)}
                        
                        with open(json_save_path, "w", encoding='utf-8') as f:
                            json.dump(data, f, ensure_ascii=False)
                        
                        
                        if is_last_section:  # 如果这是推理中生成的第一个section（time=0）
                            # History获得start frame + 生成的第一个section
                            generated_latents_for_history = video_lat[:, :, : latent_window_size + 1, :, :]
                        else:
                            # History获得生成的当前section
                            generated_latents_for_history = target_latents  # 使用真实latents作为生成的替代
                        
                        history_latents = torch.cat([generated_latents_for_history, history_latents], dim=2)
                        
                        section_index -= 1
                        latent_f_index -= latent_window_size
            else:
                print(f"⚠️  Skipping video with insufficient frames: {z.shape[2]} frames, minimum required: {latent_window_size * 4 + 1} frames")
        except Exception as e:
            traceback.print_exc()

def main(
    local_rank: int,
    vae_path: str,
    meta_files: str,
    output_base_dir: str,
    sample_n_frames: int,
    target_size: Tuple[int, int],
    enable_multi_aspect_ratio: bool = False,
    use_stride: bool = False,
    seed: int = 42,
):
    seed_everything(seed)

    global_rank = local_rank
    world_size = 1

    print(f"split video urls")
    start, end, meta_files = split_video_urls(meta_files, global_rank, world_size)

    print(f"Load VAE")
    vae, vae_path, spatial_compression_ratio, time_compression_ratio = load_vae(
        vae_type="884-16c-hy",
        vae_precision='fp16',
        vae_path=vae_path,
        device=DEVICE,
    )
    
    feature_extractor, image_encoder = load_image_encoders(config.image_encoder)
    image_encoder.eval()
    image_encoder.to(DEVICE)

    # vae.enable_temporal_tiling()
    vae.enable_spatial_tiling()
    vae.eval()

    print(f"processing video latent extraction")
    extract(vae, feature_extractor, image_encoder, meta_files, output_base_dir, sample_n_frames, target_size, enable_multi_aspect_ratio, use_stride)

if __name__ == "__main__":
    from PIL import Image
    # import debugpy
    # debugpy.listen(("0.0.0.0", 5669))
    # print("⏳ Waiting for debugger to attach...")
    # debugpy.wait_for_client()
    # print("✅ Debugger is attached!")
    parser = argparse.ArgumentParser()
    parser.add_argument("--local_rank", type=int, required=True)
    parser.add_argument("--config", default='/project/llmsvgen/yinwei/HunyuanVideo-I2V/self_contained_frame_pack/framepack_extract/framepack.yaml', type=str)
    args = parser.parse_args()

    config = OmegaConf.load(args.config)

    vae_path = config.vae_path
    sample_n_frames = config.sample_n_frames
    target_size = [config.target_size[0], config.target_size[1]]
    enable_multi_aspect_ratio = config.enable_multi_aspect_ratio
    output_base_dir = config.output_base_dir
    use_stride = config.use_stride
    meta_files = config.video_url_files
    image_encoder_path = config.image_encoder

    main(args.local_rank, vae_path, meta_files, output_base_dir, sample_n_frames, target_size, enable_multi_aspect_ratio, use_stride)