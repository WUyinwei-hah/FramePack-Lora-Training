#!/bin/bash

# 多GPU分布式缓存latents的使用示例（最小改动版本）

# 设置参数
DATASET_CONFIG="/project/llmsvgen/yinwei/musubi-tuner/dataset_config_train_1vid_5_8s1_f1.toml"
VAE_PATH="/project/llmsvgen/yinwei/musubi-tuner/ckpts/hunyuan-video-t2v-720p/vae/pytorch_model.pt"
IMAGE_ENCODER_PATH="/project/llmsvgen/yinwei/FramePack/VideoTuna-dev/model_cache/models--lllyasviel--flux_redux_bfl/snapshots/45b801affc54ff2af4e5daf1b282e0921901db87/image_encoder/model.safetensors"
WORLD_SIZE=1  # 使用4个GPU
MASTER_PORT="12355"

echo "开始使用 $WORLD_SIZE 个GPU进行分布式latents缓存（简化版）..."
echo "📊 新功能：实时统计所有GPU处理的数据量"

# 运行分布式缓存latents
python -m self_contained_frame_pack.fpack_cache_latents \
    --dataset_config "$DATASET_CONFIG" \
    --vae "$VAE_PATH" \
    --image_encoder "$IMAGE_ENCODER_PATH" \
    --vae_chunk_size 32 \
    --vae_spatial_tile_sample_min_size 128 \
    --world_size "$WORLD_SIZE" \
    --master_port "$MASTER_PORT" \
    --batch_size 2 \
    --num_workers 4 \
    # --skip_existing

echo "分布式latents缓存完成！"

# 使用说明：
# 1. 将上面的路径替换为您实际的文件路径
# 2. 根据您的GPU数量调整 WORLD_SIZE
# 3. 如果端口12355被占用，请更改 MASTER_PORT
# 4. 根据您的GPU内存调整 batch_size
# 5. 添加其他需要的参数，如 --f1, --one_frame 等

# 新的简化版本特点：
# - 使用简单的模运算分片 (batch_idx % world_size != rank)
# - 避免复杂的数据传输和序列化
# - 每个进程直接处理属于自己的batch
# - 保持原有数据加载逻辑不变
# - 无需DDP包装：推理模式下不需要梯度同步 