#!/bin/bash

# 多GPU分布式缓存text encoder的使用示例

echo "🚀 开始使用多GPU进行分布式text encoder缓存..."
echo "📊 新功能：实时统计所有GPU处理的数据量"

# 设置参数
# DATASET_CONFIG="/project/llmsvgen/yinwei/musubi-tuner/dataset_config_train_tiny_5_8s_f1.toml"
DATASET_CONFIG="/project/llmsvgen/yinwei/musubi-tuner/dataset_config_train_1vid_5_8s1_f1.toml"
TEXT_ENCODER1_PATH="/project/llmsvgen/yinwei/FramePack/VideoTuna-dev/model_cache/models--hunyuanvideo-community--HunyuanVideo/snapshots/e8c2aaa66fe3742a32c11a6766aecbf07c56e773/text_encoder/model-00001-of-00004.safetensors"
TEXT_ENCODER2_PATH="/project/llmsvgen/yinwei/FramePack/VideoTuna-dev/model_cache/models--hunyuanvideo-community--HunyuanVideo/snapshots/e8c2aaa66fe3742a32c11a6766aecbf07c56e773/text_encoder_2/model.safetensors"
MASTER_PORT="12356"  # 使用不同的端口避免与latent缓存冲突
WORLD_SIZE="1"  # 使用不同的端口避免与latent缓存冲突

echo "📋 配置信息："
echo "  - 使用GPU数量: $WORLD_SIZE"
echo "  - 通信端口: $MASTER_PORT (避免与latent缓存冲突)"
echo "  - Text Encoder 1: LLaMA"
echo "  - Text Encoder 2: CLIP"
echo ""

# 运行分布式text encoder缓存
python -m self_contained_frame_pack.fpack_cache_text_encoder_outputs_distributed \
    --dataset_config "$DATASET_CONFIG" \
    --text_encoder1 "$TEXT_ENCODER1_PATH" \
    --text_encoder2 "$TEXT_ENCODER2_PATH" \
    --world_size "$WORLD_SIZE" \
    --master_port "$MASTER_PORT" \
    --batch_size 16 \
    --num_workers 4 \
    --skip_existing \
    --fp8_llm

echo ""
echo "✅ 分布式text encoder缓存完成！"

# 使用说明：
echo ""
echo "📋 使用说明："
echo "1. 将上面的路径替换为您实际的文件路径"
echo "2. 根据您的GPU数量调整 WORLD_SIZE"
echo "3. 确保端口12356没有被占用（与latent缓存的12355不同）"
echo "4. 根据您的GPU内存调整 batch_size"
echo "5. --fp8_llm 可以减少LLaMA模型的内存使用"

echo ""
echo "🔍 功能特点："
echo "- 使用简单的模运算分片 (batch_idx % world_size != rank)"
echo "- 避免复杂的数据传输和序列化"
echo "- 每个进程直接处理属于自己的batch"
echo "- 保持原有数据加载逻辑不变"
echo "- 无需DDP包装：推理模式下不需要梯度同步"
echo "- 实时统计所有GPU的处理进度" 