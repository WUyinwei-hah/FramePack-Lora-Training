# Self-Contained Frame Pack

这是一个独立的HunyuanVideo frame_pack实现，不依赖于完整的musubi_tuner包。

## 概述

该包包含了运行HunyuanVideo推理所需的所有必要模块，已从原始的musubi_tuner依赖中解耦。

## 安装和使用

### 前提条件

确保你已经安装了以下依赖：
- PyTorch
- transformers
- safetensors
- Pillow
- opencv-python
- numpy
- tqdm
- einops
- av-python

### 使用方法

#### 1. 作为模块运行

从项目根目录运行：

```bash
cd /project/llmsvgen/yinwei/musubi-tuner
python -m self_contained_frame_pack.fpack_generate_video [参数]
```

#### 2. 使用提供的脚本

```bash
bash self_contained_frame_pack/inference_val.sh
```

#### 3. 使用训练脚本

训练LoRA模型：

```bash
bash self_contained_frame_pack/train_tiny.sh
```

或直接使用Python模块：

```bash
cd /project/llmsvgen/yinwei/musubi-tuner
python -m accelerate.commands.launch --num_processes 1 --mixed_precision bf16 \
    -m self_contained_frame_pack.simple_trainer \
    --dit [DiT模型路径] \
    --vae [VAE模型路径] \
    --text_encoder1 [文本编码器1路径] \
    --text_encoder2 [文本编码器2路径] \
    --image_encoder [图像编码器路径] \
    --dataset_config [数据集配置文件] \
    --output_dir [输出目录] \
    --output_name [输出名称] \
    --use_peft \
    --network_dim 64 \
    --network_alpha 64 \
    --learning_rate 1e-4 \
    --max_train_epochs 200 \
    --save_every_n_epochs 40
```

### 数据缓存

#### 分布式Latents缓存

```bash
cd /project/llmsvgen/yinwei/musubi-tuner
bash self_contained_frame_pack/run_distributed_cache_latents.sh
```

或直接使用Python模块：

```bash
cd /project/llmsvgen/yinwei/musubi-tuner
python -m self_contained_frame_pack.fpack_cache_latents \
    --dataset_config [数据集配置文件] \
    --vae [VAE模型路径] \
    --image_encoder [图像编码器路径] \
    --world_size 1 \
    --master_port 12355 \
    --batch_size 2 \
    --num_workers 4
```

#### 分布式Text Encoder缓存

```bash
cd /project/llmsvgen/yinwei/musubi-tuner
bash self_contained_frame_pack/run_distributed_cache_text_encoder.sh
```

或使用SLURM批处理：

```bash
sbatch self_contained_frame_pack/run_distributed_cache_text_sbatch.sh
```

或直接使用Python模块：

```bash
cd /project/llmsvgen/yinwei/musubi-tuner
python -m self_contained_frame_pack.fpack_cache_text_encoder_outputs_distributed \
    --dataset_config [数据集配置文件] \
    --text_encoder1 [文本编码器1路径] \
    --text_encoder2 [文本编码器2路径] \
    --world_size 1 \
    --master_port 12356 \
    --batch_size 16 \
    --num_workers 4 \
    --skip_existing \
    --fp8_llm
```

### 主要功能

- ✅ 完全自包含，无需原始musubi_tuner依赖
- ✅ 支持PEFT LoRA和常规LoRA
- ✅ 支持批处理和交互模式
- ✅ **新增：自包含的LoRA训练功能**
- ✅ **新增：分布式数据缓存功能**
- ✅ 包含所有必要的HunyuanVideo组件
- ✅ Python 3.12兼容

### 目录结构

```
self_contained_frame_pack/
├── __init__.py                          # 主包入口
├── README.md                           # 本文件
├── fpack_generate_video.py             # 主生成脚本
├── inference_val.sh                    # 示例推理脚本
├── simple_trainer.py                   # 简化的训练器实现
├── train_core.py                       # 训练核心模块
├── train_tiny.sh                       # 示例训练脚本
├── run_distributed_cache_latents.sh    # 分布式latents缓存脚本
├── run_distributed_cache_text_encoder.sh # 分布式text encoder缓存脚本
├── run_distributed_cache_text_sbatch.sh # SLURM批处理缓存脚本
│
├── # HunyuanVideo 核心模块
├── hunyuan_video_packed.py             # 主要的HunyuanVideo transformer模型
├── hunyuan_video_packed_inference.py  # 推理优化版本
├── hunyuan_video_packed_fix.py         # 修复版本的模型
├── k_diffusion_hunyuan.py              # HunyuanVideo的K-diffusion采样
├── hunyuan.py                          # HunyuanVideo工具函数
├── framepack_utils.py                  # 模型和编码器加载工具
│
├── # 工具模块
├── utils.py                            # 通用工具
├── wrapper.py                          # 模型包装器
├── uni_pc_fm.py                        # UniPC流匹配采样器
├── clip_vision.py                      # CLIP视觉工具
├── bucket_tools.py                     # 纵横比分桶工具
├── fpack_cache_latents.py              # 分布式latents缓存
├── fpack_cache_text_encoder_outputs_distributed.py # 分布式text encoder缓存
│
└── dependencies/                       # 依赖模块
    ├── __init__.py
    ├── video_utils.py                  # 视频生成工具函数
    ├── lora_utils_extra.py             # LoRA合并工具
    ├── autoencoder_kl_causal_3d.py     # 3D VAE模型
    ├── text_encoder.py                 # 文本编码器
    ├── vae.py                          # VAE相关函数
    ├── custom_offloading_utils.py      # 模型卸载工具
    ├── fp8_optimization_utils.py       # FP8优化
    ├── lora_utils.py                   # LoRA实用工具
    ├── safetensors_utils.py            # SafeTensors工具
    ├── unet_causal_3d_blocks.py        # 3D UNet块
    ├── networks/                       # 网络模块
    │   ├── __init__.py
    │   ├── lora.py                     # LoRA实现
    │   ├── lora_framepack.py           # FramePack LoRA
    │   └── peft_lora.py                # PEFT LoRA包装器
    ├── cache_latents.py                # 缓存latents工具
    ├── cache_text_encoder_outputs.py   # 缓存text encoder输出工具
    └── dataset/                        # 数据集工具
        ├── __init__.py
        └── image_video_dataset.py      # 图像视频数据集
```

### 已修复的问题

- ✅ 修复了所有musubi_tuner导入依赖
- ✅ 修复了Python 3.12中的ModuleType导入问题
- ✅ 内联了所有必要的工具函数
- ✅ 简化了哈希计算避免复杂依赖

## 故障排除

如果遇到导入错误，请确保：
1. 从正确的目录运行（项目根目录）
2. 使用正确的Python模块语法
3. 检查所有必要的依赖是否已安装

## 版本兼容性

- Python 3.8+
- 特别测试过Python 3.12兼容性