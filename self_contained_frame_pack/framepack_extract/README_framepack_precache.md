# FramePack Pre-caching 系统

基于 `hyvae_extract` 的逻辑，为 FramePack 创建的视频预缓存系统。

## 主要特点

### 1. 视频数据切分结构
FramePack 将视频按 `latent_window_size` 切分成多个 section：
- 每个 section 包含 `latent_window_size` 个 latent frames
- 支持推理模式（Inverted anti-drifting）和 Vanilla 采样模式
- 支持单帧训练模式（one_frame）

### 2. 分布式处理
- 支持多GPU并行处理
- 基于 rank 的数据分片
- 避免复杂的数据传输和序列化

### 3. 缓存格式
- 每个 section 保存为单独的缓存文件
- 文件名格式：`{video_id}-{section_idx:04d}_{w:04d}x{h:04d}_framepack.safetensors`
- 包含完整的 FramePack 数据结构

## 文件结构

```
framepack_extract/
├── fpack_precache.py              # 基础预缓存脚本
├── fpack_precache_complete.py     # 完整实现（包含所有功能）
├── framepack.yaml                 # 配置文件
├── start_framepack_precache.sh    # 启动脚本
└── README_framepack_precache.md   # 本文档
```

## 使用方法

### 1. 配置参数

编辑 `framepack.yaml` 文件：

```yaml
# VAE 和图像编码器路径
vae_path: "/path/to/vae/pytorch_model.pt"
image_encoder: "/path/to/image_encoder/model.safetensors"

# 数据路径
meta_files: "/path/to/meta_file.list"
output_base_dir: "/path/to/framepack_output"

# 处理参数
sample_n_frames: 129
target_size: [480, 480]
latent_window_size: 16
enable_multi_aspect_ratio: true
use_stride: true
batch_size: 2

# FramePack 特定参数
vanilla_sampling: false  # 使用推理模式
one_frame: false         # 多帧模式
one_frame_no_2x: false
one_frame_no_4x: false

# 分布式参数
world_size: 1
master_port: "12355"
```

### 2. 启动预缓存

#### 单GPU模式
```bash
export PYTHONPATH=${PYTHONPATH}:`pwd`
python self_contained_frame_pack/framepack_extract/fpack_precache.py \
    --local_rank 0 \
    --config 'self_contained_frame_pack/framepack_extract/framepack.yaml'
```

#### 多GPU模式
```bash
# 设置GPU数量
export HOST_GPU_NUM=4

# 使用启动脚本
bash self_contained_frame_pack/framepack_extract/start_framepack_precache.sh
```

### 3. 不同模式的使用

#### 推理模式（默认）
```bash
# 使用 Inverted anti-drifting 策略
python fpack_precache.py --config framepack.yaml
```

#### Vanilla 采样模式
```bash
# 使用 Vanilla 采样策略
python fpack_precache.py --config framepack.yaml --vanilla_sampling
```

#### 单帧训练模式
```bash
# 单帧训练
python fpack_precache.py --config framepack.yaml --one_frame

# 单帧训练（不使用2x和4x历史）
python fpack_precache.py --config framepack.yaml --one_frame --one_frame_no_2x --one_frame_no_4x
```

## 核心数据结构

### 视频切分逻辑

```python
# 计算 latent 帧数（4n+1 格式）
latent_f = (frame_count - 1) // 4 + 1

# 计算 section 数量
total_latent_sections = math.floor((latent_f - 1) / latent_window_size)

# 对齐的帧数
latent_f_aligned = total_latent_sections * latent_window_size + 1
frame_count_aligned = (latent_f_aligned - 1) * 4 + 1
```

### 缓存文件结构

每个 section 缓存包含：
- `latent`: 目标 latent frames (ground truth)
- `latent_indices`: 目标帧的索引
- `clean_latents`: 起始帧 + 历史帧
- `clean_latent_indices`: clean_latents 的索引
- `clean_latents_2x`: 2x 历史帧
- `clean_latent_2x_indices`: 2x 历史帧索引
- `clean_latents_4x`: 4x 历史帧
- `clean_latent_4x_indices`: 4x 历史帧索引
- `image_embeddings`: 图像编码

## 与 hyvae_extract 的对比

| 特性 | hyvae_extract | FramePack Pre-caching |
|------|---------------|----------------------|
| 输出格式 | 单个 .npy 文件 | 多个 .safetensors 文件 |
| 视频处理 | 整体编码 | 按 section 切分 |
| 数据结构 | 简单 latent | 复杂的 FramePack 结构 |
| 训练模式 | 单一模式 | 支持多种模式 |
| 历史信息 | 无 | 包含历史帧信息 |

## 注意事项

1. **内存使用**: FramePack 缓存比普通 VAE 缓存占用更多内存
2. **存储空间**: 每个视频会生成多个缓存文件
3. **处理时间**: 由于复杂的切分逻辑，处理时间较长
4. **兼容性**: 确保使用正确的 FramePack 模型和配置

## 故障排除

### 常见问题

1. **帧数不足**: 确保视频帧数满足 `latent_window_size * 4 + 1` 的要求
2. **内存不足**: 减小 `batch_size` 或使用更少的 GPU
3. **路径错误**: 检查配置文件中所有路径是否正确
4. **依赖缺失**: 确保安装了所有必要的依赖包

### 调试模式

```bash
# 启用详细日志
export PYTHONPATH=${PYTHONPATH}:`pwd`
python -u self_contained_frame_pack/framepack_extract/fpack_precache.py \
    --local_rank 0 \
    --config 'self_contained_frame_pack/framepack_extract/framepack.yaml' \
    2>&1 | tee framepack_precache.log
```
