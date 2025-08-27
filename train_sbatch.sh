#!/bin/bash
#SBATCH --job-name=cache_latents
#SBATCH --account=llmsvgen
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --gres=gpu:4
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=24:00:00
#SBATCH --output=slurm-%j.out
#SBATCH --error=slurm-%j.err

# 出错即退出
set -e

# 加载环境（如有必要）
source ~/.bashrc
source /project/llmsvgen/yingqing/anaconda/etc/profile.d/conda.sh
conda activate /project/llmsvgen/yinwei/envs/diffusion-pipe

# 日志信息
echo ">>> Job started at $(date)"
echo ">>> Host: $(hostname)"
nvidia-smi

# 执行主脚本
bash /project/llmsvgen/yinwei/HunyuanVideo-I2V/scripts/run_train_image2video_lora.sh

echo ">>> Job finished at $(date)"
