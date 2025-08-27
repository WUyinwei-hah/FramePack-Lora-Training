#!/bin/bash
#SBATCH --job-name=cache_text
#SBATCH --account=llmsvgen
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --gres=gpu:2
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
conda activate /project/llmsvgen/yinwei/envs/finetrainers

# 日志信息
echo ">>> Job started at $(date)"
echo ">>> Host: $(hostname)"
nvidia-smi

# 执行主脚本
cd /project/llmsvgen/yinwei/musubi-tuner
bash /project/llmsvgen/yinwei/musubi-tuner/self_contained_frame_pack/run_distributed_cache_text_encoder.sh

echo ">>> Job finished at $(date)"
