# conda #!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
数据转换脚本：将CSV数据转换为HunyuanVideo-I2V训练格式
"""

import pandas as pd
import json
import os
from pathlib import Path
import argparse

def extract_video_id(video_path):
    """从视频路径提取唯一的video_id"""
    # 提取文件名（不含扩展名）作为video_id
    return Path(video_path).stem

def convert_csv_to_training_format(csv_file, output_dir):
    """
    将CSV数据转换为HunyuanVideo-I2V训练格式
    
    Args:
        csv_file: CSV文件路径
        output_dir: 输出目录
    """
    print(f"正在读取CSV文件: {csv_file}")
    df = pd.read_csv(csv_file)
    
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    json_files = []
    
    print(f"开始处理 {len(df)} 个视频...")
    
    for idx, row in df.iterrows():
        video_path = row['path']
        caption = row['caption']
        
        # 提取video_id
        video_id = extract_video_id(video_path)
        
        # 创建JSON数据
        json_data = {
            "video_path": video_path,
            "raw_caption": {
                "long caption": caption
            }
        }
        
        # 保存JSON文件
        json_filename = f"{video_id}.json"
        json_filepath = output_path / json_filename
        
        with open(json_filepath, 'w', encoding='utf-8') as f:
            json.dump(json_data, f, ensure_ascii=False, indent=2)
        
        json_files.append(str(json_filepath))
        
        if (idx + 1) % 100 == 0:
            print(f"已处理 {idx + 1}/{len(df)} 个视频")
    
    # 创建meta_file.list
    meta_file_path = output_path / "meta_file.list"
    with open(meta_file_path, 'w', encoding='utf-8') as f:
        for json_file in json_files:
            f.write(json_file + '\n')
    
    print(f"数据转换完成!")
    print(f"- 生成了 {len(json_files)} 个JSON文件")
    print(f"- meta_file.list 保存在: {meta_file_path}")
    print(f"- JSON文件保存在: {output_path}")
    
    return meta_file_path, json_files

def create_vae_config(meta_file_path, output_dir, config_output_path="vae_custom.yaml"):
    """
    创建VAE配置文件
    
    Args:
        meta_file_path: meta_file.list的路径
        output_dir: 输出目录
        config_output_path: 配置文件输出路径
    """
    config_content = f"""vae_path: "./ckpts/hunyuan-video-i2v-720p/vae"
video_url_files: "{meta_file_path}"
output_base_dir: "{output_dir}/processed_data"
sample_n_frames: 129
target_size: 
  - 480
  - 480
enable_multi_aspect_ratio: True
use_stride: True"""
    
    with open(config_output_path, 'w', encoding='utf-8') as f:
        f.write(config_content)
    
    print(f"VAE配置文件已创建: {config_output_path}")

def main():
    parser = argparse.ArgumentParser(description='将CSV数据转换为HunyuanVideo-I2V训练格式')
    parser.add_argument('--csv_file', 
                       default='/project/llmsvgen/yinwei/HunyuanVideo-I2V/youtube_annotations_filtered_sampled2.csv',
                       help='输入的CSV文件路径')
    parser.add_argument('--output_dir', 
                       default='./train_dataset_1samples',
                       help='输出目录')
    parser.add_argument('--create_config', 
                       action='store_true',
                       help='是否创建VAE配置文件')
    
    args = parser.parse_args()
    
    # 转换数据
    meta_file_path, json_files = convert_csv_to_training_format(args.csv_file, args.output_dir)
    
    # 创建配置文件
    if args.create_config:
        create_vae_config(meta_file_path, args.output_dir)
    
    print("\n下一步操作:")
    print("1. 确保已下载预训练模型到 ./ckpts/hunyuan-video-i2v-720p/")
    print("2. 运行特征提取:")
    print(f"   export HOST_GPU_NUM=1")
    print(f"   cd HunyuanVideo-I2V")
    print(f"   bash hyvideo/hyvae_extract/start.sh")
    print("3. 使用生成的processed_data进行训练")

if __name__ == "__main__":
    main() 