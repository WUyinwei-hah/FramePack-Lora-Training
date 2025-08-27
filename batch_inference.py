#!/usr/bin/env python3
import os
import subprocess
import argparse
from pathlib import Path

def parse_prompts_file(prompts_file):
    """解析prompts.txt文件，提取prompt和image path"""
    prompts_data = []
    
    with open(prompts_file, 'r', encoding='utf-8') as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
                
            # 解析每行数据
            parts = line.split(' --i ')
            if len(parts) != 2:
                print(f"警告: 第{line_num}行格式不正确: {line}")
                continue
                
            prompt = parts[0].strip()
            image_part = parts[1].split(' --f ')[0].strip()
            
            prompts_data.append({
                'prompt': prompt,
                'image_path': image_part,
                'line_num': line_num
            })
    
    return prompts_data

def run_inference(prompt, image_path, sample_script, output_dir="./batch_results"):
    """执行单次推理"""
    # 确保输出目录存在
    os.makedirs(output_dir, exist_ok=True)
    
    # 构建命令
    cmd = [
        'python3', 'sample_image2video.py',
        '--model', 'HYVideo-T/2',
        '--prompt', prompt,
        '--i2v-mode',
        '--i2v-image-path', image_path,
        '--i2v-resolution', '540p',
        '--i2v-stability',
        '--infer-steps', '50',
        '--video-length', '81',
        '--flow-reverse',
        '--flow-shift', '5.0',
        '--embedded-cfg-scale', '6.0',
        '--seed', '0',
        '--use-cpu-offload',
        '--save-path', output_dir,
        '--lora-scale', '1.0',
        '--use-lora',
        '--lora-path', '/project/llmsvgen/yinwei/HunyuanVideo-I2V/log_EXP_10samples/0014_HYVideo_T2_20250822_002844_i2v_lora/checkpoints/global_step6000/pytorch_lora_kohaya_weights.safetensors'
    ]
    
    print(f"执行推理: {prompt[:50]}...")
    print(f"图像路径: {image_path}")
    
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        print(f"推理成功完成")
        return True
    except subprocess.CalledProcessError as e:
        print(f"推理失败: {e}")
        print(f"错误输出: {e.stderr}")
        return False

def main():
    parser = argparse.ArgumentParser(description='批量推理脚本')
    parser.add_argument('--prompts-file', default='prompts.txt', help='prompts文件路径')
    parser.add_argument('--output-dir', default='./batch_results', help='输出目录')
    parser.add_argument('--start-index', type=int, default=0, help='开始索引（跳过前面的样本）')
    parser.add_argument('--end-index', type=int, default=None, help='结束索引')
    
    args = parser.parse_args()
    
    # 检查文件是否存在
    if not os.path.exists(args.prompts_file):
        print(f"错误: prompts文件不存在: {args.prompts_file}")
        return
    
    # 解析prompts文件
    print(f"正在解析 {args.prompts_file}...")
    prompts_data = parse_prompts_file(args.prompts_file)
    
    if not prompts_data:
        print("没有找到有效的prompt数据")
        return
    
    print(f"找到 {len(prompts_data)} 个样本")
    
    # 确定处理范围
    start_idx = args.start_index
    end_idx = args.end_index if args.end_index is not None else len(prompts_data)
    
    if start_idx >= len(prompts_data):
        print(f"错误: start_index ({start_idx}) 超出范围")
        return
    
    if end_idx > len(prompts_data):
        end_idx = len(prompts_data)
    
    print(f"将处理样本 {start_idx} 到 {end_idx-1} (共 {end_idx-start_idx} 个)")
    
    # 批量执行推理
    success_count = 0
    total_count = end_idx - start_idx
    
    for i in range(start_idx, end_idx):
        data = prompts_data[i]
        print(f"\n=== 处理样本 {i+1}/{total_count} (第{data['line_num']}行) ===")
        
        # 检查图像文件是否存在
        if not os.path.exists(data['image_path']):
            print(f"警告: 图像文件不存在: {data['image_path']}")
            continue
        
        # 执行推理
        if run_inference(data['prompt'], data['image_path'], args.output_dir):
            success_count += 1
        
        print(f"进度: {i-start_idx+1}/{total_count}")
    
    print(f"\n=== 批量推理完成 ===")
    print(f"成功: {success_count}/{total_count}")
    print(f"输出目录: {args.output_dir}")

if __name__ == "__main__":
    main()
