#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
提取视频第一帧的脚本
支持多种视频格式，不依赖ffmpeg
"""

import cv2
import os
import argparse
from pathlib import Path


def extract_first_frame(video_path, output_path=None, output_format='jpg'):
    """
    提取视频的第一帧并保存为图片
    
    Args:
        video_path: 视频文件路径
        output_path: 输出图片路径，如果为None则自动生成
        output_format: 输出格式 ('jpg', 'png', 'bmp')
    
    Returns:
        str: 保存的图片路径，如果失败返回None
    """
    # 检查视频文件是否存在
    if not os.path.exists(video_path):
        print(f"错误：视频文件不存在: {video_path}")
        return None
    
    # 打开视频文件
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        print(f"错误：无法打开视频文件: {video_path}")
        return None
    
    # 读取第一帧
    ret, frame = cap.read()
    
    if not ret:
        print(f"错误：无法读取视频帧: {video_path}")
        cap.release()
        return None
    
    # 如果没有指定输出路径，自动生成
    
    if output_path is None:
        video_path_obj = Path(video_path)
        output_path = video_path_obj.parent / f"{video_path_obj.stem}_first_frame.{output_format}"
    
    # 确保输出目录存在
    output_dir = Path(output_path).parent
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 保存第一帧
    success = cv2.imwrite(str(output_path), frame)
    
    # 释放视频资源
    cap.release()
    
    if success:
        print(f"成功提取第一帧并保存到: {output_path}")
        
        # 获取并打印一些视频信息
        cap_info = cv2.VideoCapture(video_path)
        fps = cap_info.get(cv2.CAP_PROP_FPS)
        frame_count = int(cap_info.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap_info.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap_info.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap_info.release()
        
        print(f"视频信息:")
        print(f"  分辨率: {width}x{height}")
        print(f"  帧率: {fps:.2f} FPS")
        print(f"  总帧数: {frame_count}")
        print(f"  第一帧尺寸: {frame.shape}")
        
        return str(output_path)
    else:
        print(f"错误：保存第一帧失败: {output_path}")
        return None


def extract_first_frame_imageio(video_path, output_path=None, output_format='jpg'):
    """
    使用imageio库提取视频第一帧的备选方法
    
    Args:
        video_path: 视频文件路径
        output_path: 输出图片路径
        output_format: 输出格式
    
    Returns:
        str: 保存的图片路径，如果失败返回None
    """
    try:
        import imageio
        from PIL import Image
        import numpy as np
        
        # 检查视频文件是否存在
        if not os.path.exists(video_path):
            print(f"错误：视频文件不存在: {video_path}")
            return None
        
        # 读取视频
        reader = imageio.get_reader(video_path)
        
        # 获取第一帧
        first_frame = reader.get_data(0)
        
        # 如果没有指定输出路径，自动生成
        if output_path is None:
            video_path_obj = Path(video_path)
            output_path = video_path_obj.parent / f"{video_path_obj.stem}_first_frame_imageio.{output_format}"
        
        # 确保输出目录存在
        output_dir = Path(output_path).parent
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # 转换为PIL图像并保存
        if first_frame.dtype != np.uint8:
            first_frame = (first_frame * 255).astype(np.uint8)
        
        image = Image.fromarray(first_frame)
        image.save(output_path)
        
        reader.close()
        
        print(f"使用imageio成功提取第一帧并保存到: {output_path}")
        print(f"帧尺寸: {first_frame.shape}")
        
        return str(output_path)
        
    except ImportError:
        print("警告：imageio库未安装，请使用 pip install imageio 安装")
        return None
    except Exception as e:
        print(f"使用imageio提取第一帧时出错: {e}")
        return None


def main():
    parser = argparse.ArgumentParser(description='提取视频的第一帧并保存为图片')
    parser.add_argument('--video_path', 
                       default='/project/llmsvgen/share/data/youtube_video_cut/subfolder0/pBOiHrU08Ts/pBOiHrU08Ts_0000020.mp4',
                       help='视频文件路径')
    parser.add_argument('--output_path', 
                       default=None,
                       help='输出图片路径（可选，如果不指定会自动生成）')
    parser.add_argument('--output_format', 
                       default='jpg',
                       choices=['jpg', 'png', 'bmp'],
                       help='输出图片格式')
    parser.add_argument('--method', 
                       default='opencv',
                       choices=['opencv', 'imageio', 'both'],
                       help='提取方法')
    
    args = parser.parse_args()
    
    print(f"开始提取视频第一帧: {args.video_path}")
    
    if args.method in ['opencv', 'both']:
        print("\n使用OpenCV方法:")
        result1 = extract_first_frame(args.video_path, args.output_path, args.output_format)
    
    if args.method in ['imageio', 'both']:
        print("\n使用imageio方法:")
        # 为imageio方法生成不同的输出路径
        if args.output_path:
            imageio_output = str(Path(args.output_path).with_suffix(f'_imageio.{args.output_format}'))
        else:
            imageio_output = None
        result2 = extract_first_frame_imageio(args.video_path, imageio_output, args.output_format)


if __name__ == "__main__":
    main() 