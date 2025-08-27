#!/usr/bin/env python3
"""
提取模型信息的独立脚本
使用方法: python get_model_info.py
"""

import torch
import torch.nn as nn
import argparse
import sys
from pathlib import Path

def extract_model_info(model, output_file="model_info.txt", max_depth=None):
    """
    提取模型的模块名字、类型和shape信息并保存到文本文件
    
    Args:
        model: PyTorch模型
        output_file: 输出文件名
        max_depth: 最大深度，None表示不限制
    """
    model_info = []
    
    print("正在提取模型信息...")
    
    for name, module in model.named_modules():
        # 跳过根模块
        if name == "":
            continue
            
        # 检查深度限制
        if max_depth is not None and name.count('.') >= max_depth:
            continue
            
        # 获取模块类型
        module_type = type(module).__name__
        
        # 获取参数shape信息
        param_shapes = []
        
        # 检查是否有参数
        if hasattr(module, 'named_parameters'):
            for param_name, param in module.named_parameters():
                param_shapes.append(f"{param_name}: {list(param.shape)}")
        
        # 如果没有参数，检查是否有权重和偏置
        if not param_shapes:
            if hasattr(module, 'weight') and module.weight is not None:
                param_shapes.append(f"weight: {list(module.weight.shape)}")
            if hasattr(module, 'bias') and module.bias is not None:
                param_shapes.append(f"bias: {list(module.bias.shape)}")
        
        shape_str = "; ".join(param_shapes) if param_shapes else "无参数"
        
        model_info.append({
            'name': name,
            'type': module_type,
            'shape': shape_str
        })
    
    # 保存到文件
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write("模型模块详细信息\n")
        f.write("=" * 80 + "\n\n")
        
        for i, info in enumerate(model_info, 1):
            f.write(f"{i:4d}. 模块名称: {info['name']}\n")
            f.write(f"     类型: {info['type']}\n")
            f.write(f"     参数形状: {info['shape']}\n")
            f.write("-" * 80 + "\n")
        
        f.write(f"\n总计: {len(model_info)} 个模块\n")
    
    print(f"模型信息已保存到: {output_file}")
    print(f"总共提取了 {len(model_info)} 个模块的信息")
    
    return model_info

def load_model_from_checkpoint(checkpoint_path):
    """
    从检查点文件加载模型
    """
    try:
        # 加载检查点
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
        
        # 尝试不同的键名
        if 'state_dict' in checkpoint:
            state_dict = checkpoint['state_dict']
        elif 'model' in checkpoint:
            state_dict = checkpoint['model']
        elif 'module' in checkpoint:
            state_dict = checkpoint['module']
        else:
            state_dict = checkpoint
        
        print(f"成功加载检查点: {checkpoint_path}")
        print(f"检查点包含 {len(state_dict)} 个参数")
        
        return state_dict
        
    except Exception as e:
        print(f"加载检查点失败: {e}")
        return None

def create_simple_model():
    """
    创建一个简单的示例模型
    """
    model = nn.Sequential(
        nn.Linear(10, 20),
        nn.ReLU(),
        nn.Linear(20, 5),
        nn.Softmax(dim=1)
    )
    return model

def main():
    parser = argparse.ArgumentParser(description='提取模型信息')
    parser.add_argument('--checkpoint', type=str, help='模型检查点路径')
    parser.add_argument('--output', type=str, default='model_info.txt', help='输出文件名')
    parser.add_argument('--max-depth', type=int, help='最大深度限制')
    parser.add_argument('--example', action='store_true', help='使用示例模型')
    
    args = parser.parse_args()
    
    if args.example:
        print("使用示例模型...")
        model = create_simple_model()
        extract_model_info(model, args.output, args.max_depth)
        return
    
    if args.checkpoint:
        print(f"尝试从检查点加载模型: {args.checkpoint}")
        state_dict = load_model_from_checkpoint(args.checkpoint)
        
        if state_dict is not None:
            # 创建一个简单的模型结构来展示参数
            print("创建模型参数信息...")
            
            # 按模块分组参数
            modules = {}
            for name, param in state_dict.items():
                # 提取模块名
                module_name = '.'.join(name.split('.')[:-1]) if '.' in name else name
                param_name = name.split('.')[-1] if '.' in name else name
                
                if module_name not in modules:
                    modules[module_name] = {}
                modules[module_name][param_name] = list(param.shape)
            
            # 保存模块信息
            with open(args.output, 'w', encoding='utf-8') as f:
                f.write("模型参数信息（从检查点提取）\n")
                f.write("=" * 80 + "\n\n")
                
                for i, (module_name, params) in enumerate(modules.items(), 1):
                    f.write(f"{i:4d}. 模块名称: {module_name}\n")
                    f.write(f"     类型: 未知（从检查点提取）\n")
                    param_str = "; ".join([f"{k}: {v}" for k, v in params.items()])
                    f.write(f"     参数形状: {param_str}\n")
                    f.write("-" * 80 + "\n")
                
                f.write(f"\n总计: {len(modules)} 个模块\n")
            
            print(f"模型信息已保存到: {args.output}")
            print(f"总共提取了 {len(modules)} 个模块的信息")
        else:
            print("无法加载检查点，使用示例模型...")
            model = create_simple_model()
            extract_model_info(model, args.output, args.max_depth)
    else:
        print("未提供检查点路径，使用示例模型...")
        model = create_simple_model()
        extract_model_info(model, args.output, args.max_depth)

if __name__ == "__main__":
    main()
