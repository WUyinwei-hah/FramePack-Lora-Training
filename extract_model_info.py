import torch
import torch.nn as nn
from pathlib import Path

def extract_model_info(model, output_file="model_info.txt"):
    """
    提取模型的模块名字、类型和shape信息并保存到文本文件
    
    Args:
        model: PyTorch模型
        output_file: 输出文件名
    """
    model_info = []
    
    print("正在提取模型信息...")
    
    for name, module in model.named_modules():
        # 跳过根模块
        if name == "":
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

def extract_model_info_simple(model, output_file="model_info_simple.txt"):
    """
    简化版本：只提取主要模块的信息
    """
    model_info = []
    
    print("正在提取简化模型信息...")
    
    for name, module in model.named_modules():
        # 跳过根模块和太深的嵌套
        if name == "" or name.count('.') > 3:
            continue
            
        # 获取模块类型
        module_type = type(module).__name__
        
        # 只记录有参数的模块
        has_params = False
        param_shapes = []
        
        if hasattr(module, 'named_parameters'):
            for param_name, param in module.named_parameters():
                has_params = True
                param_shapes.append(f"{param_name}: {list(param.shape)}")
        
        if has_params:
            shape_str = "; ".join(param_shapes)
            model_info.append({
                'name': name,
                'type': module_type,
                'shape': shape_str
            })
    
    # 保存到文件
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write("模型主要模块信息（简化版）\n")
        f.write("=" * 80 + "\n\n")
        
        for i, info in enumerate(model_info, 1):
            f.write(f"{i:4d}. 模块名称: {info['name']}\n")
            f.write(f"     类型: {info['type']}\n")
            f.write(f"     参数形状: {info['shape']}\n")
            f.write("-" * 80 + "\n")
        
        f.write(f"\n总计: {len(model_info)} 个主要模块\n")
    
    print(f"简化模型信息已保存到: {output_file}")
    print(f"总共提取了 {len(model_info)} 个主要模块的信息")
    
    return model_info

# 使用示例
if __name__ == "__main__":
    # 创建一个示例模型
    example_model = nn.Sequential(
        nn.Linear(10, 20),
        nn.ReLU(),
        nn.Linear(20, 5),
        nn.Softmax(dim=1)
    )
    
    # 提取完整信息
    extract_model_info(example_model, "example_full_info.txt")
    
    # 提取简化信息
    extract_model_info_simple(example_model, "example_simple_info.txt")
