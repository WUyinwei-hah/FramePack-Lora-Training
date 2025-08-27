import torch
import torch.nn as nn
from pathlib import Path
import sys
import os

# 添加项目路径到sys.path
sys.path.append(str(Path(__file__).parent))

def get_model_info(model, prefix=""):
    """递归获取模型的所有模块信息"""
    model_info = []
    
    for name, module in model.named_modules():
        if prefix:
            full_name = f"{prefix}.{name}" if name else prefix
        else:
            full_name = name if name else "root"
        
        # 获取模块类型
        module_type = type(module).__name__
        
        # 获取参数shape信息
        param_shapes = []
        if hasattr(module, 'weight') and module.weight is not None:
            param_shapes.append(f"weight: {list(module.weight.shape)}")
        if hasattr(module, 'bias') and module.bias is not None:
            param_shapes.append(f"bias: {list(module.bias.shape)}")
        
        # 获取所有参数的shape
        for param_name, param in module.named_parameters():
            if param_name not in ['weight', 'bias']:
                param_shapes.append(f"{param_name}: {list(param.shape)}")
        
        shape_str = "; ".join(param_shapes) if param_shapes else "无参数"
        
        model_info.append({
            'name': full_name,
            'type': module_type,
            'shape': shape_str
        })
    
    return model_info

def save_model_info_to_file(model_info, output_file="model_detailed_info.txt"):
    """将模型信息保存到文件"""
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write("模型模块详细信息\n")
        f.write("=" * 80 + "\n\n")
        
        for i, info in enumerate(model_info, 1):
            f.write(f"{i:4d}. 模块名称: {info['name']}\n")
            f.write(f"     类型: {info['type']}\n")
            f.write(f"     参数形状: {info['shape']}\n")
            f.write("-" * 80 + "\n")
        
        f.write(f"\n总计: {len(model_info)} 个模块\n")

def main():
    """主函数"""
    print("正在加载模型...")
    
    # 这里需要根据您的实际情况修改模型加载代码
    # 由于模型加载可能需要特定的参数和配置，这里提供一个示例框架
    
    try:
        # 导入必要的模块
        from hyvideo.inference import Inference
        from hyvideo.config import get_inference_args
        
        # 获取参数
        args = get_inference_args()
        
        # 设置设备
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # 加载模型（这里需要根据您的实际情况调整）
        print("正在初始化推理对象...")
        inference = Inference.from_pretrained(
            pretrained_model_path=args.model_base,
            args=args,
            device=device
        )
        
        # 获取模型
        model = inference.model
        
        print("正在提取模型信息...")
        model_info = get_model_info(model)
        
        # 保存到文件
        output_file = "model_detailed_info.txt"
        save_model_info_to_file(model_info, output_file)
        
        print(f"模型信息已保存到: {output_file}")
        print(f"总共提取了 {len(model_info)} 个模块的信息")
        
    except Exception as e:
        print(f"加载模型时出错: {e}")
        print("请确保模型路径和配置正确")
        
        # 如果无法加载完整模型，尝试创建一个简单的示例
        print("创建示例模型信息...")
        example_model = nn.Sequential(
            nn.Linear(10, 20),
            nn.ReLU(),
            nn.Linear(20, 5)
        )
        
        model_info = get_model_info(example_model)
        output_file = "example_model_info.txt"
        save_model_info_to_file(model_info, output_file)
        
        print(f"示例模型信息已保存到: {output_file}")

if __name__ == "__main__":
    main()
