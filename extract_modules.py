import torch
from diffusers import HunyuanVideoFramepackTransformer3DModel

def extract_transformer_modules():
    # 加载transformer模型
    print("正在加载transformer模型...")
    transformer = HunyuanVideoFramepackTransformer3DModel.from_pretrained(
        "lllyasviel/FramePackI2V_HY", torch_dtype=torch.bfloat16
    )

    # 获取所有模块的名称
    print("正在提取模块信息...")
    modules_info = []

    for name, module in transformer.named_modules():
        if name:  # 排除根模块（空字符串）
            module_type = type(module).__name__
            modules_info.append(f"{name}: {module_type}")

    # 保存到txt文件
    output_file = "/project/llmsvgen/yinwei/HunyuanVideo-I2V/transformer_modules.txt"
    print(f"正在保存到文件: {output_file}")

    with open(output_file, 'w', encoding='utf-8') as f:
        f.write("HunyuanVideoFramepackTransformer3DModel 模块列表\n")
        f.write("=" * 50 + "\n\n")
        for module_info in modules_info:
            f.write(module_info + "\n")

    print(f"共提取了 {len(modules_info)} 个模块")
    print(f"结果已保存到: {output_file}")

    return output_file

if __name__ == "__main__":
    extract_transformer_modules()
