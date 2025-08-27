import torch
from diffusers import HunyuanVideoFramepackTransformer3DModel
from peft import LoraConfig, get_peft_model, get_peft_model_state_dict
from hyvideo.utils.train_utils import get_module_kohya_state_dict

def debug_lora_keys():
    print("正在加载原始transformer模型...")
    transformer = HunyuanVideoFramepackTransformer3DModel.from_pretrained(
        "lllyasviel/FramePackI2V_HY", torch_dtype=torch.bfloat16
    )

    # 应用LoRA配置
    print("正在应用LoRA配置...")
    target_modules = [
        "attn.to_q",
        "attn.to_k",
        "attn.to_v",
        "attn.to_out.0",
    ]

    lora_config = LoraConfig(
        r=32,
        lora_alpha=32,
        init_lora_weights="gaussian",
        target_modules=target_modules,
    )

    peft_model = get_peft_model(transformer, lora_config)

    print("正在获取PEFT模型状态字典...")
    peft_state_dict = get_peft_model_state_dict(peft_model)

    print(f"PEFT state_dict keys 数量: {len(peft_state_dict)}")
    print("\n前10个PEFT keys:")
    for i, key in enumerate(list(peft_state_dict.keys())[:10]):
        print(f"{i+1:2d}: {key}")

    print("\n正在生成Kohya格式...")
    kohya_state_dict = get_module_kohya_state_dict(
        peft_model, "Hunyuan_video_I2V_lora", dtype=torch.bfloat16
    )

    print(f"Kohya state_dict keys 数量: {len(kohya_state_dict)}")
    print("\n前10个Kohya keys:")
    for i, key in enumerate(list(kohya_state_dict.keys())[:10]):
        print(f"{i+1:2d}: {key}")

    # 保存原始PEFT keys
    with open("/project/llmsvgen/yinwei/HunyuanVideo-I2V/peft_original_keys.txt", 'w') as f:
        f.write("PEFT原始keys:\n")
        f.write("=" * 50 + "\n")
        for i, key in enumerate(peft_state_dict.keys(), 1):
            f.write(f"{i:4d}: {key}\n")

    # 保存转换后的keys
    with open("/project/llmsvgen/yinwei/HunyuanVideo-I2V/kohya_converted_keys.txt", 'w') as f:
        f.write("Kohya转换后keys:\n")
        f.write("=" * 50 + "\n")
        for i, key in enumerate(kohya_state_dict.keys(), 1):
            f.write(f"{i:4d}: {key}\n")

    print("\n结果已保存到:")
    print("- peft_original_keys.txt")
    print("- kohya_converted_keys.txt")

if __name__ == "__main__":
    debug_lora_keys()
