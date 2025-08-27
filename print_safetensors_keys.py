from safetensors import safe_open
import os

def print_safetensors_keys(file_path):
    """
    打印safetensors文件的keys
    """
    if not os.path.exists(file_path):
        print(f"文件不存在: {file_path}")
        return

    print(f"正在读取文件: {file_path}")
    print("=" * 60)

    try:
        with safe_open(file_path, framework="pt", device="cpu") as f:
            keys = list(f.keys())
            print(f"共找到 {len(keys)} 个keys:")
            print("-" * 40)

            for i, key in enumerate(keys, 1):
                print(f"{i:2d}: {key}")

            # 同时保存到txt文件
            output_file = file_path.rsplit('.', 1)[0] + "_keys.txt"
            with open(output_file, 'w', encoding='utf-8') as txt_f:
                txt_f.write(f"SafeTensors Keys for: {os.path.basename(file_path)}\n")
                txt_f.write("=" * 60 + "\n")
                txt_f.write(f"Total keys: {len(keys)}\n")
                txt_f.write("-" * 40 + "\n")
                for i, key in enumerate(keys, 1):
                    txt_f.write(f"{i:2d}: {key}\n")

            print(f"\nKeys已保存到: {output_file}")

    except Exception as e:
        print(f"读取文件时出错: {e}")

if __name__ == "__main__":
    file_path = "/project/llmsvgen/yinwei/HunyuanVideo-I2V/framepack_1samples/0003_HYVideo_T2_20250827_132441_i2v_lora/checkpoints/global_step3000/pytorch_lora_kohaya_weights.safetensors"
    print_safetensors_keys(file_path)
