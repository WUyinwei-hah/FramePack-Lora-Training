import torch
from diffusers import HunyuanVideoFramepackPipeline, HunyuanVideoFramepackTransformer3DModel
from diffusers.utils import export_to_video, load_image
from transformers import SiglipImageProcessor, SiglipVisionModel
from safetensors.torch import load_file


def load_lora_for_transformer(transformer, lora_path, lora_prefix="Hunyuan_video_I2V_lora", alpha=1.0, device=0):
    """
    Load LoRA weights for transformer model
    Args:
        transformer: The transformer model to load LoRA into
        lora_path: Path to the LoRA safetensors file
        lora_prefix: Prefix for LoRA layers in the state dict
        alpha: LoRA scaling factor
        device: Device to load weights on
    """
    # Load LoRA weight from .safetensors
    state_dict = load_file(lora_path, device=device)
    visited = []

    # Directly update weight in transformer model
    for key in state_dict:
        # Skip alpha parameters and visited keys
        if ".alpha" in key or key in visited:
            continue

        # Only process transformer weights (skip text encoder weights)
        if "text" in key:
            continue

        # Parse layer information
        key_base = key.split(".")[0]

        # Handle different prefix formats
        if lora_prefix in key_base:
            # Remove the full prefix
            layer_name = key_base.replace(lora_prefix + "_", "", 1)
        else:
            # Fallback: try to find any lora prefix
            lora_prefixes = ["Hunyuan_video_I2V_lora", "lora"]
            layer_name = key_base
            for prefix in lora_prefixes:
                if prefix in key_base:
                    layer_name = key_base.replace(prefix + "_", "", 1)
                    break

        layer_infos = layer_name.split("_")
        curr_layer = transformer

        # Find the target layer
        temp_name = layer_infos.pop(0)
        while len(layer_infos) > -1:
            try:
                curr_layer = curr_layer.__getattr__(temp_name)
                if len(layer_infos) > 0:
                    temp_name = layer_infos.pop(0)
                elif len(layer_infos) == 0:
                    break
            except Exception:
                if len(temp_name) > 0:
                    temp_name += "_" + layer_infos.pop(0)
                else:
                    temp_name = layer_infos.pop(0)

        # Get paired keys (lora_up and lora_down)
        pair_keys = []
        if "lora_down" in key:
            pair_keys.append(key.replace("lora_down", "lora_up"))
            pair_keys.append(key)
        else:
            pair_keys.append(key)
            pair_keys.append(key.replace("lora_up", "lora_down"))

        # Update weight
        if len(state_dict[pair_keys[0]].shape) == 4:
            weight_up = state_dict[pair_keys[0]].squeeze(3).squeeze(2).to(torch.float32)
            weight_down = (
                state_dict[pair_keys[1]].squeeze(3).squeeze(2).to(torch.float32)
            )
            # Move weights to the same device as the layer
            device = curr_layer.weight.data.device
            weight_up = weight_up.to(device)
            weight_down = weight_down.to(device)
            curr_layer.weight.data += alpha * torch.mm(
                weight_up, weight_down
            ).unsqueeze(2).unsqueeze(3)
        else:
            weight_up = state_dict[pair_keys[0]].to(torch.float32)
            weight_down = state_dict[pair_keys[1]].to(torch.float32)
            # Move weights to the same device as the layer
            device = curr_layer.weight.data.device
            weight_up = weight_up.to(device)
            weight_down = weight_down.to(device)
            curr_layer.weight.data += alpha * torch.mm(weight_up, weight_down)

        # Update visited list
        for item in pair_keys:
            visited.append(item)

    del state_dict
    return transformer


def verify_lora_loading(transformer, lora_path, lora_prefix="Hunyuan_video_I2V_lora"):
    """
    Verify that LoRA weights have been correctly loaded by checking key statistics
    """
    from safetensors.torch import load_file
    import numpy as np

    print("Verifying LoRA loading...")

    # Load original LoRA weights to compare
    state_dict = load_file(lora_path, device="cpu")

    # Track verification results
    total_layers = 0
    modified_layers = 0
    mismatched_layers = 0

    visited = []

    for key in state_dict:
        if ".alpha" in key or key in visited:
            continue

        if "text" in key:  # Skip text encoder weights
            continue

        total_layers += 1

        try:
            # Parse layer information
            key_base = key.split(".")[0]

            # Handle different prefix formats
            if lora_prefix in key_base:
                # Remove the full prefix
                layer_name = key_base.replace(lora_prefix + "_", "", 1)
            else:
                # Fallback: try to find any lora prefix
                lora_prefixes = ["Hunyuan_video_I2V_lora", "lora"]
                for prefix in lora_prefixes:
                    if prefix in key_base:
                        layer_name = key_base.replace(prefix + "_", "", 1)
                        break
                else:
                    print(f"Warning: Could not parse layer name from {key_base}")
                    continue

            layer_infos = layer_name.split("_")
            curr_layer = transformer

            # Find the target layer
            temp_name = layer_infos.pop(0)
            while len(layer_infos) > -1:
                try:
                    curr_layer = curr_layer.__getattr__(temp_name)
                    if len(layer_infos) > 0:
                        temp_name = layer_infos.pop(0)
                    elif len(layer_infos) == 0:
                        break
                except Exception:
                    if len(temp_name) > 0:
                        temp_name += "_" + layer_infos.pop(0)
                    else:
                        temp_name = layer_infos.pop(0)

            # Check if layer weight has non-zero values (indicating LoRA was applied)
            weight_mean = curr_layer.weight.data.abs().mean().item()
            weight_std = curr_layer.weight.data.std().item()

            if weight_mean > 1e-6:  # If mean is not zero, layer was modified
                modified_layers += 1
            else:
                print(f"Warning: Layer {key} appears unmodified (mean: {weight_mean:.6f})")

            # Get paired keys
            pair_keys = []
            if "lora_down" in key:
                pair_keys.append(key.replace("lora_down", "lora_up"))
                pair_keys.append(key)
            else:
                pair_keys.append(key)
                pair_keys.append(key.replace("lora_up", "lora_down"))

            # Verify LoRA weights exist and have expected shapes
            for pair_key in pair_keys:
                if pair_key not in state_dict:
                    print(f"Error: Missing LoRA weight {pair_key}")
                    mismatched_layers += 1
                else:
                    lora_weight = state_dict[pair_key]
                    if len(lora_weight.shape) == 4:
                        expected_shape = (lora_weight.shape[0], lora_weight.shape[1])
                    else:
                        expected_shape = lora_weight.shape

                    # Check if computed weight shape matches expectation
                    if hasattr(curr_layer.weight, 'shape'):
                        layer_shape = curr_layer.weight.shape
                        if len(lora_weight.shape) == 4:
                            # For 4D LoRA weights, check after squeezing
                            if layer_shape[0] != lora_weight.shape[1] or layer_shape[1] != lora_weight.shape[0]:
                                print(f"Warning: Shape mismatch for {key}: layer {layer_shape}, LoRA {lora_weight.shape}")
                                mismatched_layers += 1

            # Mark as visited
            for item in pair_keys:
                visited.append(item)

        except Exception as e:
            print(f"Error verifying layer {key}: {str(e)}")
            mismatched_layers += 1

    del state_dict

    # Print verification summary
    print("\nLoRA Verification Summary:")
    print(f"  Total LoRA layers: {total_layers}")
    print(f"  Successfully modified layers: {modified_layers}")
    print(f"  Layers with issues: {mismatched_layers}")

    if mismatched_layers == 0 and modified_layers > 0:
        print("  ✅ LoRA appears to be loaded correctly!")
        return True
    elif modified_layers == 0:
        print("  ❌ No layers appear to be modified - LoRA loading may have failed!")
        return False
    else:
        print(f"  ⚠️  Found {mismatched_layers} layers with issues - please check the warnings above")
        return False


# LoRA configuration - set these variables to enable LoRA loading
LORA_PATH = "/project/llmsvgen/yinwei/HunyuanVideo-I2V/framepack_1samples/0003_HYVideo_T2_20250827_132441_i2v_lora/checkpoints/global_step3500/pytorch_lora_kohaya_weights.safetensors"  # Path to LoRA safetensors file, set to None to disable LoRA
LORA_PREFIX = "Hunyuan_video_I2V_lora_Hunyuan_video_I2V_lora"  # Prefix for LoRA layers
LORA_ALPHA = 1.0  # LoRA scaling factor
LORA_DEVICE = 0  # Device to load LoRA weights on

transformer = HunyuanVideoFramepackTransformer3DModel.from_pretrained(
    "lllyasviel/FramePackI2V_HY", torch_dtype=torch.bfloat16
)

# Load LoRA if path is specified
if LORA_PATH is not None:
    print(f"Loading LoRA from: {LORA_PATH}")
    transformer = load_lora_for_transformer(
        transformer, LORA_PATH, LORA_PREFIX, LORA_ALPHA, LORA_DEVICE
    )
    print("LoRA loaded successfully!")

    # Verify LoRA loading
    if verify_lora_loading(transformer, LORA_PATH, LORA_PREFIX):
        print("🎉 LoRA verification passed - ready for inference!")
    else:
        print("⚠️  LoRA verification failed - please check the warnings above")

feature_extractor = SiglipImageProcessor.from_pretrained(
    "lllyasviel/flux_redux_bfl", subfolder="feature_extractor"
)
image_encoder = SiglipVisionModel.from_pretrained(
    "lllyasviel/flux_redux_bfl", subfolder="image_encoder", torch_dtype=torch.float16
)
pipe = HunyuanVideoFramepackPipeline.from_pretrained(
    "hunyuanvideo-community/HunyuanVideo",
    transformer=transformer,
    feature_extractor=feature_extractor,
    image_encoder=image_encoder,
    torch_dtype=torch.float16,
)

# Enable memory optimizations
pipe.enable_model_cpu_offload()
pipe.vae.enable_tiling()

prompt = "The dinosaur moves its feet. The dinosaur stomps its feet."
first_image = load_image(
    "/project/llmsvgen/yinwei/HunyuanVideo-I2V/pBOiHrU08Ts_0000020_first_frame.jpg"
)
output = pipe(
    image=first_image,
    # last_image=last_image,
    prompt=prompt,
    height=512,
    width=720,
    num_frames=129,
    num_inference_steps=30,
    guidance_scale=9.0,
    generator=torch.Generator().manual_seed(0),
    sampling_type="inverted_anti_drifting",
).frames[0]
export_to_video(output, "output.mp4", fps=30)

# Usage example for LoRA:
# 1. Set LORA_PATH to your LoRA safetensors file path
#    LORA_PATH = "/path/to/your/lora.safetensors"
#
# 2. Optionally adjust other LoRA parameters:
#    LORA_PREFIX = "Hunyuan_video_I2V_lora"  # Usually don't need to change
#    LORA_ALPHA = 1.0  # LoRA scaling factor (0.5-2.0 recommended)
#    LORA_DEVICE = 0  # GPU device ID
#
# 3. Run the script - LoRA will be loaded automatically if LORA_PATH is set