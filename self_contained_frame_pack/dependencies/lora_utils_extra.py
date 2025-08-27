"""
LoRA utilities for self-contained frame_pack.
Extracted from musubi_tuner.wan_generate_video.
"""

import os
import re
from types import ModuleType
from typing import Optional, List, Dict
import torch
from safetensors.torch import load_file
from .video_utils import synchronize_device

import logging

logger = logging.getLogger(__name__)


try:
    from lycoris.kohya import create_network_from_weights
except ImportError:
    create_network_from_weights = None


def save_lora_module_names(lora_sd: Dict[str, torch.Tensor], save_path: str) -> None:
    """Save LoRA module names to a text file."""
    module_names = list(set([k.split(".", 1)[0] for k in lora_sd.keys()]))
    module_names.sort()
    
    with open(save_path, 'w', encoding='utf-8') as f:
        f.write("LoRA Module Names\\n")
        f.write("=" * 50 + "\\n\\n")
        for i, name in enumerate(module_names):
            f.write(f"{i+1:4d}. {name}\\n")
        f.write(f"\\nTotal modules: {len(module_names)}\\n")
    
    logger.info(f"LoRA module names saved to: {save_path}")


def merge_lora_weights(
    lora_module: ModuleType,
    model: torch.nn.Module,
    args,
    device: torch.device,
    converter: Optional[callable] = None,
) -> None:
    """Merge LoRA weights to the model.

    Args:
        lora_module: LoRA module, e.g. lora_framepack
        model: DiT model
        args: command line arguments
        device: device to use
        converter: Optional callable to convert weights
    """
    if args.lora_weight is None or len(args.lora_weight) == 0:
        return

    for i, lora_weight in enumerate(args.lora_weight):
        if args.lora_multiplier is not None and len(args.lora_multiplier) > i:
            lora_multiplier = args.lora_multiplier[i]
        else:
            lora_multiplier = 1.0

        logger.info(f"Loading LoRA weights from {lora_weight} with multiplier {lora_multiplier}")
        weights_sd = load_file(lora_weight)
        
        # Save LoRA module names before conversion (if requested)
        if hasattr(args, 'save_lora_module_names') and args.save_lora_module_names:
            lora_name = os.path.splitext(os.path.basename(lora_weight))[0]
            module_names_path = os.path.join(os.path.dirname(lora_weight), f"{lora_name}_module_names.txt")
            save_lora_module_names(weights_sd, module_names_path)
        
        if converter is not None:
            weights_sd = converter(weights_sd)

        # apply include/exclude patterns
        original_key_count = len(weights_sd.keys())
        if hasattr(args, 'include_patterns') and args.include_patterns is not None and len(args.include_patterns) > i:
            include_pattern = args.include_patterns[i]
            regex_include = re.compile(include_pattern)
            weights_sd = {k: v for k, v in weights_sd.items() if regex_include.search(k)}
            logger.info(f"Filtered keys with include pattern {include_pattern}: {original_key_count} -> {len(weights_sd.keys())}")
            
        if hasattr(args, 'exclude_patterns') and args.exclude_patterns is not None and len(args.exclude_patterns) > i:
            original_key_count_ex = len(weights_sd.keys())
            exclude_pattern = args.exclude_patterns[i]
            regex_exclude = re.compile(exclude_pattern)
            weights_sd = {k: v for k, v in weights_sd.items() if not regex_exclude.search(k)}
            logger.info(
                f"Filtered keys with exclude pattern {exclude_pattern}: {original_key_count_ex} -> {len(weights_sd.keys())}"
            )
            
        if len(weights_sd) != original_key_count:
            remaining_keys = list(set([k.split(".", 1)[0] for k in weights_sd.keys()]))
            remaining_keys.sort()
            logger.info(f"Remaining LoRA modules after filtering: {remaining_keys}")
            if len(weights_sd) == 0:
                logger.warning(f"No keys left after filtering.")

        if hasattr(args, 'lycoris') and args.lycoris:
            if create_network_from_weights is None:
                raise ImportError("lycoris is not installed. Please install it to use lycoris LoRA.")
            lycoris_net, _ = create_network_from_weights(
                multiplier=lora_multiplier,
                file=None,
                weights_sd=weights_sd,
                unet=model,
                text_encoder=None,
                vae=None,
                for_inference=True,
            )
            lycoris_net.merge_to(None, model, weights_sd, dtype=None, device=device)
        else:
            network = lora_module.create_arch_network_from_weights(lora_multiplier, weights_sd, unet=model, for_inference=True)
            network.merge_to(None, model, weights_sd, device=device, non_blocking=True)

        synchronize_device(device)
        logger.info("LoRA weights loaded")

    # save model here before casting to dit_weight_dtype
    if hasattr(args, 'save_merged_model') and args.save_merged_model:
        logger.info(f"Saving merged model to {args.save_merged_model}")
        from safetensors.torch import save_file
        save_file(model.state_dict(), args.save_merged_model)
        logger.info("Merged model saved")
