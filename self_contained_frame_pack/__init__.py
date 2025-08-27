"""
Self-contained frame_pack module for HunyuanVideo.

This package contains all the necessary modules to run HunyuanVideo inference
without dependencies on the full musubi_tuner package.

Main modules:
- hunyuan_video_packed: Main HunyuanVideo transformer model
- hunyuan_video_packed_inference: Inference-optimized version
- hunyuan_video_packed_fix: Fixed version of the model
- k_diffusion_hunyuan: K-diffusion sampling for HunyuanVideo
- hunyuan: Utility functions for HunyuanVideo
- framepack_utils: Utilities for loading models and encoders

Utility modules:
- utils: General utilities
- wrapper: Model wrappers
- uni_pc_fm: UniPC flow matching sampler
- clip_vision: CLIP vision utilities
- bucket_tools: Aspect ratio bucketing tools

Dependencies:
All required dependencies are included in the dependencies/ subdirectory.
"""

from .hunyuan_video_packed import HunyuanVideoTransformer3DModelPacked, load_packed_model
from .hunyuan_video_packed_inference import HunyuanVideoTransformer3DModelPackedInference
from .k_diffusion_hunyuan import sample_hunyuan
from .hunyuan import encode_prompt_conds, vae_decode, vae_encode
from .framepack_utils import load_vae, load_text_encoder1, load_text_encoder2, load_image_encoders
from . import fpack_cache_latents
from . import fpack_cache_text_encoder_outputs_distributed

__all__ = [
    # Main model classes
    "HunyuanVideoTransformer3DModelPacked",
    "HunyuanVideoTransformer3DModelPackedInference",
    
    # Loading functions
    "load_packed_model",
    "load_vae",
    "load_text_encoder1", 
    "load_text_encoder2",
    "load_image_encoders",
    
    # Inference functions
    "sample_hunyuan",
    "encode_prompt_conds",
    "vae_decode",
    "vae_encode",
]

__version__ = "1.0.0"
__author__ = "Self-contained frame_pack"
__description__ = "Self-contained HunyuanVideo frame_pack implementation"
