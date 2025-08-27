#!/bin/bash

# Self-contained frame_pack generation script
# Navigate to the project root first, then run the module
cd /project/llmsvgen/yinwei/musubi-tuner

python -m self_contained_frame_pack.fpack_generate_video --from_file /project/llmsvgen/yinwei/musubi-tuner/TEST_DATASET_1vid_5_8s1/prompts.txt \
--dit /project/llmsvgen/yinwei/musubi-tuner/conditions_models/FramePackI2V_HY_bf16.safetensors \
--vae /project/llmsvgen/yinwei/musubi-tuner/ckpts/hunyuan-video-t2v-720p/vae/pytorch_model.pt \
--text_encoder1 /project/llmsvgen/yinwei/FramePack/VideoTuna-dev/model_cache/models--hunyuanvideo-community--HunyuanVideo/snapshots/e8c2aaa66fe3742a32c11a6766aecbf07c56e773/text_encoder/model-00001-of-00004.safetensors \
--text_encoder2 /project/llmsvgen/yinwei/FramePack/VideoTuna-dev/model_cache/models--hunyuanvideo-community--HunyuanVideo/snapshots/e8c2aaa66fe3742a32c11a6766aecbf07c56e773/text_encoder_2/model.safetensors \
--image_encoder /project/llmsvgen/yinwei/FramePack/VideoTuna-dev/model_cache/models--lllyasviel--flux_redux_bfl/snapshots/45b801affc54ff2af4e5daf1b282e0921901db87/image_encoder/model.safetensors \
--save_path /project/llmsvgen/yinwei/musubi-tuner/PEFT_LoRA_test_output1 \
--infer_steps 30 --video_size 512 768  \
--seed 2024 --video_seconds 6 --lora_multiplier 1.0 \
--auto_detect_lora --save_lora_module_names \
--lora_weight /project/llmsvgen/yinwei/musubi-tuner/youtube_dataset_filtered_1vid_peft_lora1/youtube_dataset_filtered_tiny_peft_lora1-001840.safetensors