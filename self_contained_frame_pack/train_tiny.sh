
#!/bin/bash

# Self-contained FramePack training script
cd /project/llmsvgen/yinwei/musubi-tuner

CUDA_VISIBLE_DEVICES=0 python -m accelerate.commands.launch --num_processes 1 --mixed_precision bf16 --main_process_port 29600 -m self_contained_frame_pack.simple_trainer  \
    --dit /project/llmsvgen/yinwei/musubi-tuner/conditions_models/FramePackI2V_HY_bf16.safetensors \
    --vae /project/llmsvgen/yinwei/musubi-tuner/ckpts/hunyuan-video-t2v-720p/vae/pytorch_model.pt \
    --text_encoder1 /project/llmsvgen/yinwei/FramePack/VideoTuna-dev/model_cache/models--hunyuanvideo-community--HunyuanVideo/snapshots/e8c2aaa66fe3742a32c11a6766aecbf07c56e773/text_encoder/model-00001-of-00004.safetensors \
    --text_encoder2 /project/llmsvgen/yinwei/FramePack/VideoTuna-dev/model_cache/models--hunyuanvideo-community--HunyuanVideo/snapshots/e8c2aaa66fe3742a32c11a6766aecbf07c56e773/text_encoder_2/model.safetensors \
    --image_encoder /project/llmsvgen/yinwei/FramePack/VideoTuna-dev/model_cache/models--lllyasviel--flux_redux_bfl/snapshots/45b801affc54ff2af4e5daf1b282e0921901db87/image_encoder/model.safetensors \
    --dataset_config /project/llmsvgen/yinwei/musubi-tuner/dataset_config_train_1vid_5_8s1.toml \
    --sdpa  --split_attn --mixed_precision bf16 \
    --optimizer_type adamw8bit --learning_rate 1e-4 --gradient_checkpointing \
    --timestep_sampling shift --weighting_scheme none --discrete_flow_shift 3.0 \
    --max_data_loader_n_workers 1 --persistent_data_loader_workers \
    --network_module networks.lora_framepack --network_dim 64 --network_alpha 64 \
    --max_train_epochs 200000 --save_every_n_epochs 40 --seed 42 --use_peft \
    --save_every_n_steps 200 \
    --logging_dir ./logs --log_with tensorboard \
    --output_dir /project/llmsvgen/yinwei/musubi-tuner/youtube_dataset_filtered_1vid_peft_lora1 --output_name youtube_dataset_filtered_tiny_peft_lora1