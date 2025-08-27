python3 sample_image2video.py \
   --model HYVideo-T/2 \
   --prompt "The dinosaur moves its feet. The dinosaur stomps its feet" \
   --i2v-mode \
   --i2v-image-path /project/llmsvgen/yinwei/HunyuanVideo-I2V/pBOiHrU08Ts_0000020_first_frame.jpg \
   --i2v-resolution 540p \
   --i2v-stability \
   --infer-steps 50 \
   --video-length 81 \
   --flow-reverse \
   --flow-shift 5.0 \
   --embedded-cfg-scale 6.0 \
   --seed 0 \
   --use-cpu-offload \
   --save-path ./results_10samples \
   # --lora-scale 1.0 \
   # --use-lora \
   # --lora-path /project/llmsvgen/yinwei/HunyuanVideo-I2V/log_EXP/0007_HYVideo_T2_20250820_212536_i2v_lora/checkpoints/global_step2000/pytorch_lora_kohaya_weights.safetensors