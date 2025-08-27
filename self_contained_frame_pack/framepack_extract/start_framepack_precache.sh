export PYTHONPATH=${PYTHONPATH}:`pwd`
for ((i=0;i<$HOST_GPU_NUM;++i)); do
    CUDA_VISIBLE_DEVICES=$i python3 -u hyvideo/hyvae_extract/run.py --local_rank $i --config '/project/llmsvgen/yinwei/HunyuanVideo-I2V/vae_custom.yaml'&
done
CUDA_VISIBLE_DEVICES=0 python3 -u /project/llmsvgen/yinwei/HunyuanVideo-I2V/self_contained_frame_pack/framepack_extract/fp_cache_latents.py --local_rank 0 --config '/project/llmsvgen/yinwei/HunyuanVideo-I2V/self_contained_frame_pack/framepack_extract/framepack.yaml'&
wait

echo "Finished."
