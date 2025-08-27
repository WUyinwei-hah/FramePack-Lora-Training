import torch
from diffusers import HunyuanVideoImageToVideoPipeline, HunyuanVideoTransformer3DModel
from diffusers.utils import load_image, export_to_video

model_id = "hunyuanvideo-community/HunyuanVideo-I2V"
transformer = HunyuanVideoTransformer3DModel.from_pretrained(
    model_id, subfolder="transformer", torch_dtype=torch.bfloat16
)
pipe = HunyuanVideoImageToVideoPipeline.from_pretrained(
    model_id, transformer=transformer, torch_dtype=torch.float16
)
pipe.vae.enable_tiling()
pipe.to("cuda")

prompt = "a cartoon character sits on a toilet"
image = load_image(
    "/project/llmsvgen/yinwei/musubi-tuner/TEST_DATASET_tiny_5_8s/01.jpg",
)

output = pipe(image=image, prompt=prompt, height=512, width=720, num_frames=81).frames[0]
export_to_video(output, "output.mp4", fps=15)