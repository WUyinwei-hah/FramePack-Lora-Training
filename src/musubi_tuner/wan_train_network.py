import argparse
from typing import Optional
from PIL import Image


import numpy as np
import torch
import torchvision.transforms.functional as TF
from tqdm import tqdm
from accelerate import Accelerator, init_empty_weights

from musubi_tuner.dataset.image_video_dataset import ARCHITECTURE_WAN, ARCHITECTURE_WAN_FULL, load_video
from musubi_tuner.hv_generate_video import resize_image_to_bucket
from musubi_tuner.hv_train_network import (
    NetworkTrainer,
    load_prompts,
    clean_memory_on_device,
    setup_parser_common,
    read_config_from_file,
)
from musubi_tuner.wan_generate_video import parse_one_frame_inference_args

import logging

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

from musubi_tuner.utils import model_utils
from musubi_tuner.utils.safetensors_utils import load_safetensors, MemoryEfficientSafeOpen
from musubi_tuner.wan.configs import WAN_CONFIGS
from musubi_tuner.wan.modules.clip import CLIPModel
from musubi_tuner.wan.modules.model import WanModel, detect_wan_sd_dtype, load_wan_model
from musubi_tuner.wan.modules.t5 import T5EncoderModel
from musubi_tuner.wan.modules.vae import WanVAE
from musubi_tuner.wan.utils.fm_solvers_unipc import FlowUniPCMultistepScheduler


class WanNetworkTrainer(NetworkTrainer):
    def __init__(self):
        super().__init__()

    def get_wan_default_target_modules(self):
        """
        获取WAN模型的默认LoRA目标模块
        Get default LoRA target modules for WAN model
        """
        return [
            "linear",
            "to_q", 
            "to_k",
            "to_v",
            "to_out",
            "gate_proj",
            "up_proj", 
            "down_proj",
            "self_attn.q_proj",
            "self_attn.k_proj",
            "self_attn.v_proj",
            "self_attn.o_proj",
            "mlp.gate_proj",
            "mlp.up_proj",
            "mlp.down_proj",
            # Regex patterns for WAN transformer blocks
            ".*transformer_blocks.*.(to_q|to_k|to_v|to_out)",
            ".*blocks.*.(to_q|to_k|to_v|to_out)",
            ".*attn.*.(q_proj|k_proj|v_proj|o_proj)",
            ".*mlp.*.(gate_proj|up_proj|down_proj)",
        ]

    def create_peft_network_if_needed(self, args, transformer, net_kwargs):
        """
        如果启用PEFT，创建PEFT LoRA网络
        Create PEFT LoRA network if enabled
        """
        if not args.use_peft:
            return None
        
        print("🚀 使用PEFT库创建WAN LoRA网络")
        logger.info("🚀 使用PEFT库创建WAN LoRA网络")
        from musubi_tuner.networks import peft_lora
        
        # 设置WAN模型的默认目标模块
        if "target_modules" not in net_kwargs:
            net_kwargs["target_modules"] = self.get_wan_default_target_modules()
        
        network = peft_lora.create_peft_lora_network(
            base_model=transformer,
            lora_rank=args.network_dim or 4,
            lora_alpha=args.network_alpha,
            target_modules=net_kwargs.get("target_modules"),
            lora_dropout=args.network_dropout or 0.0,
            multiplier=1.0,
        )
        
        return network

    def train(self, args):
        """
        重写训练方法以支持WAN模型的PEFT LoRA
        Override train method to support PEFT LoRA for WAN model
        """
        # 首先调用父类的训练方法前半部分的逻辑，但在创建网络时使用WAN特定的设置
        # 由于我们需要在网络创建时插入WAN特定的逻辑，我们需要重写这部分
        
        # 检查基本参数
        if args.dataset_config is None:
            raise ValueError("dataset_config is required / dataset_configが必要です")
        if args.dit is None:
            raise ValueError("path to DiT model is required / DiTモデルのパスが必要です")
        
        # 处理模型特定参数
        self.handle_model_specific_args(args)
        
        # 如果使用PEFT，我们需要确保使用WAN特定的目标模块
        if args.use_peft:
            # 保存原始的network_args
            original_network_args = args.network_args.copy() if args.network_args else []
            
            # 检查是否已经指定了target_modules
            has_target_modules = False
            if args.network_args:
                for arg in args.network_args:
                    if arg.startswith("target_modules="):
                        has_target_modules = True
                        break
            
            # 如果没有指定target_modules，添加WAN默认的
            if not has_target_modules:
                wan_target_modules = self.get_wan_default_target_modules()
                target_modules_arg = f"target_modules={wan_target_modules}"
                if args.network_args is None:
                    args.network_args = []
                args.network_args.append(target_modules_arg)
                logger.info(f"为WAN模型设置默认PEFT目标模块: {len(wan_target_modules)}个模块")
            
            # 设置导出模块名的标志
            args._export_wan_modules = True
        
        # 调用父类的train方法，它会处理PEFT逻辑
        super().train(args)

    # region model specific

    @property
    def architecture(self) -> str:
        return ARCHITECTURE_WAN

    @property
    def architecture_full_name(self) -> str:
        return ARCHITECTURE_WAN_FULL

    def handle_model_specific_args(self, args):
        self.config = WAN_CONFIGS[args.task]
        # we cannot use config.i2v because Fun-Control T2V has i2v flag TODO refactor this
        self._i2v_training = "i2v" in args.task or "flf2v" in args.task
        self._control_training = self.config.is_fun_control

        self.dit_dtype = detect_wan_sd_dtype(args.dit)

        if self.dit_dtype == torch.float16:
            assert args.mixed_precision in ["fp16", "no"], "DiT weights are in fp16, mixed precision must be fp16 or no"
        elif self.dit_dtype == torch.bfloat16:
            assert args.mixed_precision in ["bf16", "no"], "DiT weights are in bf16, mixed precision must be bf16 or no"

        if args.fp8_scaled and self.dit_dtype.itemsize == 1:
            raise ValueError(
                "DiT weights is already in fp8 format, cannot scale to fp8. Please use fp16/bf16 weights / DiTの重みはすでにfp8形式です。fp8にスケーリングできません。fp16/bf16の重みを使用してください"
            )

        # dit_dtype cannot be fp8, so we select the appropriate dtype
        if self.dit_dtype.itemsize == 1:
            self.dit_dtype = torch.float16 if args.mixed_precision == "fp16" else torch.bfloat16

        args.dit_dtype = model_utils.dtype_to_str(self.dit_dtype)

        # Handle compatibility parameters mapping
        # Map HV-style parameters to WAN-style parameters
        if args.fp8_llm and not args.fp8_t5:
            args.fp8_t5 = args.fp8_llm
            logger.info("Mapped --fp8_llm to --fp8_t5 for WAN compatibility")
        
        if args.text_encoder1 and not args.t5:
            args.t5 = args.text_encoder1
            logger.info("Mapped --text_encoder1 to --t5 for WAN compatibility")
        
        # Ensure required WAN parameters are set
        if not hasattr(args, 't5') or args.t5 is None:
            if hasattr(args, 'text_encoder1') and args.text_encoder1:
                args.t5 = args.text_encoder1

        self.default_guidance_scale = 1.0  # not used

    def process_sample_prompts(
        self,
        args: argparse.Namespace,
        accelerator: Accelerator,
        sample_prompts: str,
    ):
        config = self.config
        device = accelerator.device
        t5_path, clip_path, fp8_t5 = args.t5, args.clip, args.fp8_t5

        logger.info(f"cache Text Encoder outputs for sample prompt: {sample_prompts}")
        prompts = load_prompts(sample_prompts)

        def encode_for_text_encoder(text_encoder):
            sample_prompts_te_outputs = {}  # (prompt) -> (embeds, mask)
            # with accelerator.autocast(), torch.no_grad(): # this causes NaN if dit_dtype is fp16
            t5_dtype = config.t5_dtype
            with torch.amp.autocast(device_type=device.type, dtype=t5_dtype), torch.no_grad():
                for prompt_dict in prompts:
                    if "negative_prompt" not in prompt_dict:
                        prompt_dict["negative_prompt"] = self.config["sample_neg_prompt"]
                    for p in [prompt_dict.get("prompt", ""), prompt_dict.get("negative_prompt", None)]:
                        if p is None:
                            continue
                        if p not in sample_prompts_te_outputs:
                            logger.info(f"cache Text Encoder outputs for prompt: {p}")

                            prompt_outputs = text_encoder([p], device)
                            sample_prompts_te_outputs[p] = prompt_outputs

            return sample_prompts_te_outputs

        # Load Text Encoder 1 and encode
        logger.info(f"loading T5: {t5_path}")
        t5 = T5EncoderModel(text_len=config.text_len, dtype=config.t5_dtype, device=device, weight_path=t5_path, fp8=fp8_t5)

        logger.info("encoding with Text Encoder 1")
        te_outputs_1 = encode_for_text_encoder(t5)
        del t5

        # load CLIP and encode image (for I2V training)
        # Note: VAE encoding is done in do_inference() for I2V training, because we have VAE in the pipeline. Control video is also done in do_inference()
        sample_prompts_image_embs = {}
        for prompt_dict in prompts:
            if prompt_dict.get("image_path", None) is not None and self.i2v_training:
                sample_prompts_image_embs[prompt_dict["image_path"]] = None  # this will be replaced with CLIP context
            if prompt_dict.get("end_image_path", None) is not None and self.i2v_training:
                sample_prompts_image_embs[prompt_dict["end_image_path"]] = None

        if len(sample_prompts_image_embs) > 0:
            logger.info(f"loading CLIP: {clip_path}")
            assert clip_path is not None, "CLIP path is required for I2V training / I2V学習にはCLIPのパスが必要です"
            clip = CLIPModel(dtype=config.clip_dtype, device=device, weight_path=clip_path)
            clip.model.to(device)

            logger.info(f"Encoding image to CLIP context")
            with torch.amp.autocast(device_type=device.type, dtype=torch.float16), torch.no_grad():
                for image_path in sample_prompts_image_embs:
                    logger.info(f"Encoding image: {image_path}")
                    img = Image.open(image_path).convert("RGB")
                    img = TF.to_tensor(img).sub_(0.5).div_(0.5).to(device)  # -1 to 1
                    clip_context = clip.visual([img[:, None, :, :]])
                    sample_prompts_image_embs[image_path] = clip_context

            del clip
            clean_memory_on_device(device)

        # prepare sample parameters
        sample_parameters = []
        for prompt_dict in prompts:
            prompt_dict_copy = prompt_dict.copy()

            p = prompt_dict.get("prompt", "")
            prompt_dict_copy["t5_embeds"] = te_outputs_1[p][0]

            p = prompt_dict.get("negative_prompt", None)
            if p is not None:
                prompt_dict_copy["negative_t5_embeds"] = te_outputs_1[p][0]

            p = prompt_dict.get("image_path", None)
            if p is not None and self.i2v_training:
                prompt_dict_copy["clip_embeds"] = sample_prompts_image_embs[p]

            p = prompt_dict.get("end_image_path", None)
            if p is not None and self.i2v_training:
                prompt_dict_copy["end_image_clip_embeds"] = sample_prompts_image_embs[p]

            sample_parameters.append(prompt_dict_copy)

        clean_memory_on_device(accelerator.device)

        return sample_parameters

    def do_inference(
        self,
        accelerator,
        args,
        sample_parameter,
        vae,
        dit_dtype,
        transformer,
        discrete_flow_shift,
        sample_steps,
        width,
        height,
        frame_count,
        generator,
        do_classifier_free_guidance,
        guidance_scale,
        cfg_scale,
        image_path=None,
        control_video_path=None,
    ):
        """architecture dependent inference"""
        model: WanModel = transformer
        device = accelerator.device
        if cfg_scale is None:
            cfg_scale = 5.0
        do_classifier_free_guidance = do_classifier_free_guidance and cfg_scale != 1.0

        # prepare parameters
        one_frame_mode = args.one_frame
        if one_frame_mode:
            target_index, control_indices, f_indices, one_frame_inference_index = parse_one_frame_inference_args(
                sample_parameter["one_frame"]
            )
            latent_video_length = len(f_indices)  # number of frames in the video
        else:
            target_index, control_indices, f_indices, one_frame_inference_index = None, None, None, None

            # Calculate latent video length based on VAE version
            latent_video_length = (frame_count - 1) // self.config["vae_stride"][0] + 1

        # Get embeddings
        context = sample_parameter["t5_embeds"].to(device=device)
        if do_classifier_free_guidance:
            context_null = sample_parameter["negative_t5_embeds"].to(device=device)
        else:
            context_null = None

        num_channels_latents = 16  # model.in_dim
        vae_scale_factor = self.config["vae_stride"][1]

        # Initialize latents
        lat_h = height // vae_scale_factor
        lat_w = width // vae_scale_factor
        shape_or_frame = (1, num_channels_latents, 1, lat_h, lat_w)
        latents = []
        for _ in range(latent_video_length):
            latents.append(torch.randn(shape_or_frame, generator=generator, device=device, dtype=torch.float32))
        latents = torch.cat(latents, dim=2)

        image_latents = None

        if one_frame_mode:
            # One frame inference mode
            logger.info(
                f"One frame inference mode: target_index={target_index}, control_indices={control_indices}, f_indices={f_indices}"
            )
            vae.to(device)
            vae.eval()

            # prepare start and control latent
            def encode_image(path):
                image = Image.open(path)
                if image.mode == "RGBA":
                    alpha = image.split()[-1]
                    image = image.convert("RGB")
                else:
                    alpha = None
                image = resize_image_to_bucket(image, (width, height))  # returns a numpy array
                image = torch.from_numpy(image).permute(2, 0, 1).unsqueeze(1).unsqueeze(0).float()  # 1, C, 1, H, W
                image = image / 127.5 - 1  # -1 to 1
                with torch.amp.autocast(device_type=device.type, dtype=vae.dtype), torch.no_grad():
                    image = image.to(device=device)
                    latent = vae.encode(image)[0]
                return latent, alpha

            control_latents = []
            control_alphas = []
            if "control_image_path" in sample_parameter:
                for control_image_path in sample_parameter["control_image_path"]:
                    control_latent, control_alpha = encode_image(control_image_path)
                    control_latents.append(control_latent)
                    control_alphas.append(control_alpha)

            with torch.amp.autocast(device_type=device.type, dtype=vae.dtype), torch.no_grad():
                black_image_latent = vae.encode([torch.zeros((3, 1, height, width), dtype=torch.float32, device=device)])[0]

            # Create latent and mask for the required number of frames
            image_latents = torch.zeros(4 + 16, len(f_indices), lat_h, lat_w, dtype=torch.float32, device=device)
            ci = 0
            for j, index in enumerate(f_indices):
                if index == target_index:
                    image_latents[4:, j : j + 1, :, :] = black_image_latent  # set black latent for the target frame
                else:
                    image_latents[:4, j, :, :] = 1.0  # set mask to 1.0 for the clean latent frames
                    image_latents[4:, j : j + 1, :, :] = control_latents[ci]  # set control latent
                    ci += 1
            image_latents = image_latents.unsqueeze(0)  # add batch dim

            vae.to("cpu")
            clean_memory_on_device(device)

        elif self.i2v_training or self.control_training:
            # Move VAE to the appropriate device for sampling: consider to cache image latents in CPU in advance
            vae.to(device)
            vae.eval()

            if self.i2v_training:
                image = Image.open(image_path)
                image = resize_image_to_bucket(image, (width, height))  # returns a numpy array
                image = torch.from_numpy(image).permute(2, 0, 1).unsqueeze(1).float()  # C, 1, H, W
                image = image / 127.5 - 1  # -1 to 1

                # Create mask for the required number of frames
                msk = torch.ones(1, frame_count, lat_h, lat_w, device=device)
                msk[:, 1:] = 0
                msk = torch.concat([torch.repeat_interleave(msk[:, 0:1], repeats=4, dim=1), msk[:, 1:]], dim=1)
                msk = msk.view(1, msk.shape[1] // 4, 4, lat_h, lat_w)
                msk = msk.transpose(1, 2)  # B, C, T, H, W

                with torch.amp.autocast(device_type=device.type, dtype=vae.dtype), torch.no_grad():
                    # Zero padding for the required number of frames only
                    padding_frames = frame_count - 1  # The first frame is the input image
                    image = torch.concat([image, torch.zeros(3, padding_frames, height, width)], dim=1).to(device=device)
                    y = vae.encode([image])[0]

                y = y[:, :latent_video_length]  # may be not needed
                y = y.unsqueeze(0)  # add batch dim
                image_latents = torch.concat([msk, y], dim=1)

            if self.control_training:
                # Control video
                video = load_video(control_video_path, 0, frame_count, bucket_reso=(width, height))  # list of frames
                video = np.stack(video, axis=0)  # F, H, W, C
                video = torch.from_numpy(video).permute(3, 0, 1, 2).float()  # C, F, H, W
                video = video / 127.5 - 1  # -1 to 1
                video = video.to(device=device)

                with torch.amp.autocast(device_type=device.type, dtype=vae.dtype), torch.no_grad():
                    control_latents = vae.encode([video])[0]
                    control_latents = control_latents[:, :latent_video_length]
                    control_latents = control_latents.unsqueeze(0)  # add batch dim

                # We supports Wan2.1-Fun-Control only
                if image_latents is not None:
                    image_latents = image_latents[:, 4:]  # remove mask for Wan2.1-Fun-Control
                    image_latents[:, :, 1:] = 0  # remove except the first frame
                else:
                    image_latents = torch.zeros_like(control_latents)  # B, C, F, H, W

                image_latents = torch.concat([control_latents, image_latents], dim=1)  # B, C, F, H, W

            vae.to("cpu")
            clean_memory_on_device(device)

        # use the default value for num_train_timesteps (1000)
        scheduler = FlowUniPCMultistepScheduler(shift=1, use_dynamic_shifting=False)
        scheduler.set_timesteps(sample_steps, device=device, shift=discrete_flow_shift)
        timesteps = scheduler.timesteps

        # Generate noise for the required number of frames only
        noise = torch.randn(16, latent_video_length, lat_h, lat_w, dtype=torch.float32, generator=generator, device=device).to(
            "cpu"
        )

        # prepare the model input
        max_seq_len = latent_video_length * lat_h * lat_w // (self.config.patch_size[1] * self.config.patch_size[2])
        arg_c = {"context": [context], "seq_len": max_seq_len}
        arg_null = {"context": [context_null], "seq_len": max_seq_len}

        if self.i2v_training and not one_frame_mode:
            arg_c["clip_fea"] = sample_parameter["clip_embeds"].to(device=device, dtype=dit_dtype)
            arg_null["clip_fea"] = arg_c["clip_fea"]
        if one_frame_mode:
            if "end_image_clip_embeds" in sample_parameter:
                arg_c["clip_fea"] = torch.cat(
                    [sample_parameter["clip_embeds"], sample_parameter["end_image_clip_embeds"]], dim=0
                ).to(device=device, dtype=dit_dtype)
            else:
                arg_c["clip_fea"] = sample_parameter["clip_embeds"].to(device=device, dtype=dit_dtype)
            arg_null["clip_fea"] = arg_c["clip_fea"]
            arg_c["f_indices"] = [f_indices]
            arg_null["f_indices"] = arg_c["f_indices"]
            # print(f"One arg_c: {arg_c}, arg_null: {arg_null}")
        if self.i2v_training or self.control_training:
            arg_c["y"] = image_latents
            arg_null["y"] = image_latents

        # Wrap the inner loop with tqdm to track progress over timesteps
        prompt_idx = sample_parameter.get("enum", 0)
        latent = noise
        with torch.no_grad():
            for i, t in enumerate(tqdm(timesteps, desc=f"Sampling timesteps for prompt {prompt_idx+1}")):
                latent_model_input = [latent.to(device=device)]
                timestep = t.unsqueeze(0)

                with accelerator.autocast():
                    noise_pred_cond = model(latent_model_input, t=timestep, **arg_c)[0].to("cpu")
                    if do_classifier_free_guidance:
                        noise_pred_uncond = model(latent_model_input, t=timestep, **arg_null)[0].to("cpu")
                    else:
                        noise_pred_uncond = None

                if do_classifier_free_guidance:
                    noise_pred = noise_pred_uncond + cfg_scale * (noise_pred_cond - noise_pred_uncond)
                else:
                    noise_pred = noise_pred_cond

                temp_x0 = scheduler.step(noise_pred.unsqueeze(0), t, latent.unsqueeze(0), return_dict=False, generator=generator)[0]
                latent = temp_x0.squeeze(0)

        # Move VAE to the appropriate device for sampling
        vae.to(device)
        vae.eval()

        # Decode latents to video
        logger.info(f"Decoding video from latents: {latent.shape}")
        latent = latent.unsqueeze(0)  # add batch dim
        latent = latent.to(device=device)

        if one_frame_mode:
            latent = latent[:, :, one_frame_inference_index : one_frame_inference_index + 1, :, :]  # select the one frame
        with torch.amp.autocast(device_type=device.type, dtype=vae.dtype), torch.no_grad():
            video = vae.decode(latent)[0]  # vae returns list
        video = video.unsqueeze(0)  # add batch dim
        del latent

        logger.info(f"Decoding complete")
        video = video.to(torch.float32).cpu()
        video = (video / 2 + 0.5).clamp(0, 1)  # -1 to 1 -> 0 to 1

        vae.to("cpu")
        clean_memory_on_device(device)

        return video

    def load_vae(self, args: argparse.Namespace, vae_dtype: torch.dtype, vae_path: str):
        vae_path = args.vae

        logger.info(f"Loading VAE model from {vae_path}")
        cache_device = torch.device("cpu") if args.vae_cache_cpu else None
        vae = WanVAE(vae_path=vae_path, device="cpu", dtype=vae_dtype, cache_device=cache_device)
        return vae

    def load_transformer(
        self,
        accelerator: Accelerator,
        args: argparse.Namespace,
        dit_path: str,
        attn_mode: str,
        split_attn: bool,
        loading_device: str,
        dit_weight_dtype: Optional[torch.dtype],
    ):
        model = load_wan_model(
            self.config, accelerator.device, dit_path, attn_mode, split_attn, loading_device, dit_weight_dtype, args.fp8_scaled
        )
        
        # 如果启用PEFT，导出模块信息用于调试
        if getattr(args, 'use_peft', False):
            try:
                self.export_wan_module_names(model)
                accelerator.print("✅ WAN模型模块信息已导出")
            except Exception as e:
                logger.warning(f"导出WAN模块信息失败: {e}")
        
        return model

    def scale_shift_latents(self, latents):
        return latents

    def call_dit(
        self,
        args: argparse.Namespace,
        accelerator: Accelerator,
        transformer,
        latents: torch.Tensor,
        batch: dict[str, torch.Tensor],
        noise: torch.Tensor,
        noisy_model_input: torch.Tensor,
        timesteps: torch.Tensor,
        network_dtype: torch.dtype,
    ):
        model: WanModel = transformer

        # I2V training and Control training
        image_latents = None
        clip_fea = None
        if self.i2v_training:
            image_latents = batch["latents_image"]
            image_latents = image_latents.to(device=accelerator.device, dtype=network_dtype)
            clip_fea = batch["clip"]
            clip_fea = clip_fea.to(device=accelerator.device, dtype=network_dtype)

            # clip_fea is [B, N, D] (normal) or [B, 1, N, D] (one frame) for I2V, and [B, 2, N, D] for FLF2V, we need to reshape it to [B, N, D] for I2V and [B*2, N, D] for FLF2V
            if clip_fea.shape[1] == 1:
                clip_fea = clip_fea.squeeze(1)
            elif clip_fea.shape[1] == 2:
                clip_fea = clip_fea.view(-1, clip_fea.shape[2], clip_fea.shape[3])

        if self.control_training:
            control_latents = batch["latents_control"]
            control_latents = control_latents.to(device=accelerator.device, dtype=network_dtype)
            if image_latents is not None:
                image_latents = image_latents[:, 4:]  # remove mask for Wan2.1-Fun-Control
                image_latents[:, :, 1:] = 0  # remove except the first frame
            else:
                image_latents = torch.zeros_like(control_latents)  # B, C, F, H, W
            image_latents = torch.concat([control_latents, image_latents], dim=1)  # B, C, F, H, W
            control_latents = None

        context = [t.to(device=accelerator.device, dtype=network_dtype) for t in batch["t5"]]

        # ensure the hidden state will require grad
        if args.gradient_checkpointing:
            noisy_model_input.requires_grad_(True)
            for t in context:
                t.requires_grad_(True)
            if image_latents is not None:
                image_latents.requires_grad_(True)
            if clip_fea is not None:
                clip_fea.requires_grad_(True)

        # call DiT
        lat_f, lat_h, lat_w = latents.shape[2:5]
        seq_len = lat_f * lat_h * lat_w // (self.config.patch_size[0] * self.config.patch_size[1] * self.config.patch_size[2])
        latents = latents.to(device=accelerator.device, dtype=network_dtype)
        noisy_model_input = noisy_model_input.to(device=accelerator.device, dtype=network_dtype)
        with accelerator.autocast():
            model_pred = model(noisy_model_input, t=timesteps, context=context, clip_fea=clip_fea, seq_len=seq_len, y=image_latents)
        model_pred = torch.stack(model_pred, dim=0)  # list to tensor

        # flow matching loss
        target = noise - latents

        return model_pred, target

    def scale_shift_latents(self, latents):
        """
        重写以添加PEFT内存清理
        Override to add PEFT memory cleanup
        """
        # WAN模型不需要缩放latents
        result = latents
        
        # 如果启用了PEFT，进行内存清理
        if hasattr(self, '_use_peft') and self._use_peft:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        
        return result

    def handle_model_specific_args(self, args):
        """
        重写以保存PEFT状态
        Override to save PEFT state
        """
        # 调用父类方法
        super().handle_model_specific_args(args)
        
        # 保存PEFT使用状态
        self._use_peft = getattr(args, 'use_peft', False)
        
        if self._use_peft:
            logger.info("🔧 WAN模型启用PEFT LoRA训练")

    def export_wan_module_names(self, transformer):
        """
        导出WAN模型的模块名称和类型到文件
        Export WAN model module names and types to file
        """
        def get_module_names(module, prefix=''):
            """递归获取模块中所有子模块的名称和类型"""
            module_names = []
            for name, child in module.named_modules():
                if prefix:
                    full_name = f"{prefix}.{name}" if name else prefix
                else:
                    full_name = name if name else "root"
                # 添加模块类型信息
                module_type = type(child).__name__
                module_names.append(f"{full_name}: {module_type}")
            return module_names

        # 获取所有模块名
        all_module_names = get_module_names(transformer)
        
        # 保存到txt文件
        output_file = "wan_transformer_modules.txt"
        with open(output_file, 'w', encoding='utf-8') as f:
            f.write("WAN Transformer模块名称和类型列表:\n")
            f.write("=" * 80 + "\n")
            f.write("格式: 模块路径: 模块类型\n")
            f.write("=" * 80 + "\n")
            for i, name in enumerate(all_module_names, 1):
                f.write(f"{i:4d}. {name}\n")
        
        logger.info(f"已保存WAN transformer模块名到文件: {output_file}")
        logger.info(f"总共找到 {len(all_module_names)} 个模块")
        
        return output_file

    # endregion model specific


def wan_setup_parser(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Wan2.1 specific parser setup"""
    parser.add_argument("--task", type=str, default="t2v-14B", choices=list(WAN_CONFIGS.keys()), help="The task to run.")
    parser.add_argument("--fp8_scaled", action="store_true", help="use scaled fp8 for DiT / DiTにスケーリングされたfp8を使う")
    parser.add_argument("--t5", type=str, default=None, help="text encoder (T5) checkpoint path")
    parser.add_argument("--fp8_t5", action="store_true", help="use fp8 for Text Encoder model")
    parser.add_argument(
        "--clip",
        type=str,
        default=None,
        help="text encoder (CLIP) checkpoint path, optional. If training I2V model, this is required",
    )
    parser.add_argument("--vae_cache_cpu", action="store_true", help="cache features in VAE on CPU")
    parser.add_argument("--one_frame", action="store_true", help="Use one frame sampling method for sample generation")
    
    # Add compatibility parameters for base class
    parser.add_argument("--dit_dtype", type=str, default=None, help="data type for DiT (auto-detected for WAN)")
    parser.add_argument("--dit_in_channels", type=int, default=16, help="input channels for DiT (WAN uses auto-detection)")
    parser.add_argument("--fp8_llm", action="store_true", help="use fp8 for LLM (same as fp8_t5 for WAN)")
    parser.add_argument("--text_encoder1", type=str, default=None, help="Text Encoder 1 (same as t5 for WAN)")
    parser.add_argument("--text_encoder2", type=str, default=None, help="Text Encoder 2 (not used in WAN)")
    parser.add_argument("--text_encoder_dtype", type=str, default=None, help="data type for Text Encoder")
    parser.add_argument("--vae_tiling", action="store_true", help="enable spatial tiling for VAE")
    parser.add_argument("--vae_chunk_size", type=int, default=None, help="chunk size for CausalConv3d in VAE")
    parser.add_argument("--vae_spatial_tile_sample_min_size", type=int, default=None, help="spatial tile sample min size for VAE")
    
    # Note: --use_peft is already defined in setup_parser_common() from hv_train_network.py
    return parser


def main():
    parser = setup_parser_common()
    parser = wan_setup_parser(parser)

    args = parser.parse_args()
    args = read_config_from_file(args, parser)

    args.dit_dtype = None  # automatically detected
    if args.vae_dtype is None:
        args.vae_dtype = "bfloat16"  # make bfloat16 as default for VAE

    trainer = WanNetworkTrainer()
    trainer.train(args)


if __name__ == "__main__":
    main()
