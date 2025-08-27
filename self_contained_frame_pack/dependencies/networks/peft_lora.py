# PEFT LoRA implementation using HuggingFace PEFT library
# 使用HuggingFace PEFT库的LoRA实现

import logging
import os
import time
import torch
import torch.nn as nn
from typing import Dict, List, Optional, Union
from peft import LoraConfig, get_peft_model, PeftModel, TaskType
from safetensors.torch import save_file, load_file

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')


class PeftLoRAWrapper(torch.nn.Module):
    """
    Wrapper class for PEFT LoRA model to maintain compatibility with existing network interface
    包装PEFT LoRA模型的类，保持与现有网络接口的兼容性
    """
    
    def __init__(
        self,
        base_model: torch.nn.Module,
        lora_config: LoraConfig,
        multiplier: float = 1.0,
    ):
        super().__init__()
        self.lora_config = lora_config
        self.multiplier = multiplier
        
        # 冻结原始模型参数
        for param in base_model.parameters():
            param.requires_grad_(False)
        
        # 应用PEFT LoRA - 这会就地修改base_model
        self.model = get_peft_model(base_model, lora_config)
        
        # 不保存base_model的引用以节省内存
        # self.base_model = base_model  # 删除这个引用
        
        logger.info(f"🔧 创建PEFT LoRA模型: rank={lora_config.r}, alpha={lora_config.lora_alpha}")
        
        # 打印可训练参数统计
        self._print_trainable_parameters()
        
        # 验证参数设置
        self._verify_parameter_setup()
    
    def _print_trainable_parameters(self):
        """打印可训练参数统计信息"""
        trainable_params = 0
        all_param = 0
        for param in self.model.parameters():
            all_param += param.numel()
            if param.requires_grad:
                trainable_params += param.numel()
        
        # 格式化参数数量显示
        def format_param_count(count):
            if count >= 1e9:
                return f"{count/1e9:.2f}B"
            elif count >= 1e6:
                return f"{count/1e6:.2f}M"
            elif count >= 1e3:
                return f"{count/1e3:.2f}K"
            else:
                return str(count)
        
        # 记录到日志，减少控制台输出
        logger.info(f"📊 PEFT LoRA参数统计: 可训练参数={trainable_params:,}, 总参数={all_param:,}, 占比={100 * trainable_params / all_param:.4f}%")
    
    def _verify_parameter_setup(self):
        """验证参数设置是否正确"""
        base_model_trainable = 0
        lora_trainable = 0
        base_model_total = 0
        
        for name, param in self.model.named_parameters():
            if "lora_" in name.lower() or "adapter" in name.lower():
                if param.requires_grad:
                    lora_trainable += param.numel()
            else:
                base_model_total += param.numel()
                if param.requires_grad:
                    base_model_trainable += param.numel()
        
        print(f"  - 基础模型可训练参数: {base_model_trainable:,}")
        print(f"  - 基础模型总参数: {base_model_total:,}")
        print(f"  - LoRA可训练参数: {lora_trainable:,}")
        
        if base_model_trainable > 0:
            print("⚠️  警告: 基础模型参数不应该是可训练的!")
            logger.warning("基础模型参数被设置为可训练，这可能导致内存泄漏!")
        else:
            print("✅ 参数设置正确: 只有LoRA参数是可训练的")
            logger.info("✅ 参数设置验证通过")
    
    def apply_to(self, text_encoders=None, unet=None, apply_text_encoder=True, apply_unet=True):
        """
        兼容性方法 - PEFT已经自动应用了LoRA
        Compatibility method - PEFT automatically applies LoRA
        """
        print("✅ PEFT LoRA已自动应用到模型")
        logger.info("✅ PEFT LoRA已自动应用到模型")
    
    def prepare_optimizer_params(self, unet_lr: float = 1e-4, **kwargs):
        """
        准备优化器参数
        Prepare optimizer parameters
        """
        # 不要调用self.requires_grad_(True)，这会影响所有参数
        # 只设置LoRA参数为可训练
        
        # 获取PEFT模型中的可训练参数（只有LoRA参数）
        trainable_params = []
        lora_param_count = 0
        
        # PEFT模型会自动管理哪些参数是可训练的
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                trainable_params.append(param)
                lora_param_count += param.numel()
                print(f"  可训练参数: {name}, 大小: {param.shape}")
        
        # 验证是否只有LoRA参数是可训练的
        all_param_count = sum(p.numel() for p in self.model.parameters())
        trainable_ratio = lora_param_count / all_param_count * 100 if all_param_count > 0 else 0
        
        # 构建参数组
        param_groups = [{"params": trainable_params, "lr": unet_lr}]
        lr_descriptions = ["peft_lora"]
        
        print(f"📊 PEFT LoRA优化器参数准备完成:")
        print(f"  - 可训练参数数量: {len(trainable_params)}")
        print(f"  - 可训练参数总计: {lora_param_count:,}")
        print(f"  - 总参数数量: {all_param_count:,}")
        print(f"  - 可训练比例: {trainable_ratio:.4f}%")
        print(f"  - 学习率: {unet_lr}")
        
        logger.info(f"📊 PEFT LoRA优化器参数准备完成: 参数数量={len(trainable_params)}, 可训练比例={trainable_ratio:.4f}%, 学习率={unet_lr}")
        
        return param_groups, lr_descriptions
    
    def prepare_grad_etc(self, unet):
        """
        兼容性方法 - 准备梯度相关设置
        Compatibility method - prepare gradient related settings
        """
        # 不要调用self.requires_grad_(True)，PEFT已经正确设置了梯度
        # 验证LoRA参数的梯度设置
        lora_params_with_grad = 0
        total_lora_params = 0
        
        for name, param in self.model.named_parameters():
            if "lora_" in name.lower() or "adapter" in name.lower():
                total_lora_params += 1
                if param.requires_grad:
                    lora_params_with_grad += 1
        
        print(f"✅ PEFT LoRA梯度设置完成: {lora_params_with_grad}/{total_lora_params} LoRA参数启用梯度")
        logger.info(f"✅ PEFT LoRA梯度设置完成: {lora_params_with_grad}/{total_lora_params} LoRA参数启用梯度")
    
    def load_weights(self, file_path: str):
        """
        加载LoRA权重
        Load LoRA weights
        """
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"LoRA权重文件不存在: {file_path}")
        
        try:
            if file_path.endswith('.safetensors'):
                state_dict = load_file(file_path)
            else:
                state_dict = torch.load(file_path, map_location="cpu")
            
            # 加载到PEFT模型
            missing_keys, unexpected_keys = self.model.load_state_dict(state_dict, strict=False)
            
            # 过滤掉非LoRA相关的缺失键（这些通常是正常的）
            non_lora_missing = [k for k in missing_keys if not any(lora_pattern in k for lora_pattern in ['lora_A', 'lora_B', 'lora_', 'adapter'])]
            lora_missing = [k for k in missing_keys if any(lora_pattern in k for lora_pattern in ['lora_A', 'lora_B', 'lora_', 'adapter'])]
            
            info = {
                "missing_keys": missing_keys,
                "unexpected_keys": unexpected_keys,
                "non_lora_missing": non_lora_missing,
                "lora_missing": lora_missing
            }
            
            logger.info(f"✅ 成功加载PEFT LoRA权重: {file_path}")
            
            # 只对真正重要的LoRA相关缺失键发出警告
            if lora_missing:
                logger.warning(f"LoRA相关缺失的键: {lora_missing}")
            
            # 对于非LoRA的缺失键，只在调试模式下显示
            if non_lora_missing:
                logger.debug(f"非LoRA层缺失的键 (正常): {len(non_lora_missing)}个")
                
            if unexpected_keys:
                logger.debug(f"意外的键: {len(unexpected_keys)}个")
            
            return info
            
        except Exception as e:
            logger.error(f"加载PEFT LoRA权重失败: {e}")
            raise
    
    @staticmethod
    def create_from_weights(
        base_model: torch.nn.Module,
        weights_path: str,
        multiplier: float = 1.0,
        **kwargs
    ) -> 'PeftLoRAWrapper':
        """
        从已保存的PEFT LoRA权重创建模型
        Create PEFT LoRA model from saved weights
        
        Args:
            base_model: 基础模型
            weights_path: 权重文件路径
            multiplier: LoRA乘数
            **kwargs: 其他参数
        
        Returns:
            PeftLoRAWrapper实例
        """
        if not os.path.exists(weights_path):
            raise FileNotFoundError(f"PEFT LoRA权重文件不存在: {weights_path}")
        
        try:
            # 加载权重和元数据
            if weights_path.endswith('.safetensors'):
                from safetensors.torch import load_file
                from safetensors import safe_open
                
                state_dict = load_file(weights_path)
                
                # 读取元数据
                with safe_open(weights_path, framework="pt") as f:
                    metadata = f.metadata() or {}
            else:
                checkpoint = torch.load(weights_path, map_location='cpu')
                state_dict = checkpoint.get('state_dict', checkpoint)
                metadata = checkpoint.get('metadata', {})
            
            # 从元数据中提取LoRA配置
            lora_r = int(float(metadata.get('lora_r', 4)))
            lora_alpha = int(float(metadata.get('lora_alpha', lora_r)))
            lora_dropout = float(metadata.get('lora_dropout', 0.0))
            
            # 解析target_modules
            target_modules_str = metadata.get('lora_target_modules', None)
            if target_modules_str:
                # 简单解析字符串表示的列表
                import ast
                try:
                    target_modules = ast.literal_eval(target_modules_str)
                except:
                    # 如果解析失败，使用默认值
                    target_modules = None
            else:
                target_modules = None
            
            logger.info(f"从权重文件读取LoRA配置: r={lora_r}, alpha={lora_alpha}, dropout={lora_dropout}")
            
            # 创建LoRA配置
            lora_config = LoraConfig(
                r=lora_r,
                lora_alpha=lora_alpha,
                target_modules=target_modules or get_default_target_modules(),
                lora_dropout=lora_dropout,
                init_lora_weights="gaussian",
            )
            
            # 创建PEFT LoRA包装器
            wrapper = PeftLoRAWrapper(base_model, lora_config, multiplier)
            
            # 加载权重
            wrapper.load_weights(weights_path)
            
            return wrapper
            
        except Exception as e:
            logger.error(f"从权重创建PEFT LoRA模型失败: {e}")
            raise
    
    def save_weights(self, file_path: str, dtype=None, metadata=None):
        """
        保存LoRA权重
        Save LoRA weights
        """
        try:
            # 获取PEFT模型的状态字典
            state_dict = self.model.state_dict()
            
            # 过滤出LoRA相关的权重
            lora_state_dict = {}
            for key, value in state_dict.items():
                if "lora_" in key or "adapter" in key:
                    lora_state_dict[key] = value
            
            # 转换数据类型
            if dtype is not None:
                for key in list(lora_state_dict.keys()):
                    v = lora_state_dict[key]
                    v = v.detach().clone().to("cpu").to(dtype)
                    lora_state_dict[key] = v
            
            # 准备元数据
            if metadata is None:
                metadata = {}
            
            # 添加PEFT相关元数据
            base_model_name = "Unknown"
            if hasattr(self.model, 'base_model'):
                base_model_name = type(self.model.base_model).__name__
            
            metadata.update({
                "peft_type": "LORA",
                "lora_r": str(self.lora_config.r),
                "lora_alpha": str(self.lora_config.lora_alpha),
                "lora_target_modules": str(self.lora_config.target_modules),
                "lora_dropout": str(getattr(self.lora_config, 'lora_dropout', 0.0)),
                "base_model": base_model_name,
            })
            
            # 保存文件
            if file_path.endswith('.safetensors'):
                # 计算模型哈希
                # Inline model_utils function to avoid dependency
                def str_to_dtype(dtype_str: str):
                    dtype_mapping = {
                        'float32': torch.float32, 'float': torch.float32,
                        'float16': torch.float16, 'half': torch.float16,
                        'bfloat16': torch.bfloat16,
                        'float64': torch.float64, 'double': torch.float64,
                        'int8': torch.int8, 'int16': torch.int16,
                        'int32': torch.int32, 'int': torch.int32,
                        'int64': torch.int64, 'long': torch.int64,
                    }
                    return dtype_mapping.get(dtype_str, torch.float32)
                # Simplified hash calculation without model_utils dependency
                metadata["sshs_model_hash"] = "unknown"
                metadata["sshs_legacy_hash"] = "unknown"
                
                save_file(lora_state_dict, file_path, metadata)
            else:
                torch.save(lora_state_dict, file_path)
            
            logger.info(f"✅ 成功保存PEFT LoRA权重: {file_path}")
            logger.info(f"  - 保存的参数数量: {len(lora_state_dict)}")
            
        except Exception as e:
            logger.error(f"保存PEFT LoRA权重失败: {e}")
            raise
    
    def enable_gradient_checkpointing(self):
        """
        启用梯度检查点
        Enable gradient checkpointing
        """
        if hasattr(self.model, 'enable_input_require_grads'):
            self.model.enable_input_require_grads()
        
        if hasattr(self.model, 'enable_gradient_checkpointing'):
            self.model.enable_gradient_checkpointing()
            logger.info("✅ 已启用梯度检查点")
        elif hasattr(self.model, 'base_model') and hasattr(self.model.base_model, 'enable_gradient_checkpointing'):
            self.model.base_model.enable_gradient_checkpointing()
            logger.info("✅ 已启用梯度检查点")
        else:
            logger.warning("⚠️  模型不支持梯度检查点")
    
    def set_multiplier(self, multiplier):
        """
        设置LoRA乘数（PEFT中通过scaling处理）
        Set LoRA multiplier (handled through scaling in PEFT)
        """
        self.multiplier = multiplier
        logger.info(f"设置LoRA乘数: {multiplier}")
    
    def forward(self, *args, **kwargs):
        """前向传播"""
        return self.model(*args, **kwargs)
    
    def train(self, mode=True):
        """设置训练模式"""
        self.model.train(mode)
        return self
    
    def eval(self):
        """设置评估模式"""
        self.model.eval()
        return self
    
    def on_epoch_start(self, unet):
        """每个epoch开始时调用"""
        self.train()
    
    def on_step_start(self):
        """每个step开始时调用"""
        # 清理不必要的缓存
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        pass
    
    def get_trainable_params(self):
        """获取可训练参数"""
        return self.model.parameters()
    
    def is_mergeable(self):
        """检查是否可以合并"""
        return True
    
    def set_enabled(self, is_enabled):
        """设置是否启用"""
        # PEFT LoRA总是启用的
        pass
    
    def prepare_network(self, args):
        """准备网络"""
        pass
    
    def cleanup_memory(self):
        """清理内存缓存"""
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
    
    def __del__(self):
        """析构函数 - 清理资源"""
        try:
            self.cleanup_memory()
        except:
            pass


def create_peft_lora_network(
    base_model: torch.nn.Module,
    lora_rank: int = 4,
    lora_alpha: int = None,
    target_modules: List[str] = None,
    lora_dropout: float = 0.0,
    multiplier: float = 1.0,
    **kwargs
) -> PeftLoRAWrapper:
    """
    创建PEFT LoRA网络
    Create PEFT LoRA network
    
    Args:
        base_model: 基础模型
        lora_rank: LoRA rank (r)
        lora_alpha: LoRA alpha，如果为None则使用lora_rank
        target_modules: 目标模块列表
        lora_dropout: LoRA dropout率
        multiplier: LoRA乘数
        **kwargs: 其他参数
    
    Returns:
        PeftLoRAWrapper实例
    """
    if lora_alpha is None:
        lora_alpha = lora_rank
    
    if target_modules is None:
        # 默认目标模块 - 适用于HunyuanVideo DiT
        target_modules = [
            "linear",
            "attn.to_q",
            "attn.to_k",
            "attn.to_v",
            "attn.to_out.0",
            "attn.add_q_proj",
            "attn.add_k_proj",
            "attn.add_v_proj",
            "attn.to_add_out",

            # FeedForward
            "ff.net.0.proj",
            "ff.net.2",

            # Context branch
            "ff_context.net.0.proj",
            "ff_context.net.2",
            "proj_out",
            "image_projection.up",
            "image_projection.down",


            # Regex pattern for all transformer_blocks / single_transformer_blocks
            "(transformer_blocks|single_transformer_blocks).*(to_q|to_k|to_v|to_out.0|add_q_proj|add_k_proj|add_v_proj|to_add_out)",
        ]
    
    lora_config = LoraConfig(
        r=lora_rank,
        lora_alpha=lora_alpha,
        target_modules=target_modules,
        init_lora_weights="gaussian",
    )
    
    return PeftLoRAWrapper(base_model, lora_config, multiplier)


def get_default_target_modules() -> List[str]:
    """
    获取默认的目标模块列表
    Get default target modules list
    
    Returns:
        默认目标模块列表
    """
    return [
        "linear",
        "attn.to_q",
        "attn.to_k", 
        "attn.to_v",
        "attn.to_out.0",
        "attn.add_q_proj",
        "attn.add_k_proj",
        "attn.add_v_proj",
        "attn.to_add_out",
        
        # FeedForward
        "ff.net.0.proj",
        "ff.net.2",
        
        # Context branch
        "ff_context.net.0.proj",
        "ff_context.net.2",
        "proj_out",
        "image_projection.up",
        "image_projection.down",
        
        # Regex pattern for all transformer_blocks / single_transformer_blocks
        "(transformer_blocks|single_transformer_blocks).*(to_q|to_k|to_v|to_out.0|add_q_proj|add_k_proj|add_v_proj|to_add_out)",
    ]


# 兼容性函数 - 与现有API保持一致
def create_arch_network(
    multiplier: float,
    network_dim: Optional[int],
    network_alpha: Optional[float],
    vae: nn.Module,
    text_encoders: List[nn.Module],
    unet: nn.Module,
    neuron_dropout: Optional[float] = None,
    **kwargs
):
    """
    创建架构特定的网络 - PEFT版本
    Create architecture-specific network - PEFT version
    """
    if network_dim is None:
        network_dim = 4
    if network_alpha is None:
        network_alpha = network_dim
    
    print(f"🎯 创建PEFT LoRA网络配置:")
    print(f"  - LoRA rank: {network_dim}")
    print(f"  - LoRA alpha: {network_alpha}")
    print(f"  - Multiplier: {multiplier}")
    
    logger.info(f"使用PEFT库创建LoRA网络: rank={network_dim}, alpha={network_alpha}, multiplier={multiplier}")
    
    # 从kwargs中提取目标模块
    target_modules = kwargs.get("target_modules", None)
    
    return create_peft_lora_network(
        base_model=unet,
        lora_rank=network_dim,
        lora_alpha=network_alpha,
        target_modules=target_modules,
        lora_dropout=neuron_dropout or 0.0,
        multiplier=multiplier,
        **kwargs
    )
