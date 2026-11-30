# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# NVIDIA CORPORATION and its licensors retain all intellectual property
# and proprietary rights in and to this software, related documentation
# and any modifications thereto.  Any use, reproduction, disclosure or
# distribution of this software and related documentation without an express
# license agreement from NVIDIA CORPORATION is strictly prohibited.

from collections import defaultdict
from functools import partial
import json
import os

import torch
import torch.nn as nn
import transformers
from transformers import Trainer, logging
from transformers.trainer import is_sagemaker_mp_enabled
from transformers.trainer_callback import TrainerCallback  # noqa: E402

# Fix: import torch.distributed as dist
import torch.distributed as dist

logger = logging.get_logger(__name__)


def resolve_spatial_scale(name, lr_scale):
    """F_spatial 算子内部子键匹配: 特定键在前, geo 兜底在后.

    匹配顺序即正确性: `out_proj` / `mu_max` / `mlp_tau` / `tau_raw` /
    `q_sem|k_sem|v_sem` 依次匹配, 其余 spatial_aligns 参数归几何群。
    V3.1: `spatial_tau_head` (tau_raw) 与 `spatial_tau_sample` (mlp_tau) 独立
    成档, 供消融以 lr=0 档冻结 (AdamW 解耦衰减 ∝ lr, lr=0 严格不动)。返回 (子键名, 相对 base_lr 的倍率)。

    回退规则 (向后兼容): 子键缺省时退回旧整组键 `spatial_align`; 两者都缺省时为
    1.0 —— 只传旧串时行为与 v1 完全一致。调用方必须已确认 `'spatial_align' in name`。
    """
    if 'out_proj' in name:
        key = 'spatial_out_proj'
    elif 'mu_max' in name:
        key = 'spatial_mu'
    elif 'mlp_tau' in name:
        # 2026-09-27: mlp_tau 已从 StereoGeoAlignment 物理移除 → 该分支成为
        # 兼容死代码 (旧 LR_SCALE 串中的 spatial_tau_sample 键闲置无害)
        key = 'spatial_tau_sample'
    elif name.endswith('tau_raw'):
        key = 'spatial_tau_head'
    elif 'umf_gate' in name:
        # 外挂 UMFNet 置信度门控 (UmfConfidenceGate) 独立档: 缺省回落几何群
        # (与算子主档同倍率), 再缺省旧整组键 spatial_align —— 旧 LR_SCALE 串
        # 不含 spatial_umf 时行为与回落几何群完全一致 (向后兼容)
        return 'spatial_umf', lr_scale.get('spatial_umf',
               lr_scale.get('spatial_geo', lr_scale.get('spatial_align', 1.0)))
    elif '.uam.' in name:
        # UMFNet UAM (潜高斯对齐) 独立档: 缺省回落几何群 (同倍率)
        return 'spatial_umf_uam', lr_scale.get('spatial_umf_uam',
               lr_scale.get('spatial_geo', lr_scale.get('spatial_align', 1.0)))
    elif any(s in name for s in ('q_sem', 'k_sem', 'v_sem')):
        key = 'spatial_sem'
    else:
        key = 'spatial_geo'
    return key, lr_scale.get(key, lr_scale.get('spatial_align', 1.0))


def resolve_projection_scale(name, lr_scale):
    """投影层跨光谱融合内部子键匹配: 融合底座 / 交叉注意力主档 / g 算子 / v 算子.

    参数树: `vision_model.projection_fusion.blocks.{i}.` 下
      - `attn.geo.*` (几何+真空核心 GeoVacCore) → g 算子 (几何通道: mlp_v_* / mlp_mu /
        mlp_A / mlp_b / mlp_L / mlp_q_res / mlp_k_res / mu_max) / v 算子 (逐头 tau_raw);
        旧路径 `attn.op.*` (ViT 端算子包装) 同样识别: 另含语义投影 q·k·v_sem / 出口 out_proj;
      - `attn.to_q/to_k/to_v` → `proj_sem` (满维语义 QKV 投影);
      - `attn.to_out` → `proj_out_proj` (满维出口投影);
      - `umf_gate.*` (外挂 UMFNet 置信度门控 UmfConfidenceGate) → `proj_umf`
        (缺省回落 proj_geo);
      - `norm_*` 与 `ffn.*` → 融合底座主档 `proj_fusion` (Pre-Norm + SwiGLU FFN).
    回退规则: 各子键缺省时回落到 `proj_align` 主档 (再缺省 1.0); `proj_tau_head`
    为 v 算子的兼容别名 (与空间线 spatial_tau_head 同语义)。
    调用方必须已确认 `'projection_fusion' in name`。
    """
    if '.attn.geo.' in name or '.attn.op.' in name:
        if 'out_proj' in name:
            key, cands = 'proj_out_proj', ('proj_out_proj',)
        elif 'mu_max' in name:
            key, cands = 'proj_mu', ('proj_mu',)
        elif name.endswith('tau_raw'):
            key, cands = 'proj_vac', ('proj_vac', 'proj_tau_head')
        elif any(s in name for s in ('q_sem', 'k_sem', 'v_sem')):
            key, cands = 'proj_sem', ('proj_sem',)
        else:
            key, cands = 'proj_geo', ('proj_geo',)
    elif '.attn.to_out' in name:
        key, cands = 'proj_out_proj', ('proj_out_proj',)
    elif any(s in name for s in ('.attn.to_q', '.attn.to_k', '.attn.to_v')):
        key, cands = 'proj_sem', ('proj_sem',)
    elif '.umf_gate.' in name:
        # 外挂 UMFNet 置信度门控 (逐块独立) 独立档: 缺省回落 proj_geo (g 算子档),
        # 再缺省 proj_align 主档 —— 旧 LR_SCALE 串不含 proj_umf 时行为向后兼容
        key, cands = 'proj_umf', ('proj_umf', 'proj_geo')
    elif '.uam.' in name:
        # UMFNet UAM 对齐槽位独立档: 缺省回落 proj_geo (对齐机制同档)
        key, cands = 'proj_umf_uam', ('proj_umf_uam', 'proj_geo')
    else:
        key, cands = 'proj_fusion', ('proj_fusion',)
    for cand in cands:
        if cand in lr_scale:
            return key, lr_scale[cand]
    return key, lr_scale.get('proj_align', 1.0)


def build_lr_groups(named_parameters, base_lr, lr_scale, decay_set, weight_decay):
    """按 lr_scale 子键把参数分为 optimizer 参数组.

    匹配优先级: spatial_align (先于 vision_model —— spatial 参数名同时含
    'vision_model' 子串, 顺序颠倒会把算子整组错误归入主干档) → projection_fusion
    (投影层跨光谱融合独立档, 同理先于 vision_model 匹配) → vision_model →
    language_model → 其余归 mlp connector。

    合并不变量: 相同 (模块类, lr, decay) 的参数并入同一 group。
    named_parameters 需为 list[(name, param)]; requires_grad=False 的参数跳过。
    返回 list[(group_key, group_dict)], group_dict 含 params/lr/weight_decay,
    外加 class 标签 (调用方组装 optimizer 前可剥掉)。
    """
    llm_scale = lr_scale.get('llm', 1.0)
    vit_scale = lr_scale.get('vision_model', 1.0)
    mlp_scale = lr_scale.get('mlp', 1.0)

    groups = defaultdict(lambda: {"params": [], "lr": None, "weight_decay": None})
    for name, param in named_parameters:
        if not param.requires_grad:
            continue
        in_decay = name in decay_set

        if 'spatial_align' in name:
            subkey, scale = resolve_spatial_scale(name, lr_scale)
            lr = base_lr * scale
            gk = ('spatial', lr, in_decay)
        elif 'projection_fusion' in name:
            # 投影层跨光谱融合 (ViT 出口→patch_merger→mlp1 通路): 独立档 ——
            # 融合底座 / 交叉注意力主档 / g 算子 (几何通道) / v 算子 (真空阈值) 分档
            subkey, scale = resolve_projection_scale(name, lr_scale)
            lr = base_lr * scale
            gk = (subkey, lr, in_decay)
        elif 'vision_model' in name:
            lr = base_lr * vit_scale
            gk = ('vision', lr, in_decay)
        elif 'language_model' in name:
            lr = base_lr * llm_scale
            gk = ('llm', lr, in_decay)
        else:
            lr = base_lr * mlp_scale
            gk = ('mlp', lr, in_decay)
        g = groups[gk]
        g["params"].append(param)
        g["lr"] = lr
        g["weight_decay"] = weight_decay if in_decay else 0.0

    return list(groups.items())


def create_optimizer_various_lr(self):
    """
    Setup the optimizer with customizable learning rate scales for different model components.
    `lr_scale` is a string that defines the scale of learning rates for different components 
    in the form of "vision_model: 0.1, mlp: 1.0, llm: 1.0, spatial_out_proj: 20.0, ...".
    """
    opt_model = self.model_wrapped if is_sagemaker_mp_enabled() else self.model
    # if self.optimizer is None:
    if True:
        base_lr = self.args.learning_rate
        
        # Parse lr_scale and apply the scaling factors
        lr_scale = dict()
        if hasattr(self.args, 'lr_scale') and self.args.lr_scale:
            for pair in self.args.lr_scale.split(','):
                k, v = pair.split(':')
                lr_scale[k.strip()] = float(v.strip())
        else:
            raise ValueError(f"Please provide lr_scale in the form of 'vision_model: 0.1, mlp: 1.0, llm: 1.0' {self.args.lr_scale}")

        decay_parameters = self.get_decay_parameter_names(self.model)
        decay_set = set(decay_parameters)

        grouped = build_lr_groups(list(self.model.named_parameters()), base_lr,
                                  lr_scale, decay_set, self.args.weight_decay)

        # 打印分组摘要 (替代逐参数 print); class 标签用于 smoke 时核对分档归属.
        # 用 print 而非 logger: eaglevl.* 命名空间不经 transformers 日志根,
        # logger.info 会被默认 verbosity 静默, 摘要必须落在 training_log 里
        show_rank0 = not (dist.is_available() and dist.is_initialized()) or dist.get_rank() == 0
        if show_rank0:
            for gk, g in grouped:
                print(f"[OptGroup] class={gk[0]}, lr={g['lr']:.6e}, wd={g['weight_decay']}, "
                      f"n_params={len(g['params'])}", flush=True)

        optimizer_grouped_parameters = [
            {"params": g["params"], "lr": g["lr"], "weight_decay": g["weight_decay"]}
            for _, g in grouped
        ]
        optimizer_cls, optimizer_kwargs = Trainer.get_optimizer_cls_and_kwargs(self.args)
        self.optimizer = optimizer_cls(optimizer_grouped_parameters, **optimizer_kwargs)
        
        if optimizer_cls.__name__ == "Adam8bit":
            import bitsandbytes
            manager = bitsandbytes.optim.GlobalOptimManager.get_instance()
            skipped = 0
            for module in opt_model.modules():
                if isinstance(module, nn.Embedding):
                    skipped += sum({p.data_ptr(): p.numel() for p in module.parameters()}.values())
                    logger.info(f"skipped {module}: {skipped/2**20}M params")
                    manager.register_module_override(module, "weight", {"optim_bits": 32})
                    logger.debug(f"bitsandbytes: will optimize {module} in fp32")
            logger.info(f"skipped: {skipped/2**20}M params")
    
    if is_sagemaker_mp_enabled():
        self.optimizer = smp.DistributedOptimizer(self.optimizer)
    
    # Track learning rate for each parameter
    param_to_lr = {}
    for group in optimizer_grouped_parameters:
        lr = group.get('lr', None)
        for param in group['params']:
            param_to_lr[param] = lr

    # Print trainable parameters and their learning rates
    # Fix: dist was undefined, need to import torch.distributed as dist
    if show_rank0:
        logger.info("=" * 40)
        logger.info("{:<40} {:<20} {:<10}".format("Parameter Name", "Size", "Learning Rate"))
        logger.info("=" * 40)

        # Print parameter names, sizes, and associated learning rates
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                lr = param_to_lr.get(param, "N/A")
                logger.info(f"{name:<40} {str(param.shape):<20} {lr:<10}")
        
        logger.info("=" * 40)

    return self.optimizer

def replace_create_optimizer_with_various_lr():
    print('Replace original create_optimizer with custom create_optimizer')
    transformers.Trainer.create_optimizer = create_optimizer_various_lr
