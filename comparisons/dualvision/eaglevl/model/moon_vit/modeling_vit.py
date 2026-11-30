# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# NVIDIA CORPORATION and its licensors retain all intellectual property
# and proprietary rights in and to this software, related documentation
# and any modifications thereto.  Any use, reproduction, disclosure or
# distribution of this software and related documentation without an express
# license agreement from NVIDIA CORPORATION is strictly prohibited.

import math
import os
import re
from copy import deepcopy
from typing import Union, Tuple, Sequence, Optional, List

import torch
import torch.nn as nn
import torch.nn.functional as F
try:
    from transformers.activations import PytorchGELUTanh
except ImportError:
    PytorchGELUTanh = lambda: nn.GELU(approximate='tanh')
from transformers.modeling_utils import PreTrainedModel
from transformers.utils import is_flash_attn_2_available

if is_flash_attn_2_available():
    from flash_attn import flash_attn_varlen_func
else:
    flash_attn_varlen_func = None

from transformers.configuration_utils import PretrainedConfig


class MoonViTConfig(PretrainedConfig):
    model_type = "moonvit"

    def __init__(
        self,
        patch_size: int = 14,
        init_pos_emb_height: int = 64,
        init_pos_emb_width: int = 64,
        num_attention_heads: int = 16,
        num_hidden_layers: int = 27,
        hidden_size: int = 1152,
        intermediate_size: int = 4304,
        merge_kernel_size: tuple[int, int] = (2, 2),
        spatial_alignment: Optional[dict] = None,
        single_stream_exit: bool = False,
        exit_fusion: Optional[dict] = None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.patch_size = patch_size
        # Positional embedding config
        self.init_pos_emb_height = init_pos_emb_height
        self.init_pos_emb_width = init_pos_emb_width
        # Transformer config
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        # Patch merger config
        self.merge_kernel_size = merge_kernel_size
        # 跨光谱空间对齐算子 (F_spatial) 配置, 如
        # {"enable": True, "bottleneck_dim": 144, "apply_layers": "final"};
        # None = 关闭, 与原版行为逐位一致
        self.spatial_alignment = spatial_alignment
        # 路线 B (双进单出): 编码器出口只交付融合后的可见光单流, TIR token 流
        # 就地销毁 (patch_merger 之前修剪); False = 路线 A 全量双流交付
        self.single_stream_exit = bool(single_stream_exit)
        # DualVision 出口融合 (双进单出 v2) 配置, 如
        # {"enable": True, "n_blocks": 3, "window_radius": 1, "n_heads": 1};
        # None = 关闭, 与基线行为逐位一致; 与 spatial_alignment 解耦 (替换式对照)
        self.exit_fusion = exit_fusion


def multihead_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    q_cu_seqlens: Optional[torch.Tensor] = None,
    k_cu_seqlens: Optional[torch.Tensor] = None,
):
    """Multi-head attention using flash attention 2.

    Args:
        q, k, v: tensor of shape (batch_size, seqlen, num_heads, head_dim),
            or (tot_seqlens, num_heads, head_dim) if packing.
        q_cu_seqlens (torch.Tensor): cumulative sequence lengths of q.
            The first element should be 0 and the last element should be q.shape[0].
        k_cu_seqlens (torch.Tensor): cumulative sequence lengths of k.
            The first element should be 0 and the last element should be k.shape[0].

    Returns:
        output: shape (batch_size, seqlen, dim) or (tot_seqlens, dim) if packing,
            where dim = num_heads * head_dim
    """
    # Unified format legal check
    assert q.dim() == k.dim() == v.dim() == 3, "q, k, v must have 3 dims"
    assert q_cu_seqlens[-1] == q.shape[0], "q_cu_seqlens must sum to q.shape[0]"
    assert (
        k_cu_seqlens[-1] == k.shape[0] == v.shape[0]
    ), "k_cu_seqlens must sum to k.shape[0]"
    assert q.dtype in [
        torch.bfloat16,
        torch.float16,
    ], f"unsupported dtype {q.dtype} for multihead attn"

    # flash_attn 缺失时回退 sdpa (与 runtime 链行为一致; runtime 链此处另有 warning 日志)
    if flash_attn_varlen_func is None:
        return sdpa_attention(
            q,
            k,
            v,
            q_cu_seqlens=q_cu_seqlens,
            k_cu_seqlens=k_cu_seqlens,
        )

    # 保守上界: q.shape[0] ≥ 任意段长度 (免 .item() GPU→CPU 同步, 27 块 × 2 = 54 次/前向)
    max_seqlen_q = q.shape[0]
    max_seqlen_k = k.shape[0]
    attn_out = flash_attn_varlen_func(
        q,
        k,
        v,
        q_cu_seqlens,
        k_cu_seqlens,
        max_seqlen_q,
        max_seqlen_k,
        causal=False,
    )
    attn_out = attn_out.flatten(start_dim=-2)

    return attn_out


def sdpa_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    q_cu_seqlens: Optional[torch.Tensor] = None,
    k_cu_seqlens: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """SDPA attention.

    Args:
        q, k, v: tensor of shape (batch_size, seqlen, num_heads, head_dim),
            or (tot_seqlens, num_heads, head_dim) if packing.
    """
    seq_length = q.shape[0]
    attention_mask = torch.zeros(
        [1, seq_length, seq_length], device=q.device, dtype=torch.bool
    )
    for i in range(1, len(q_cu_seqlens)):
        attention_mask[
            ...,
            q_cu_seqlens[i - 1] : q_cu_seqlens[i],
            q_cu_seqlens[i - 1] : q_cu_seqlens[i],
        ] = True
    q = q.transpose(0, 1)
    k = k.transpose(0, 1)
    v = v.transpose(0, 1)
    attn_output = F.scaled_dot_product_attention(q, k, v, attention_mask, dropout_p=0.0)
    attn_output = attn_output.transpose(0, 1)
    attn_output = attn_output.reshape(seq_length, -1)
    return attn_output


def eager_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    q_cu_seqlens: Optional[torch.Tensor] = None,
    k_cu_seqlens: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    seq_length = q.shape[0]
    attention_mask = torch.zeros(
        [1, seq_length, seq_length], device=q.device, dtype=torch.bool
    )
    for i in range(1, len(q_cu_seqlens)):
        attention_mask[
            ...,
            q_cu_seqlens[i - 1] : q_cu_seqlens[i],
            q_cu_seqlens[i - 1] : q_cu_seqlens[i],
        ] = True
    q = q.transpose(0, 1)
    k = k.transpose(0, 1)
    v = v.transpose(0, 1)

    attn_weight = q @ k.transpose(-2, -1) / math.sqrt(q.shape[-1])
    attn_weight += attention_mask
    attn_weight = torch.softmax(attn_weight, dim=-1, dtype=torch.float32).to(q.dtype)

    attn_output = attn_weight @ v
    attn_output = attn_output.transpose(0, 1)
    attn_output = attn_output.reshape(seq_length, -1)
    return attn_output


VL_VISION_ATTENTION_FUNCTIONS = {
    "flash_attention_2": multihead_attention,
    "sdpa": sdpa_attention,
    "eager": eager_attention,
}


class StereoGeoAlignment(nn.Module):
    """几何偏置逐层算子 (Stereo-Geo Adapter, V3.1) —— 双齐次解析内积 + 残差 + 真空基态.

    定位: ViT 中深层 (Block 6~26 输出后) 每层一个, 在 RGB←TIR 跨模态注意力中
    提供几何偏置, 防止两模态空间错位取错位置; TIR 特征原样透传, ViT 出口统一销毁。

    数学骨架 (每头 h ∈ [0, H)):
      B_geo^h(i,j) = −0.5·(p̃_h,i − p'_h,j)ᵀ M_h (p̃_h,i − p'_h,j)   (严格负定, 无行常数)
    双齐次无损折叠为 4 维对偶内积 (排列固定, 禁止对调索引 2/3):
      q_ana^h = [M_h·p̃_h, 1.0, −0.5·p̃ᵀM_h p̃]      (Q 侧, 索引 3 = E_self 对偶项)
      k_ana^h = [p'_h, −0.5·p'ᵀM_h p', 1.0]          (K 侧, 索引 2 = K_energy)
    8 个头 = 8 个深度层假设 (Softmax 自动软选择视差最匹配的深度), 求和后:
      score_geo = Σ_h q_ana^h·k_ana^h + q_res·k_res
    解析通道 8×4=32 维 + 逐头残差 8×2=16 维 → 增广 [144 | 32 | 16] = 192 维
    (32×6, Tensor Core head_dim 对齐, 零 padding), FA2 显式 softmax_scale = 1/√144。

    真空基态 (V3.1, 取代 v2.x 供体侧 saliency gate): 每段 K 尾部追加 1 个真空
    Token, K 仅在解析段每头索引 2 注入 tau_share = tau_raw·geo_scale/8 (Q 侧
    索引 2 为常数 1.0, 标度闭环后 Logit_vac ≡ mean_h(tau_raw)), V 严格全零 ——
    Softmax 获得弃权选项: 真实 TIR 通行率 G_i = σ(F_i − Logit_vac), 无信息 TIR
    的 F_i ≪ Logit_vac 时交付坍缩为零。tau_raw [H] 逐头静态可学习基础阈值
    (2026-09-27: mlp_tau 逐样本自适应缩放已彻底移除 —— 消融实验证明该组件失效)。

    冷启动恒等: W_proj 零初始化 → 第一步输出 ≡ x_rgb (恒等映射);
    TIR 不被修改 (公理 TIR 辅助), 由 ViT 出口统一销毁。
    """

    ANALYTIC_HEAD_DIM = 4      # [M·p̃_x, M·p̃_y, 1.0, −0.5 p̃ᵀM p̃] ↔ [p'_x, p'_y, K_energy, 1.0]
    RESIDUAL_HEAD_DIM = 2      # 逐头残差维 (8 头 × 2 = 16, 与解析 32 守恒几何总维 48)
    MLP_HIDDEN = 288

    def __init__(self, hidden_dim: int = 1152, bottleneck_dim: int = 144,
                 disparity_heads: int = 8, use_geo_channel: bool = True,
                 use_vacuum_state: bool = True, use_geo_bias: bool = True):
        super().__init__()
        d, h = int(bottleneck_dim), int(disparity_heads)
        self.hidden_dim = hidden_dim
        self.bottleneck_dim = d
        self.disparity_heads = h
        # 消融开关: use_geo_channel=False → 关闭全部几何通道 (解析 32 + 残差 16)
        # 与真空基态, 只保留纯语义 144 维跨模态注意力; 几何子模块不创建 (无未用参数, DDP 安全)
        self.use_geo_channel = bool(use_geo_channel)
        # 真空基态开关 (V3.1, 取代 saliency gate): tau 注入点在解析段索引 2, 依赖
        # 几何通道 → 消融模式强制关闭。属性必须定义在 use_geo_channel 分支之外 ——
        # forward 无条件引用, 定义在分支内会使消融分支 AttributeError (E16)。
        self.use_vacuum_state = bool(use_vacuum_state) and self.use_geo_channel
        # 几何偏置开关 (V3.1 消融): False 时仅置零 K 侧几何段 (解析+残差) —— 真实
        # token 的几何内积归零, 而 Q 侧保留: 真空 logit 依赖 Q 侧解析段索引 2 的常数
        # 1.0, 置零 Q 侧会使真空失效。同样依赖几何通道, 消融模式强制关闭; 属性在
        # use_geo_channel 分支外 (E-A5/E16)。
        self.use_geo_bias = bool(use_geo_bias) and self.use_geo_channel
        # ---- Step 1: 语义通道 (标准跨模态 Q/K/V 投影, Xavier) ----
        self.q_sem = nn.Linear(hidden_dim, d, bias=False)
        self.k_sem = nn.Linear(hidden_dim, d, bias=False)
        self.v_sem = nn.Linear(hidden_dim, d, bias=False)

        if self.use_geo_channel:
            self.ana_dim = self.ANALYTIC_HEAD_DIM * h   # 32: 双齐次对偶 (8 头 × 4)
            self.res_dim = self.RESIDUAL_HEAD_DIM * h   # 16: 逐头残差 (8 头 × 2)
            self.aligned_dim = d + self.ana_dim + self.res_dim  # 192 = 144+32+16, Tile 对齐
            self.geo_dim = self.ana_dim + self.res_dim  # 48: 几何总维守恒 (32 解析 + 16 残差)
            self.geo_scale = d ** 0.25             # 144^(1/4): FA2 内精确还原几何势能标度
            if self.use_vacuum_state:
                # 真空基态阈值: tau_raw [H] 逐头静态可学习 (mlp_tau 已移除,
                # 无逐样本自适应缩放; GAP 上下文 ctx 仅供 v_global/A/b/L 内部使用)
                self.tau_raw = nn.Parameter(torch.zeros(h))

            ctx_dim = hidden_dim * 2
            hid = self.MLP_HIDDEN
            # ---- Step 2①: 极线方向 (全局骨架 + 局部微调) ----
            self.mlp_v_global = nn.Sequential(
                nn.Linear(ctx_dim, hid), nn.GELU(), nn.Linear(hid, 2))
            self.mlp_v_local = nn.Sequential(
                nn.Linear(hidden_dim, hid), nn.GELU(), nn.Linear(hid, 2))
            # ---- Step 2②: 视差 (多头分位数初始化) ----
            self.mlp_mu = nn.Sequential(
                nn.Linear(hidden_dim, hid), nn.GELU(), nn.Linear(hid, h))
            self.mu_max_raw = nn.Parameter(torch.zeros(h))
            # ---- Step 2④: 全局仿射 ----
            self.mlp_A = nn.Sequential(nn.Linear(ctx_dim, hid), nn.GELU(), nn.Linear(hid, 4))
            self.mlp_b = nn.Sequential(nn.Linear(ctx_dim, hid), nn.GELU(), nn.Linear(hid, 2))
            # ---- Step 2⑤: 容差矩阵 (逐头 Cholesky) ----
            self.mlp_L = nn.Sequential(nn.Linear(ctx_dim, hid), nn.GELU(), nn.Linear(hid, 3 * h))
            # ---- Step 3: 几何残差 ----
            self.mlp_q_res = nn.Sequential(
                nn.Linear(hidden_dim + 2, hid), nn.GELU(), nn.Linear(hid, self.res_dim))
            self.mlp_k_res = nn.Sequential(
                nn.Linear(hidden_dim + 2, hid), nn.GELU(), nn.Linear(hid, self.res_dim))
        else:
            self.aligned_dim = d                   # 纯语义 tile = 144
        # ---- Step 6: 残差输出 (零初始化 → 恒等冷启动) ----
        self.out_proj = nn.Linear(d, hidden_dim, bias=False)

        self._reset_parameters()

    # ---- 数值与坐标工具 ----

    @staticmethod
    def _eps_m(dtype: torch.dtype) -> float:
        """容差矩阵数值下界: 按浮点精度取最小正规格化数量级 (浮点物理下限, 非调参)。"""
        table = {torch.float32: 1e-7, torch.float16: 6e-5, torch.bfloat16: 1e-3}
        return table.get(dtype, 1e-7)

    @staticmethod
    def build_pair_coords(grid_hws: torch.Tensor, cu_seqlens: torch.Tensor) -> torch.Tensor:
        """逐块归一化 patch 中心坐标 [ΣN, 2] = (x, y) ∈ (0,1), 行主序.

        行主序 (y·W+x) 与 Rope2DPosEmb / patch_merger 展平约定一致。
        """
        device = grid_hws.device
        chunks = []
        for i in range(grid_hws.shape[0]):
            h_p, w_p = int(grid_hws[i, 0]), int(grid_hws[i, 1])
            xs = (torch.arange(w_p, device=device, dtype=torch.float32) + 0.5) / w_p
            ys = (torch.arange(h_p, device=device, dtype=torch.float32) + 0.5) / h_p
            gy, gx = torch.meshgrid(ys, xs, indexing='ij')
            chunks.append(torch.stack([gx.flatten(), gy.flatten()], dim=-1))
        return torch.cat(chunks, dim=0)

    @staticmethod
    def _segment_gather(x: torch.Tensor, cu_seqlens: torch.Tensor) -> torch.Tensor:
        """逐段全局平均池化 (GAP): [ΣN, D] → [B, D]."""
        n_pairs = len(cu_seqlens) - 1
        pooled = []
        for b in range(n_pairs):
            s, e = int(cu_seqlens[b]), int(cu_seqlens[b + 1])
            pooled.append(x[s:e].mean(dim=0))
        return torch.stack(pooled, dim=0)

    def _reset_parameters(self):
        """初始化汇总 (设计书 §六): 第一步退化为纯解析几何 + 恒等输出."""
        # 语义通道: Xavier
        for lin in (self.q_sem, self.k_sem, self.v_sem):
            nn.init.xavier_uniform_(lin.weight)
        if not self.use_geo_channel:
            # 消融模式: 语义通道 + 零初始化出口, 无几何子模块
            nn.init.zeros_(self.out_proj.weight)
            self.out_proj._fspatial_owned = True
            return
        # 极线: 全局骨架 Xavier (随机单位向量); 局部微调最后一层零 → δv = 0
        nn.init.xavier_uniform_(self.mlp_v_global[0].weight)
        nn.init.zeros_(self.mlp_v_global[0].bias)
        nn.init.xavier_uniform_(self.mlp_v_global[2].weight)
        nn.init.zeros_(self.mlp_v_global[2].bias)
        nn.init.xavier_uniform_(self.mlp_v_local[0].weight)
        nn.init.zeros_(self.mlp_v_local[0].bias)
        nn.init.zeros_(self.mlp_v_local[2].weight)
        nn.init.zeros_(self.mlp_v_local[2].bias)
        # 视差: 权重零 + 偏置按 8 个深度层分位数 (arctanh(linspace(-0.75,0.75,H)))
        nn.init.xavier_uniform_(self.mlp_mu[0].weight)
        nn.init.zeros_(self.mlp_mu[0].bias)
        nn.init.zeros_(self.mlp_mu[2].weight)
        quantiles = torch.linspace(-0.75, 0.75, self.disparity_heads)
        with torch.no_grad():
            self.mlp_mu[2].bias.copy_(torch.arctanh(quantiles))
        # μ_max: softplus(0) ≈ 0.693
        nn.init.zeros_(self.mu_max_raw)
        # 全局仿射: 最后一层零 → A = I₂, b = 0
        nn.init.xavier_uniform_(self.mlp_A[0].weight)
        nn.init.zeros_(self.mlp_A[0].bias)
        nn.init.zeros_(self.mlp_A[2].weight)
        nn.init.zeros_(self.mlp_A[2].bias)
        nn.init.xavier_uniform_(self.mlp_b[0].weight)
        nn.init.zeros_(self.mlp_b[0].bias)
        nn.init.zeros_(self.mlp_b[2].weight)
        nn.init.zeros_(self.mlp_b[2].bias)
        # 容差 (核验修正): 末层权重【全零】+ 偏置逐通道设置 →
        #   l11 = l22 = softplus(b₀)+ε_M = 1, l21 = 0 → M = I₂ 严格恒等
        #   (b₀ = softplus⁻¹(1−ε_M) = ln(e−1) ≈ 0.5413, ε_M 取 fp32 下界)
        nn.init.xavier_uniform_(self.mlp_L[0].weight)
        nn.init.zeros_(self.mlp_L[0].bias)
        nn.init.zeros_(self.mlp_L[2].weight)
        with torch.no_grad():
            b0 = float(torch.log(torch.expm1(torch.tensor(1.0 - self._eps_m(torch.float32)))))
            l_bias = torch.zeros(3 * self.disparity_heads)
            l_bias[0::3] = b0      # l11 通道
            l_bias[1::3] = 0.0     # l21 = 0 (严格)
            l_bias[2::3] = b0      # l22 通道
            self.mlp_L[2].bias.copy_(l_bias)
        # 残差: 最后一层 N(0, 0.01), 偏置零 → 训练第一步残差 ≈ 0 (纯解析)
        nn.init.xavier_uniform_(self.mlp_q_res[0].weight)
        nn.init.zeros_(self.mlp_q_res[0].bias)
        nn.init.normal_(self.mlp_q_res[2].weight, std=0.01)
        nn.init.zeros_(self.mlp_q_res[2].bias)
        nn.init.xavier_uniform_(self.mlp_k_res[0].weight)
        nn.init.zeros_(self.mlp_k_res[0].bias)
        nn.init.normal_(self.mlp_k_res[2].weight, std=0.01)
        nn.init.zeros_(self.mlp_k_res[2].bias)
        # 真空基态: tau_raw [H] 全零 → Logit_vac ≡ 0 (经典 1+Softmax 中性起点)
        # (mlp_tau 已移除 — 2026-09-27, 消融实验证明逐样本调制组件失效)
        if self.use_vacuum_state:
            nn.init.zeros_(self.tau_raw)
        # 出口: 零初始化 → delta = 0 (恒等映射, 不破坏预训练)
        nn.init.zeros_(self.out_proj.weight)

        # 标记直属子层 (容器级 _init_weights 整体重置后, 单独遍历跳过);
        # tau_raw 是原始 nn.Parameter, 不受容器 Linear/Norm 规则影响, 无需标记
        for m in (self.q_sem, self.k_sem, self.v_sem,
                  self.mlp_v_global[0], self.mlp_v_global[2],
                  self.mlp_v_local[0], self.mlp_v_local[2],
                  self.mlp_mu[0], self.mlp_mu[2],
                  self.mlp_A[0], self.mlp_A[2],
                  self.mlp_b[0], self.mlp_b[2],
                  self.mlp_L[0], self.mlp_L[2],
                  self.mlp_q_res[0], self.mlp_q_res[2],
                  self.mlp_k_res[0], self.mlp_k_res[2],
                  self.out_proj):
            m._fspatial_owned = True

    # ---- Step 2: 几何解析通道 ----

    def _geo_analytic(self, x_src, x_tgt, p_src, p_tir,
                      cu_seqlens_q, cu_seqlens_k):
        """构造 32 维双齐次解析对偶 (逐头深度假设) + 全局仿射/容差隐状态 (V3.1).

        Returns:
            q_ana [ΣNq, 4H], k_ana [ΣNk, 4H]  (fp32, 未乘 geo_scale)
        (GAP 上下文 ctx 仅供本函数内部 mlp_v_global/mlp_A/mlp_b/mlp_L 使用,
        不再向外传递 —— 2026-09-27 mlp_tau 移除后无外部消费方)
        """
        n_pairs = len(cu_seqlens_q) - 1
        H = self.disparity_heads

        # ① 极线方向 (全局骨架 + 局部微调)
        pooled_q = self._segment_gather(x_src, cu_seqlens_q)        # bf16 (锚定模型 dtype)
        pooled_k = self._segment_gather(x_tgt, cu_seqlens_k)
        ctx = torch.cat([pooled_q, pooled_k], dim=-1)               # [B, 2304] bf16
        v_global = F.normalize(self.mlp_v_global(ctx).float(), dim=-1)
        dv = torch.tanh(self.mlp_v_local(x_src).float())
        seg_q = torch.repeat_interleave(
            torch.arange(n_pairs, device=x_src.device),
            (cu_seqlens_q[1:] - cu_seqlens_q[:-1]).long())
        v_epi = F.normalize(v_global[seg_q] + dv, dim=-1, eps=1e-6)     # [ΣNq, 2]

        # ② 视差 (多头分位数)
        mu_max = F.softplus(self.mu_max_raw).float()                    # [H]
        mu = mu_max.unsqueeze(0) * torch.tanh(self.mlp_mu(x_src).float())  # [ΣNq, H]
        # ③ 视差校正 (逐头)
        p_tilde = p_src.unsqueeze(1) - mu.unsqueeze(-1) * v_epi.unsqueeze(1)  # [ΣNq, H, 2]

        # ④ 全局仿射 (有界缩放)
        eye2 = torch.eye(2, device=x_src.device, dtype=torch.float32)
        A = eye2.unsqueeze(0) + 0.2 * torch.tanh(
            self.mlp_A(ctx).float()).view(n_pairs, 2, 2)                # [B, 2, 2]
        b_shift = 0.1 * torch.tanh(self.mlp_b(ctx).float())             # [B, 2]

        # ⑤ 容差矩阵 (Cholesky + 浮点下界 ε_M)
        eps_m = self._eps_m(torch.float32)   # 坐标代数在 fp32 域执行
        L_raw = self.mlp_L(ctx).float().view(n_pairs, H, 3)             # [B, H, 3]
        l11 = F.softplus(L_raw[..., 0]) + eps_m
        l21 = L_raw[..., 1]
        l22 = F.softplus(L_raw[..., 2]) + eps_m
        a = l11 ** 2
        b = l11 * l21
        c = l21 ** 2 + l22 ** 2                                         # M = L·Lᵀ 的分量

        seg_k = torch.repeat_interleave(
            torch.arange(n_pairs, device=x_src.device),
            (cu_seqlens_k[1:] - cu_seqlens_k[:-1]).long())

        # ---- 批量解析构造 (向量化: 消除 pairs×heads 双重 Python 循环) ----
        # q 侧 4 维双齐次 (V3.1, 排列禁止对调): 每头 [M·p̃, 1, −0.5 p̃ᵀM p̃]。
        # e_self_q = −0.5(qx·p̃_x + qy·p̃_y) ≡ −0.5 p̃ᵀM p̃ (E3: 禁止写成 −0.5|p̃|²,
        # 那是 M=I 特例) —— 该项与 K 侧索引 3 的常数 1.0 配对, 代数消除行常数 E_self,
        # 使内积严格等于负定高斯势能 (真空基态能垒的全局平坦性依赖于此)。
        a_qh, b_qh, c_qh = a[seg_q], b[seg_q], c[seg_q]             # [ΣNq, H]
        qx = a_qh * p_tilde[..., 0] + b_qh * p_tilde[..., 1]        # 第一分量
        qy = b_qh * p_tilde[..., 0] + c_qh * p_tilde[..., 1]        # 第二分量
        e_self_q = -0.5 * (qx * p_tilde[..., 0] + qy * p_tilde[..., 1])
        q_ana = torch.stack([qx, qy, torch.ones_like(qx), e_self_q], dim=-1) \
            .reshape(x_src.shape[0], 4 * H)                          # 每头 [M·p̃, 1, E_self]

        # k 侧 4 维双齐次: p' = A·p_tir + b (逐元素展开, 算式与逐对 matmul 等价)
        # + 逐头能量衰减; 排列 [p'_x, p'_y, K_energy, 1.0] (索引 2 = K_energy)
        a_kh, b_kh, c_kh = a[seg_k], b[seg_k], c[seg_k]             # [ΣNk, H]
        A_tok, bs_k = A[seg_k], b_shift[seg_k]                      # [ΣNk, 2, 2] / [ΣNk, 2]
        px_ = A_tok[:, 0, 0] * p_tir[:, 0] + A_tok[:, 0, 1] * p_tir[:, 1] + bs_k[:, 0]
        py_ = A_tok[:, 1, 0] * p_tir[:, 0] + A_tok[:, 1, 1] * p_tir[:, 1] + bs_k[:, 1]
        ke_h = -0.5 * (a_kh * px_.unsqueeze(-1) ** 2
                       + 2.0 * b_kh * px_.unsqueeze(-1) * py_.unsqueeze(-1)
                       + c_kh * py_.unsqueeze(-1) ** 2)             # [ΣNk, H]
        k_ana = torch.stack([
            px_.unsqueeze(-1).expand(-1, H),                        # p'_x 逐对 (全头同值)
            py_.unsqueeze(-1).expand(-1, H),
            ke_h,
            torch.ones_like(ke_h),                                  # 常数 1.0 (与 Q 侧 E_self 配对)
        ], dim=-1).reshape(x_tgt.shape[0], 4 * H)
        return q_ana, k_ana

    # ---- 主前向 ----

    def forward(self, x_src, x_tgt, cu_seqlens_q, cu_seqlens_k,
                grid_hws_q, grid_hws_k, max_seqlen_q, max_seqlen_k):
        # 公理 2: 单模态自然退化守恒 —— tgt 缺失时交互项代数注销
        if x_tgt is None:
            return torch.zeros_like(x_src)

        d = self.bottleneck_dim
        dtype = x_src.dtype
        # Step 1: 语义通道
        q_sem = self.q_sem(x_src)
        k_sem = self.k_sem(x_tgt)
        v_sem = self.v_sem(x_tgt)

        # Step 0: int32 转换前置 (真空注入与 FA2 共用; shape 访问无 host 同步)
        cu_q_i32 = cu_seqlens_q.to(dtype=torch.int32, device=x_src.device).contiguous()
        cu_k_i32 = cu_seqlens_k.to(dtype=torch.int32, device=x_src.device).contiguous()
        B = cu_seqlens_k.shape[0] - 1

        # Step 2+3: 几何解析通道 (fp32 坐标代数) + 残差通道 (消融开关: 关 = 纯语义 144 维)
        if self.use_geo_channel:
            p_src = self.build_pair_coords(grid_hws_q, cu_seqlens_q).to(x_src.dtype).float()
            p_tir = self.build_pair_coords(grid_hws_k, cu_seqlens_k).to(x_src.dtype).float()
            q_ana, k_ana = self._geo_analytic(x_src, x_tgt, p_src, p_tir, cu_seqlens_q, cu_seqlens_k)
            q_res = self.mlp_q_res(torch.cat([x_src, p_src.to(x_src.dtype)], dim=-1)).float()
            k_res = self.mlp_k_res(torch.cat([x_tgt, p_tir.to(x_tgt.dtype)], dim=-1)).float()

            # Step 3.5 (use_geo_bias=False): 仅置零 K 侧几何段 —— 真实 token 的
            # 几何内积归零 (score 纯语义), 真空行由 Step 4.5 独立构造不受影响,
            # 其 logit 仍 = mean_h(tau_raw)。Q 侧禁止置零 (E-A11)。
            if not self.use_geo_bias:
                k_ana = torch.zeros_like(k_ana)
                k_res = torch.zeros_like(k_res)

            # Step 4: 拼接 + 尺度对齐 (192 = 144 语义 + 32 解析 + 16 残差, 零 padding)
            q_geo = torch.cat([q_ana, q_res.float()], dim=-1) * self.geo_scale   # [ΣNq, 48]
            k_geo = torch.cat([k_ana, k_res.float()], dim=-1) * self.geo_scale   # [ΣNk, 48]
            q_aug = torch.cat([q_sem, q_geo.to(dtype)], dim=-1).unsqueeze(1).contiguous()
            k_aug = torch.cat([k_sem, k_geo.to(dtype)], dim=-1).unsqueeze(1).contiguous()
            pad_v = x_tgt.new_zeros((x_tgt.shape[0], self.aligned_dim - d))      # 48 零
            v_aug = torch.cat([v_sem, pad_v], dim=-1).unsqueeze(1).contiguous()
        else:
            # 消融模式: 几何通道整体关闭 → tile = 纯语义 144 维 (真空基态同步关闭)
            q_aug = q_sem.unsqueeze(1).contiguous()
            k_aug = k_sem.unsqueeze(1).contiguous()
            v_aug = v_sem.unsqueeze(1).contiguous()

        # Step 4.5: 真空基态注入 (V3.1, 整数索引 packing, 零同步 + 标度闭环)
        if self.use_vacuum_state:
            curr_dim = q_aug.shape[-1]
            Nk = k_aug.shape[0]
            k_vac = torch.zeros(B, curr_dim, device=x_src.device, dtype=x_src.dtype)
            # 逐头静态可学习阈值 (2026-09-27: mlp_tau 逐样本调制已移除)
            # 标度严格补偿 (任务书 §3.5): Logit_vac = mean_h(tau_raw)
            # Q 侧索引 2 = geo_scale·1.0; tau_share 自带补偿因子 → 闭环后 ≡ mean_h(tau_raw)
            tau_share = (self.tau_raw * self.geo_scale / self.disparity_heads).to(dtype)  # [H]
            idx_tau = (self.bottleneck_dim
                       + torch.arange(self.disparity_heads, device=x_src.device)
                       * self.ANALYTIC_HEAD_DIM
                       + 2)  # 索引 2: K 侧 K_energy 位, 对应 Q 侧常数 1.0 (E5: 禁止注入索引 3)
            k_vac[:, idx_tau] = tau_share.unsqueeze(0).expand(B, -1)

            # 每段尾部追加 1 个真空 Token: cu_k_ext = cu_k + arange(B+1) (int32 守护, E10)
            shift = torch.arange(B + 1, device=cu_k_i32.device, dtype=torch.int32)
            cu_k_ext = cu_k_i32 + shift              # int32 + int32 = int32
            max_k_ext = int(max_seqlen_k) + 1
            vac_indices = (cu_k_ext[1:] - 1).long()  # [B] 每段末尾真空位 (GPU 张量, 无同步)
            total_k = Nk + B

            # 整数索引 packing (禁止布尔掩码索引 —— 内部走 aten::nonzero →
            # cudaStreamSynchronize + DtoH, 正是本算子禁止的 host-device 同步)
            is_vac = torch.zeros(total_k, dtype=torch.long, device=x_src.device)
            is_vac[vac_indices] = 1
            pos = torch.arange(total_k, device=x_src.device)
            cum = torch.cumsum(is_vac, 0)
            # 真空位 t → cat 内下标 Nk + t; 实 token 位 → K/V_aug 顺序映射
            src = torch.where(is_vac.bool(), (Nk - 1) + cum, pos - cum)
            cat_k = torch.cat([k_aug, k_vac.unsqueeze(1)], dim=0)
            cat_v = torch.cat([v_aug, torch.zeros_like(k_vac).unsqueeze(1)], dim=0)
            K_aug_packed = cat_k.index_select(0, src)
            V_aug_packed = cat_v.index_select(0, src)   # 真空 V 全零由尾块结构性保证 (E9)
        else:
            K_aug_packed = k_aug
            V_aug_packed = v_aug
            cu_k_ext = cu_k_i32
            max_k_ext = int(max_seqlen_k)

        # Step 5: FlashAttention (显式语义缩放 1/√144; 几何项经 geo_scale 精确还原;
        # 真空 Token 作为每段末位 Key 参与 Softmax, V=0 → 弃权质量不产出内容)
        if flash_attn_varlen_func is not None and x_src.is_cuda:
            out_aug = flash_attn_varlen_func(
                q=q_aug, k=K_aug_packed, v=V_aug_packed,
                cu_seqlens_q=cu_q_i32, cu_seqlens_k=cu_k_ext,
                max_seqlen_q=int(max_seqlen_q), max_seqlen_k=max_k_ext,
                dropout_p=0.0,
                softmax_scale=1.0 / math.sqrt(self.bottleneck_dim),  # 语义维度缩放
                causal=False,
            ).squeeze(1)
        else:
            out_aug = self._fallback_attention(
                q_aug.squeeze(1), K_aug_packed.squeeze(1), V_aug_packed.squeeze(1),
                cu_seqlens_q, cu_k_ext, math.sqrt(self.bottleneck_dim))

        # Step 6: 残差输出 (W_proj 零初始化 → 第一步 delta = 0, 恒等映射)
        out = out_aug[..., :d]
        delta = self.out_proj(out)
        return x_src + delta

    @staticmethod
    def _fallback_attention(q, k, v, cu_seqlens_q, cu_seqlens_k, scale_d):
        """CPU 调试专用的数学等价慢速实现 (Q/K 侧配对独立)"""
        outs = []
        n_blocks = len(cu_seqlens_q) - 1
        for i in range(n_blocks):
            qs, qe = int(cu_seqlens_q[i]), int(cu_seqlens_q[i + 1])
            ks, ke = int(cu_seqlens_k[i]), int(cu_seqlens_k[i + 1])
            q_b, k_b, v_b = q[qs:qe], k[ks:ke], v[ks:ke]
            logits = torch.matmul(q_b, k_b.transpose(0, 1)) / scale_d
            weights = F.softmax(logits.float(), dim=-1).to(q.dtype)
            outs.append(torch.matmul(weights, v_b))
        return torch.cat(outs, dim=0)


def migrate_tau_state_dict(state_dict: dict, disparity_heads: int = 8) -> dict:
    """旧检查点 tau_raw 迁移 (V3.1 阶段 C, T-R4): 标量 → [H] 逐头 (expand 复制).

    在 load_state_dict 前调用。
    2026-09-27 更新: mlp_tau 组件已从 StereoGeoAlignment 彻底移除 —— 旧检查点
    中所有 mlp_tau.* 权重键在此过滤丢弃 (不再有对应模块, 保留会触发 unexpected keys);
    tau_raw 语义由"基础阈值 × 逐样本缩放"退化为"静态逐头阈值", 旧 ckpt 的
    tau_raw 数值直接沿用 (tau_scale 历史作用不可逆, 属预期近似)。
    """
    out = {}
    dropped = 0
    for k, v in state_dict.items():
        if "mlp_tau" in k:
            dropped += 1
            continue
        if k.endswith("tau_raw") and v.numel() == 1:
            v = v.expand(disparity_heads).clone()
        out[k] = v
    return out


def _apply_rope_input_validation(x, freqs_cis):
    assert x.ndim == freqs_cis.ndim + 1, (x.shape, freqs_cis.shape)
    assert x.shape[:-2] == freqs_cis.shape[:-1], (x.shape, freqs_cis.shape)
    assert x.shape[-1] == 2 * freqs_cis.shape[-1], (x.shape, freqs_cis.shape)
    assert freqs_cis.dtype == torch.complex64, freqs_cis.dtype


def apply_rope(
    xq: torch.Tensor, xk: torch.Tensor, freqs_cis: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Args: (The leading dimensions of all inputs should be the same)
        xq: query, tensor of shape (..., num_heads, head_dim)
        xk: key, tensor of shape (..., num_heads, head_dim)
        freqs_cis: tensor of shape (..., head_dim/2), dtype=torch.complex64. It contains the precomputed cis(freqs) for each position in the 2D grid.
    Returns:
        xq_out, xk_out: tensors of shape (..., num_heads, head_dim)
    """
    _apply_rope_input_validation(xq, freqs_cis)
    _apply_rope_input_validation(xk, freqs_cis)

    freqs_cis = freqs_cis.unsqueeze(-2)  # ..., 1, head_dim/2
    # ..., num_heads, head_dim/2
    xq_ = torch.view_as_complex(xq.float().view(*xq.shape[:-1], -1, 2))
    xk_ = torch.view_as_complex(xk.float().view(*xq.shape[:-1], -1, 2))
    xq_out = torch.view_as_real(xq_ * freqs_cis).flatten(-2)  # ..., num_heads, head_dim
    xk_out = torch.view_as_real(xk_ * freqs_cis).flatten(-2)  # ..., num_heads, head_dim
    return xq_out.type_as(xq), xk_out.type_as(xk)


class Learnable2DInterpPosEmb(nn.Module):
    def __init__(
        self, height: int, width: int, dim: int, interpolation_mode: str = "bicubic"
    ) -> None:
        super().__init__()
        self.height = height
        self.width = width
        self.interpolation_mode = interpolation_mode
        self.weight = nn.Parameter(torch.empty(height, width, dim))
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.normal_(self.weight)

    def forward(self, x: torch.Tensor, grid_hws: torch.Tensor) -> torch.Tensor:
        pos_embs = []
        for shape in grid_hws.tolist():
            if shape == self.weight.shape[:-1]:
                pos_embs.append(self.weight.flatten(end_dim=1))
            else:
                pos_embs.append(
                    F.interpolate(
                        self.weight.permute((2, 0, 1)).unsqueeze(0),
                        size=shape,
                        mode=self.interpolation_mode,
                    )
                    .squeeze(0)
                    .permute((1, 2, 0))
                    .flatten(end_dim=1)
                )
        out = x + torch.cat(pos_embs)
        return out


class MoonVisionPatchEmbed(nn.Module):

    def __init__(
        self,
        out_dim: int,
        in_dim: int = 3,
        patch_size: Union[int, Tuple[int, int]] = (14, 14),
        pos_emb_height: int = 14,
        pos_emb_width: int = 14,
    ):
        super().__init__()
        assert isinstance(
            patch_size, (int, Sequence)
        ), f"Invalid patch_size type: {type(patch_size)}"
        if isinstance(patch_size, int):
            patch_size = (patch_size, patch_size)
        assert (
            len(patch_size) == 2
        ), f"Expected patch_size to be a tuple of 2, got {patch_size}"
        self.patch_size = patch_size

        self.proj = nn.Conv2d(
            in_dim, out_dim, kernel_size=patch_size, stride=patch_size
        )

        self.pos_emb = Learnable2DInterpPosEmb(
            height=pos_emb_height, width=pos_emb_width, dim=out_dim
        )

    def forward(self, x: torch.Tensor, grid_hws: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x (L, Channels): input tensor
            grid_hws (N, 2): grid height and width

        Returns:
            (L, Cout) tensor
        """
        x = self.proj(x).view(x.size(0), -1)
        # apply positional embedding
        x = self.pos_emb(x, grid_hws)
        return x


class Rope2DPosEmb(nn.Module):
    """2D rotary position embedding with multi-resolution support.

    This class is intended to be used in the following way:
    1. Before training, create an instance of Rope2DPosEmb. This instance will hold the precomputed cis.
    2. Before each forward pass, call `get_freqs_cis_by_*` to get the `freqs_cis` tensor for this iteration.
    3. During the forward pass, pass the `freqs_cis` tensor to each attention layer, and call `apply` just before each attention operation.
        The rope is shared across all attention layers and all heads.

    Refs:
    - RoFormer: https://arxiv.org/abs/2104.09864
    - VisionLLaMA: https://arxiv.org/abs/2403.00522
    - https://github.com/Meituan-AutoML/VisionLLaMA/blob/main/dit/models.py

    Args:
        dim (int): usually the multi-head attention dimension, should be divisible by 4 (TODO: relax this constraint if needed)
        max_height (int): the maximum height of the 2D grid
        max_width (int): the maximum width of the 2D grid
        theta_base (float): the base of the theta
        device (str): the device to store the precomputed cis
    """

    def __init__(self, dim: int, max_height: int, max_width: int, theta_base=10000):
        super().__init__()
        self.dim = dim
        assert self.dim % 4 == 0, "dim must be divisible by 4"
        self.max_height = max_height
        self.max_width = max_width
        self.theta_base = theta_base

        self.freqs_cis = None

    def extra_repr(self):
        return f"dim={self.dim}, max_height={self.max_height}, max_width={self.max_width}, theta_base={self.theta_base}"

    def _precompute_freqs_cis(self, device: torch.device) -> torch.Tensor:
        """Calculate the cis(freqs) for each position in the 2D grid.

        Return: complex tensor of shape (max_height, max_width, dim//2) and value:
            height axis: ret[h, w, 2*i] = cis(h * theta_base**(-4*i/dim))
            weight axis: ret[h, w, 2*i+1] = cis(w * theta_base**(-4*i/dim))   with (i in [0, dim//4))
            note: `cis` is a mathematical notation defined by cis x = cos x + i sin x,
        """
        N = self.max_height * self.max_width
        flat_pos = torch.arange(0, N).float().to(device)
        x_pos = flat_pos % self.max_width
        y_pos = flat_pos // self.max_width
        dim_range = (
            torch.arange(0, self.dim, 4)[: (self.dim // 4)].float().to(device)
        )  # C/4
        freqs = 1.0 / (self.theta_base ** (dim_range / self.dim))
        x_freqs = torch.outer(x_pos, freqs).float()  # N, C/4
        y_freqs = torch.outer(y_pos, freqs).float()  # N, C/4
        x_cis = torch.polar(torch.ones_like(x_freqs), x_freqs)  # N, C/4
        y_cis = torch.polar(torch.ones_like(y_freqs), y_freqs)  # N, C/4
        # N, C/4, 2
        freqs_cis = torch.cat(
            [x_cis.unsqueeze(dim=-1), y_cis.unsqueeze(dim=-1)], dim=-1
        )
        # max_height, max_width, C/2
        freqs_cis = freqs_cis.reshape(self.max_height, self.max_width, -1)
        return freqs_cis

    def get_freqs_cis(self, grid_hws: torch.Tensor) -> torch.Tensor:
        """
        Args:
            grid_hws (torch.Tensor): grid height and width

        Returns:
            freqs_cis: tensor of shape (sum(t * height * width), dim//2)
        """
        # 注意: freqs_cis 首次前向后永久缓存, 不随模型 .to(device) 迁移;
        # 先在设备 A 前向再迁移设备会失配 (现有入口均先搬设备后前向)
        if self.freqs_cis is None:
            self.freqs_cis = self._precompute_freqs_cis(grid_hws.device)

        shapes = grid_hws.tolist()
        assert all(
            1 <= h <= self.max_height and 1 <= w <= self.max_width for h, w in shapes
        ), (
            shapes,
            self.max_height,
            self.max_width,
        )
        freqs_cis = torch.cat(
            [self.freqs_cis[:h, :w].reshape(-1, self.dim // 2) for h, w in shapes],
            dim=0,
        )
        return freqs_cis


class MLP2(nn.Module):
    """
    Args:
        dims: [in_dim, hidden_dim, out_dim]
        bias: whether to use bias in linear layer.
    """

    def __init__(self, dims: list[int], activation, bias=True):
        super().__init__()
        assert len(dims) == 3
        self.fc0 = nn.Linear(dims[0], dims[1], bias=bias)
        self.fc1 = nn.Linear(dims[1], dims[2], bias=bias)
        self.activation = activation
        for m in [self.fc0, self.fc1]:
            nn.init.trunc_normal_(m.weight, std=math.sqrt(2 / m.in_features))
            if m.bias is not None:
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc0(x)
        x = self.activation(x)
        return self.fc1(x)


class MoonVitEncoderLayer(nn.Module):

    def __init__(
        self,
        num_heads: int,
        hidden_dim: int,
        mlp_dim: int,
        *,
        attn_implementation: str = "eager",
        activation=F.gelu,
        attn_bias: bool = False,
    ):
        super().__init__()
        self.num_heads = num_heads
        self.hidden_dim = hidden_dim
        self.hidden_size_per_attention_head = self.hidden_dim // self.num_heads
        self.attn_implementation = attn_implementation

        self.norm0 = nn.LayerNorm(hidden_dim)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.mlp = MLP2([hidden_dim, mlp_dim, hidden_dim], activation)
        self.wqkv = nn.Linear(hidden_dim, hidden_dim * 3, bias=attn_bias)
        self.wo = nn.Linear(hidden_dim, hidden_dim, bias=attn_bias)

    def attention_qkvpacked(
        self,
        x: torch.Tensor,
        cu_seqlens: torch.Tensor,
        rope_freqs_cis: Optional[torch.Tensor] = None,
    ):
        """
        Args:
            x (torch.Tensor): (batch_size, seqlen, hidden_dim)
            cu_seqlens (torch.Tensor):
        """
        xqkv = self.wqkv(x)

        qkv_shape = xqkv.size()[:-1] + (
            3,
            self.num_heads,
            self.hidden_size_per_attention_head,
        )
        # xqkv: (batch_size, seqlen, 3, nheads, headdim)
        xqkv = xqkv.view(*qkv_shape)
        xq, xk, xv = torch.unbind(xqkv, dim=-3)

        xq, xk = apply_rope(xq, xk, rope_freqs_cis)

        attn_func = VL_VISION_ATTENTION_FUNCTIONS[self.attn_implementation]
        attn_out = attn_func(
            xq, xk, xv, q_cu_seqlens=cu_seqlens, k_cu_seqlens=cu_seqlens
        )

        attn_out = self.wo(attn_out)
        return attn_out

    def forward(
        self,
        hidden_states: torch.Tensor,
        cu_seqlens: torch.Tensor,
        rope_freqs_cis: Union[torch.Tensor, None] = None,
    ) -> torch.Tensor:
        """
        Args:
            hidden_states: non-packed (B, N, D) or packed (L, D). if non-packed, seqlens should be None, if packed, seqlens should be set

        Returns:
            output: same shape of input, non-packed (B, N, D) for non-packed input, (L, D) for packed input
        """
        residual = hidden_states
        hidden_states = self.norm0(hidden_states)
        attn_out = self.attention_qkvpacked(
            hidden_states, cu_seqlens, rope_freqs_cis=rope_freqs_cis
        )
        hidden_states = residual + attn_out

        residual = hidden_states
        hidden_states = self.mlp(self.norm1(hidden_states))
        hidden_states = residual + hidden_states
        return hidden_states


class MoonVitEncoder(nn.Module):

    def __init__(
        self,
        hidden_dim: int,
        num_layers: int,
        block_cfg: dict,
        spatial_alignment: Optional[dict] = None,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim

        self.rope_2d = Rope2DPosEmb(
            block_cfg["hidden_dim"] // block_cfg["num_heads"], 512, 512
        )
        self.blocks = nn.ModuleList(
            [MoonVitEncoderLayer(**block_cfg) for _ in range(num_layers)]
        )
        self.final_layernorm = nn.LayerNorm(hidden_dim)
        self.gradient_checkpointing = True

        # 几何偏置算子 (StereoGeoAlignment): 由 config 键 spatial_alignment 控制,
        # 缺省关闭; 每层独立实例, 无跨层共享;
        # apply_layers 控制注入层位 (默认 "all"; 范围串 / 显式列表 / "final" 可选)
        self.spatial_aligns = None
        self._inject_after = None
        if isinstance(spatial_alignment, dict) and spatial_alignment.get("enable", False):
            self.enable_spatial_alignment(
                bottleneck_dim=spatial_alignment.get("bottleneck_dim", 144),
                apply_layers=spatial_alignment.get("apply_layers", "all"),
                disparity_heads=spatial_alignment.get("disparity_heads", 8),
                use_geo_channel=spatial_alignment.get("use_geo_channel", True),
                use_vacuum_state=spatial_alignment.get("use_vacuum_state", True),
                use_geo_bias=spatial_alignment.get("use_geo_bias", True),
            )

    def enable_spatial_alignment(self, bottleneck_dim: int = 144, apply_layers="all",
                                 disparity_heads: int = 8, use_geo_channel: bool = True,
                                 use_vacuum_state: bool = True, use_geo_bias: bool = True):
        """启用几何偏置算子 (Stereo-Geo Adapter V3.1, 每层完全独立, 无共享 bank).

        apply_layers 语义:
          - "all" (V3.1 默认): 全部层注入 (每层 Block 输出后各一次);
          - "a-b" 范围串: 在 0-based Block [a-1, b-1] 输出后各注入一次
            (示例 "6-26" = 1-based Block 6~26 输出后, 21 层, 末层留空);
          - list/tuple[int]: 显式 0-based 层位; 负数 k = 倒数第 |k| 层输出后;
          - "final": 仅尾部调用 (旧行为兼容)。
        use_geo_channel: 消融开关 — False 时各层算子退化为纯语义 144 维跨模态
        注意力 (几何子模块与真空基态均不创建); True (默认) = 完整 192 维几何偏置
        + 真空基态 (V3.1, 取代 v2.x 供体侧 saliency gate)。
        每层持一个独立的 StereoGeoAlignment (公理: 每层独立, 无跨层共享)。
        """
        self._inject_after = self._resolve_apply_layers(apply_layers)
        self.apply_layers = apply_layers
        # "final" 模式 _inject_after 为空 → 尾部单次调用仍需 1 个 adapter
        # (forward 尾部以 layer_slot=0 取 spatial_aligns[0]; 空 ModuleList 会 IndexError)
        n_slots = len(self._inject_after) if self._inject_after else 1
        self.spatial_aligns = nn.ModuleList([
            StereoGeoAlignment(hidden_dim=self.hidden_dim,
                               bottleneck_dim=bottleneck_dim,
                               disparity_heads=disparity_heads,
                               use_geo_channel=use_geo_channel,
                               use_vacuum_state=use_vacuum_state,
                               use_geo_bias=use_geo_bias)
            for _ in range(n_slots)
        ]).to(device=self.final_layernorm.weight.device,
              dtype=self.final_layernorm.weight.dtype)

    def _resolve_apply_layers(self, apply_layers) -> list:
        """将 apply_layers 规范化为 0-based 正索引集合; "final" 返回空列表 (尾部调用)。

        返回 None 表示 config 未启用 (spatial_align=None), 不参与注入。
        """
        num_layers = len(self.blocks)
        if apply_layers == "final":
            return []
        if apply_layers == "all":
            # 全部层注入: 每层 Block 输出后各注入一次 (含末层; 无尾部单独调用)
            return list(range(num_layers))
        if isinstance(apply_layers, str):
            # 范围语法 (如 "6-26"): 1-based 层号, Block 第 6~26 层
            # 输出后逐层注入 → 0-based 索引 [a-1, b-1] (末层 27 留空)
            m = re.fullmatch(r"(\d+)\s*-\s*(\d+)", apply_layers.strip())
            if m:
                apply_layers = list(range(int(m.group(1)) - 1, int(m.group(2))))
            else:
                # 逗号分隔字符串形式 ("-4,-3,-2"), 来自 CLI 参数
                apply_layers = [int(s) for s in apply_layers.split(",") if s.strip()]
        if not isinstance(apply_layers, (list, tuple)):
            apply_layers = [apply_layers]
        idxs = []
        for a in apply_layers:
            i = a if a >= 0 else num_layers + a
            if not (0 <= i < num_layers):
                raise ValueError(
                    f"apply_layers 索引越界: {a} (num_layers={num_layers})")
            idxs.append(i)
        return sorted(set(idxs))

    def _build_spatial_pairs(self, num_blocks: int, image_flags) -> tuple:
        """由 image_flags (每个 packed 样本的图像数) 推导 (RGB, TIR) 图像块配对。

        Returns:
            (src_block_ids, tgt_block_ids): 两个 list[int], 逐对一一对应。
            未配对/单模态样本(flags != 2)不参与交互 (公理 2)。
            image_flags 为 None 时的推理启发式: 块数恰为 2 (batch=1 双图) 时视为单对。
            flags 全 0 (纯文本 batch) 不产生配对 → 该 step 全部 adapter 无前向/无梯度
            (属预期; 此时解耦 weight decay 仍会衰减其参数, 混入纯文本数据需留意)。
        """
        if image_flags is None:
            if num_blocks == 2:
                return [0], [1]
            return [], []

        if isinstance(image_flags, torch.Tensor):
            counts = image_flags.reshape(-1).tolist()
        else:
            counts = [int(c) for c in image_flags]

        src_ids, tgt_ids = [], []
        block = 0
        for count in counts:
            count = int(count)
            if block + count > num_blocks:
                break  # 配对信息与实际块数不一致时放弃交互, 保持回退安全
            if count == 2:
                src_ids.append(block)
                tgt_ids.append(block + 1)
            # count == 0 的旧式占位样本与单模态样本 (count <= 1) 均不配对;
            # 与 forward 中 vit_embeds 过滤逻辑保持一致的推进量
            block += max(count, 1)
        return src_ids, tgt_ids

    def _apply_spatial_alignment(
        self,
        hidden_states: torch.Tensor,
        grid_hws: torch.Tensor,
        cu_seqlens: torch.Tensor,
        image_flags,
        layer_slot: int = None,
    ) -> torch.Tensor:
        """单向 RGB←TIR 几何偏置: RGB 块 token 作为 src 对相邻 TIR 块做一次
        立体几何交叉注意力 (语义 + 24 维多深度解析 + 残差), 出口 W_proj 零初始化
        残差写回 (x_src + delta) 后散射覆盖 src 行; TIR 行与未配对行逐位不变
        (公理 2 单模态退化守恒, TIR 由 ViT 出口统一销毁)。"""
        num_blocks = grid_hws.shape[0]
        # 使用 encoder forward 预计算的 CPU 拷贝 (免逐层 GPU→CPU 同步)
        cu_list = self._cu_cpu_list if hasattr(self, '_cu_cpu_list') else \
            (cu_seqlens.tolist() if isinstance(cu_seqlens, torch.Tensor) else list(cu_seqlens))

        src_ids, tgt_ids = self._build_spatial_pairs(num_blocks, image_flags)
        if not src_ids:
            return hidden_states

        device = hidden_states.device
        cu_seqlens_q = [0]
        cu_seqlens_k = [0]
        src_index, tgt_index = [], []
        for src_id, tgt_id in zip(src_ids, tgt_ids):
            qs, qe = cu_list[src_id], cu_list[src_id + 1]
            ks, ke = cu_list[tgt_id], cu_list[tgt_id + 1]
            src_index.append(torch.arange(qs, qe, device=device, dtype=torch.long))
            tgt_index.append(torch.arange(ks, ke, device=device, dtype=torch.long))
            cu_seqlens_q.append(cu_seqlens_q[-1] + (qe - qs))
            cu_seqlens_k.append(cu_seqlens_k[-1] + (ke - ks))

        src_index = torch.cat(src_index)
        tgt_index = torch.cat(tgt_index)

        # FA2 对底层指针有严格连续性要求, 跨块抽取必须显式保证连续
        x_src = hidden_states.index_select(0, src_index).contiguous()
        x_tgt = hidden_states.index_select(0, tgt_index).contiguous()

        op = self.spatial_aligns[layer_slot] if layer_slot is not None else self.spatial_aligns[0]
        delta = op(
            x_src=x_src,
            x_tgt=x_tgt,
            cu_seqlens_q=torch.tensor(cu_seqlens_q, dtype=torch.int32, device=device),
            cu_seqlens_k=torch.tensor(cu_seqlens_k, dtype=torch.int32, device=device),
            grid_hws_q=grid_hws[src_ids],
            grid_hws_k=grid_hws[tgt_ids],
            max_seqlen_q=max(cu_list[b + 1] - cu_list[b] for b in src_ids),
            max_seqlen_k=max(cu_list[b + 1] - cu_list[b] for b in tgt_ids),
        )

        # 安全规范: 禁止 hidden_states[src] += delta 的切片原位累加
        # (会破坏计算图, 在梯度检查点下触发 inplace modification 报错);
        # 算子出口返回仿射调制后的完整 src 特征 (x_src + delta),
        # 以 clone 散射覆盖, 未配对行保持原值, 计算图纯净
        out_full = hidden_states.clone()
        out_full.index_copy_(0, src_index, delta)
        return out_full

    def forward(
        self, hidden_states: torch.Tensor, grid_hws: torch.Tensor, image_flags=None
    ) -> torch.Tensor:
        rope_freqs_cis = self.rope_2d.get_freqs_cis(grid_hws=grid_hws)

        lengths = torch.cat(
            (
                torch.zeros(1, device=hidden_states.device, dtype=grid_hws.dtype),
                grid_hws[:, 0] * grid_hws[:, 1],
            )
        )
        cu_seqlens = lengths.cumsum(dim=0, dtype=torch.int32)
        # 缓存 CPU 拷贝: 27 个 adapter 的 _apply_spatial_alignment 共享同一 cu_seqlens,
        # 逐层 .tolist() 会产生 27 次 GPU→CPU 同步 → 提前一次转 CPU 后全层复用
        self._cu_cpu_list = cu_seqlens.tolist()

        # 维度四 (深度缓冲): 在指定 block 输出后注入, 后续 block 充当非线性缓冲池;
        # _inject_after 为 0-based 层索引集合, 空集 = 仅 final_layernorm 前调用 (旧行为)
        inject_after = self._inject_after if self._inject_after is not None else []
        slot = 0
        for i, block in enumerate(self.blocks):
            if self.gradient_checkpointing and self.training:
                hidden_states = torch.utils.checkpoint.checkpoint(
                    block,
                    hidden_states,
                    cu_seqlens,
                    rope_freqs_cis,
                    use_reentrant=False,
                )
            else:
                hidden_states = block(
                    hidden_states, cu_seqlens, rope_freqs_cis=rope_freqs_cis
                )
            if i in inject_after and self.spatial_aligns is not None:
                hidden_states = self._apply_spatial_alignment(
                    hidden_states, grid_hws, cu_seqlens, image_flags, layer_slot=slot
                )
                slot += 1

        if self.spatial_aligns is not None and not inject_after:
            hidden_states = self._apply_spatial_alignment(
                hidden_states, grid_hws, cu_seqlens, image_flags, layer_slot=0
            )

        hidden_states = self.final_layernorm(hidden_states)

        return hidden_states


def single_stream_block_plan(num_blocks: int, image_flags):
    """路线 B (双进单出) 的图像块规划 —— ViT 出口修剪与下游块消费共享的唯一事实源。

    规则 (与 image_flags 的语义逐一对齐):
      flag == 2 : RGB/TIR 配对样本 → 出口只交付第 1 块 (RGB, 已融合 TIR 能量),
                  消费 1 块, 块游标推进 2 (TIR 已被销毁);
      flag == 0 : 无图 dummy 块 → 保留占位但下游消费 0 块, 推进 1;
      其他      : Route A 语义, 交付/消费/推进均为 flag_val。
      image_flags 为 None (推理): 沿用 _build_spatial_pairs 的 "块数恰为 2 即单对"
                  启发式 → 交付第 1 块; 其余布局全量交付。

    Returns:
        (keep_block_indices, consume_counts, advance_counts)
    """
    if image_flags is None:
        if num_blocks == 2:
            return [0], [1], [1]
        return list(range(num_blocks)), [1] * num_blocks, [1] * num_blocks
    keep, consume, advance = [], [], []
    i = 0
    for flag in image_flags:
        if i >= num_blocks:
            break  # 与 _build_spatial_pairs 的保护一致: 配对信息不一致时放弃规划
        c = int(flag)
        if c == 2:
            keep.append(i)
            consume.append(1)
            advance.append(2)
        elif c == 0:
            keep.append(i)
            consume.append(0)
            advance.append(1)
        else:
            n = min(c, num_blocks - i)
            keep.extend(range(i, i + n))
            consume.append(n)
            advance.append(n)
        i += advance[-1]
    return keep, consume, advance


def patch_merger(
    x: torch.Tensor,
    grid_hws: torch.Tensor,
    merge_kernel_size: list[int, int] = (2, 2),
) -> List[torch.Tensor]:
    d_model = x.size(-1)

    outputs = []
    pre_sum = 0
    for x_shape in grid_hws.tolist():
        height, width = x_shape[0], x_shape[1]
        # Get the current sequence
        seq = x[pre_sum : pre_sum + height * width]
        # Reshape along self.merge_kernel_size and concat to the last dimension
        kernel_height, kernel_width = merge_kernel_size
        new_height, new_width = height // kernel_height, width // kernel_width
        reshaped_seq = seq.view(
            new_height, kernel_height, new_width, kernel_width, d_model
        )
        reshaped_seq = reshaped_seq.permute(0, 2, 1, 3, 4).contiguous()
        padded_seq = reshaped_seq.view(
            new_height * new_width, -1
        )
        outputs.append(padded_seq)
        pre_sum += height * width

    return outputs


# ==================== DualVision 出口融合 (双进单出 v2) ====================
# 移植自 DualVision-main/core/llava/model/multimodal_encoder/
# {local_xattn.py, fusion_encoder.py} (DualVision, RGB+TIR 双进 / 单流交付):
# 在出口特征 (final_layernorm 之后, patch_merger 之前) 上, 以 RGB patch token 为 Q、
# TIR patch token 为 K/V 做 n_blocks 级串联局部交叉注意力 (窗口半径逐块递增),
# TIR 能量被吸收进 RGB 行后, 仍由 _drop_tir_streams 统一销毁 TIR 块 ——
# 下游交付布局与 Route B 完全一致, 消费游标/processor/eval 零改动。
# 与原版的三处适配:
#   1. MoonViT packed 序列无 CLS → 纯 patch 网格窗口掩码 (原版含 CLS↔all 两行);
#   2. grid 尺寸动态可变且 RGB/TIR 网格可不同 → 掩码按 (Hq,Wq,Hk,Wk,r) 动态构建
#      缓存 (沿用原版中心对齐映射公式, 支持 Hq≠Hk), 不做固定尺寸 buffer;
#   3. packed 多对样本逐对循环 (batch=1/对), 配对推导复用 _build_spatial_pairs。
class ExitFusionFeedForward(nn.Module):
    """DualVision FFN: gated=True 时 SwiGLU (fc_in 出 2*inner 拆 gate/value),
    否则 GELU MLP; Linear 用 xavier_uniform + 零 bias。
    标记 _fspatial_owned 复用 _init_weights 的容器直属子 Linear 跳过通道。"""

    def __init__(self, dim: int, mult: float = 4.0, dropout: float = 0.0,
                 gated: bool = True):
        super().__init__()
        self.gated = gated
        inner = int(mult * dim)
        self.drop = nn.Dropout(dropout)

        if gated:
            self.fc_in = nn.Linear(dim, 2 * inner)  # gate/value
            self.fc_out = nn.Linear(inner, dim)
        else:
            self.fc_in = nn.Linear(dim, inner)
            self.fc_out = nn.Linear(inner, dim)

        for m in (self.fc_in, self.fc_out):
            m._fspatial_owned = True  # 复用 F_spatial 的容器子 Linear 跳过标记
        nn.init.xavier_uniform_(self.fc_in.weight)
        nn.init.zeros_(self.fc_in.bias)
        nn.init.xavier_uniform_(self.fc_out.weight)
        nn.init.zeros_(self.fc_out.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.gated:
            u, v = torch.chunk(self.fc_in(x), 2, dim=-1)
            x = F.silu(u) * v
            x = self.drop(x)
            return self.fc_out(x)
        x = F.gelu(self.fc_in(x))
        x = self.drop(x)
        return self.fc_out(x)


class ExitGeoBias(nn.Module):
    """出口融合的几何偏置通道 (口径一): 复用 StereoGeoAlignment 的解析几何全套件
    (双齐次 4 维解析 + 逐头视差 + 全局仿射配准 + Cholesky 容差 + 残差通道),
    但输出形态改为【加性 logit 偏置 [H_geo, Nq, Nk] (fp32)】, 由调用方并入 SDPA
    attn_mask —— 单对 (一次一个 RGB/TIR 配对块) 设计, 每次 forward 跑一次。

    与 ViT 算子 (FA2 varlen, 192 维 Tile) 的差别: FA2 不接受外部稠密偏置, 当时
    靠 Tile 拼接承载几何; SDPA 路线直接用 attn_mask 加性偏置, 无需 Tile。
    全局仿射 p' = A·p_tir + b 即内置配准头 —— 原版 DualVision 的像素对齐假设
    (D7) 由此变为可学习的校正。坐标代数全部 fp32 (与算子同规)。"""

    ANALYTIC_HEAD_DIM = 4      # [M·p̃_x, M·p̃_y, 1.0, −0.5 p̃ᵀM p̃] ↔ [p'_x, p'_y, K_energy, 1.0]
    RESIDUAL_HEAD_DIM = 2      # 逐头残差维
    MLP_HIDDEN = 288

    @staticmethod
    def _eps_m(dtype: torch.dtype) -> float:
        return {torch.float32: 1e-7, torch.float16: 6e-5,
                torch.bfloat16: 1e-3}.get(dtype, 1e-7)

    def __init__(self, hidden_dim: int, disparity_heads: int = 8):
        super().__init__()
        h = int(disparity_heads)
        self.hidden_dim = hidden_dim
        self.disparity_heads = h
        self.res_dim = self.RESIDUAL_HEAD_DIM * h
        hid = self.MLP_HIDDEN
        ctx_dim = hidden_dim * 2
        # 极线方向 (全局骨架 + 局部微调) / 多头视差 / 全局仿射 / 容差 / 残差
        self.mlp_v_global = nn.Sequential(
            nn.Linear(ctx_dim, hid), nn.GELU(), nn.Linear(hid, 2))
        self.mlp_v_local = nn.Sequential(
            nn.Linear(hidden_dim, hid), nn.GELU(), nn.Linear(hid, 2))
        self.mlp_mu = nn.Sequential(
            nn.Linear(hidden_dim, hid), nn.GELU(), nn.Linear(hid, h))
        self.mu_max_raw = nn.Parameter(torch.zeros(h))
        self.mlp_A = nn.Sequential(nn.Linear(ctx_dim, hid), nn.GELU(), nn.Linear(hid, 4))
        self.mlp_b = nn.Sequential(nn.Linear(ctx_dim, hid), nn.GELU(), nn.Linear(hid, 2))
        self.mlp_L = nn.Sequential(nn.Linear(ctx_dim, hid), nn.GELU(), nn.Linear(hid, 3 * h))
        self.mlp_q_res = nn.Sequential(
            nn.Linear(hidden_dim + 2, hid), nn.GELU(), nn.Linear(hid, self.res_dim))
        self.mlp_k_res = nn.Sequential(
            nn.Linear(hidden_dim + 2, hid), nn.GELU(), nn.Linear(hid, self.res_dim))
        self._reset_parameters()

    def _reset_parameters(self):
        """与 StereoGeoAlignment 逐位同款 (设计书 §六): A=I₂/b=0/M=I₂ 严格恒等,
        残差末层 N(0, 0.01) → 第一步退化为纯解析几何。"""
        for seq in (self.mlp_v_global, self.mlp_v_local, self.mlp_A,
                    self.mlp_b, self.mlp_L):
            nn.init.xavier_uniform_(seq[0].weight)
            nn.init.zeros_(seq[0].bias)
        # 极线全局骨架末层: Xavier (随机单位向量, 与算子逐位同款);
        # 视差首层: Xavier —— 二者缺一, meta-device 路径下将保留垃圾值,
        # bf16 矩阵乘溢出 → NaN (bgeo/bgv 首步 NaN 事故的第二个缺口, 2026-09-27)
        nn.init.xavier_uniform_(self.mlp_v_global[2].weight)
        nn.init.zeros_(self.mlp_v_global[2].bias)
        nn.init.xavier_uniform_(self.mlp_mu[0].weight)
        nn.init.zeros_(self.mlp_mu[0].bias)
        nn.init.zeros_(self.mlp_v_local[2].weight)
        nn.init.zeros_(self.mlp_v_local[2].bias)
        nn.init.zeros_(self.mlp_mu[2].weight)
        quantiles = torch.linspace(-0.75, 0.75, self.disparity_heads)
        with torch.no_grad():
            self.mlp_mu[2].bias.copy_(torch.arctanh(quantiles))
        nn.init.zeros_(self.mu_max_raw)
        nn.init.zeros_(self.mlp_A[2].weight)
        nn.init.zeros_(self.mlp_A[2].bias)
        nn.init.zeros_(self.mlp_b[2].weight)
        nn.init.zeros_(self.mlp_b[2].bias)
        nn.init.zeros_(self.mlp_L[2].weight)
        with torch.no_grad():
            b0 = float(torch.log(torch.expm1(torch.tensor(1.0 - self._eps_m(torch.float32)))))
            l_bias = torch.zeros(3 * self.disparity_heads)
            l_bias[0::3] = b0
            l_bias[1::3] = 0.0
            l_bias[2::3] = b0
            self.mlp_L[2].bias.copy_(l_bias)
        for seq in (self.mlp_q_res, self.mlp_k_res):
            nn.init.xavier_uniform_(seq[0].weight)
            nn.init.zeros_(seq[0].bias)
            nn.init.normal_(seq[2].weight, std=0.01)
            nn.init.zeros_(seq[2].bias)
        for m in (self.mlp_v_global[0], self.mlp_v_global[2],
                  self.mlp_v_local[0], self.mlp_v_local[2],
                  self.mlp_mu[0], self.mlp_mu[2],
                  self.mlp_A[0], self.mlp_A[2],
                  self.mlp_b[0], self.mlp_b[2],
                  self.mlp_L[0], self.mlp_L[2],
                  self.mlp_q_res[0], self.mlp_q_res[2],
                  self.mlp_k_res[0], self.mlp_k_res[2]):
            m._fspatial_owned = True  # 复用 F_spatial 的容器子 Linear 跳过标记

    def forward(self, x_src: torch.Tensor, x_tgt: torch.Tensor,
                p_src: torch.Tensor, p_tir: torch.Tensor
                ) -> Tuple[torch.Tensor, torch.Tensor]:
        """生成 Q/K 两侧几何对偶向量 [Nq, H, 6] / [Nk, H, 6] (fp32)。

        架构对齐 StereoGeoAlignment 的 Tile 路线 (2026-09-27 重构): 不再产出
        稠密外积偏置矩阵 [H,Nq,Nk], 几何 logit 由注意力原生 QK^T 对偶内积生成 ——
        几何参数梯度只经标准 GEMM 反向 (dS·K_geo / dS^T·Q_geo), 彻底绕开
        "带梯度浮点大掩码矩阵走 SDPA math 反向" 的不稳定路径 (bgeo/bgv 事故根源)。
        """
        H = self.disparity_heads
        device = x_src.device
        ctx = torch.cat([x_src.mean(dim=0), x_tgt.mean(dim=0)], dim=-1)
        # 极线方向: 全局骨架 + 逐 token 微调
        v_global = F.normalize(self.mlp_v_global(ctx).float(), dim=-1, eps=1e-6)
        dv = torch.tanh(self.mlp_v_local(x_src).float())
        v_epi = F.normalize(v_global.unsqueeze(0) + dv, dim=-1, eps=1e-6)   # [Nq, 2]
        # 多头视差
        mu_max = F.softplus(self.mu_max_raw).float()
        mu = mu_max.unsqueeze(0) * torch.tanh(self.mlp_mu(x_src).float())   # [Nq, H]
        p_tilde = p_src.unsqueeze(1) - mu.unsqueeze(-1) * v_epi.unsqueeze(1)  # [Nq, H, 2]
        # 全局仿射 (有界) + 容差矩阵 (Cholesky, M=I₂ 恒等冷启动)
        eye2 = torch.eye(2, device=device, dtype=torch.float32)
        A = eye2 + 0.2 * torch.tanh(self.mlp_A(ctx).float()).view(2, 2)
        b_shift = 0.1 * torch.tanh(self.mlp_b(ctx).float())
        L_raw = self.mlp_L(ctx).float().view(H, 3)
        eps_m = self._eps_m(torch.float32)
        l11 = F.softplus(L_raw[:, 0]) + eps_m
        l21 = 2.0 * torch.tanh(L_raw[:, 1])   # 有界保护 (自由项 ±2 饱和)
        l22 = F.softplus(L_raw[:, 2]) + eps_m
        a, b_m, c = l11 ** 2, l11 * l21, l21 ** 2 + l22 ** 2
        # Q 侧双齐次对偶: 每头 [M·p̃, 1, −0.5 p̃ᵀM p̃] (末位常数 1.0 供真空配对)
        qx = a * p_tilde[..., 0] + b_m * p_tilde[..., 1]
        qy = b_m * p_tilde[..., 0] + c * p_tilde[..., 1]
        e_self_q = -0.5 * (qx * p_tilde[..., 0] + qy * p_tilde[..., 1])
        q_ana = torch.stack([qx, qy, torch.ones_like(qx), e_self_q], dim=-1)  # [Nq, H, 4]
        # K 侧双齐次对偶: p' = A·p_tir + b (可学习配准), 每头 [p'_x, p'_y, K_energy, 1.0]
        px_ = A[0, 0] * p_tir[:, 0] + A[0, 1] * p_tir[:, 1] + b_shift[0]
        py_ = A[1, 0] * p_tir[:, 0] + A[1, 1] * p_tir[:, 1] + b_shift[1]
        ke = -0.5 * (a * px_.unsqueeze(-1) ** 2
                     + 2.0 * b_m * px_.unsqueeze(-1) * py_.unsqueeze(-1)
                     + c * py_.unsqueeze(-1) ** 2)                           # [Nk, H]
        k_ana = torch.stack([
            px_.unsqueeze(-1).expand(-1, H),
            py_.unsqueeze(-1).expand(-1, H),
            ke,
            torch.ones_like(ke),
        ], dim=-1)                                                           # [Nk, H, 4]
        # 残差通道 [N, H, 2]
        q_res = self.mlp_q_res(torch.cat([x_src, p_src.to(x_src.dtype)], dim=-1)
                               ).float().view(x_src.shape[0], H, 2)
        k_res = self.mlp_k_res(torch.cat([x_tgt, p_tir.to(x_tgt.dtype)], dim=-1)
                               ).float().view(x_tgt.shape[0], H, 2)
        q_geo = torch.cat([q_ana, q_res], dim=-1)                            # [Nq, H, 6]
        k_geo = torch.cat([k_ana, k_res], dim=-1)                            # [Nk, H, 6]
        return q_geo, k_geo


class ExitFusionCrossAttention(nn.Module):
    """纯交叉注意力 (无内部残差): Q 为 RGB patch 流, K/V 为 TIR patch 流。
    2D 局部窗口掩码按 (Hq,Wq,Hk,Wk) 动态构建并缓存 —— Q patch 仅可见 K 网格上
    中心对齐映射位置半径 window_radius 内的窗口 (Hq≠Hk 时中心缩放映射);
    window_radius <= 0 时不加掩码 (全局注意力, DualVision 原版 r>0 才有掩码)。"""

    def __init__(self, embed_dim: int, num_heads: int, window_radius: int = 1,
                 attn_dropout: float = 0.1, use_geo_channel: bool = False,
                 use_vacuum_state: bool = False, disparity_heads: int = 8):
        super().__init__()
        assert embed_dim % num_heads == 0
        self.dim = embed_dim
        self.heads = num_heads
        self.hdim = embed_dim // num_heads       # 144 (几何口径下 heads=8)
        # Tile 增广宽: 144 语义 + 6 几何对偶 + 10 零补齐 (对齐 Tensor Core);
        # 仅几何口径使用 (无几何时按原始 hdim 走)
        self.aligned_hdim = self.hdim + 6 + 10
        self.r = window_radius
        # SDPA 显式归一化因子: 1/sqrt(144) —— 语义项口径不变, 且几何项由
        # geo_scale²/sqrt(144) = 144^0.5/144^0.5 = 1 无损还原为算子同款 B_geo
        self.geo_scale = float(self.hdim ** 0.25)
        # ---- 口径开关 (与 ViT 算子 use_geo_channel/use_vacuum_state 同名同语义):
        # use_geo_channel: 几何对偶 Tile 增广 (解析 4 + 残差 2 维/头, 由原生 QK^T
        #   生成几何 logit, 梯度只走 GEMM 反向 —— 对齐 StereoGeoAlignment 架构);
        #   要求 num_heads == disparity_heads (逐头视差深度假设映射到注意力头)。
        # use_vacuum_state: 物理真空基态 Token (K/V 实体追加, V≡0; 逐头 tau_raw
        #   注入解析能量对偶槽 -> 弃权出口; 无 tau mlp, 用户指令 09-26)。
        self.use_geo_channel = bool(use_geo_channel)
        self.use_vacuum_state = bool(use_vacuum_state)
        if self.use_geo_channel:
            assert num_heads == disparity_heads, (
                f"几何口径要求注意力头数 == 视差头数: num_heads={num_heads} != {disparity_heads}")
            self.geo_bias = ExitGeoBias(hidden_dim=embed_dim, disparity_heads=disparity_heads)

        self.to_q = nn.Linear(embed_dim, embed_dim, bias=True)
        self.to_k = nn.Linear(embed_dim, embed_dim, bias=True)
        self.to_v = nn.Linear(embed_dim, embed_dim, bias=True)
        self.to_out = nn.Linear(embed_dim, embed_dim, bias=True)

        for m in (self.to_q, self.to_k, self.to_v, self.to_out):
            m._fspatial_owned = True  # 复用 F_spatial 的容器子 Linear 跳过标记
        for m in (self.to_q, self.to_k, self.to_v, self.to_out):
            nn.init.xavier_uniform_(m.weight)
            nn.init.zeros_(m.bias)

        if self.use_vacuum_state:
            # 真空基态 (口径二): 逐头 tau_raw, 全零初始化 → Logit_vac ≡ 0
            # (经典 1+Softmax 中性起点, 与算子 C3 同规); 无 mlp_tau (失效组件不建)。
            self.tau_raw = nn.Parameter(torch.zeros(num_heads))

        self._mask_cache = {}
        self.attn_dropout = attn_dropout

    def _allow_mask(self, Hq: int, Wq: int, Hk: int, Wk: int,
                    device: torch.device) -> torch.Tensor:
        """静态布尔连通掩码 (1,1,Nq,Nk), 纯常量 (requires_grad 恒 False, 不进反向)。

        向量化中心对齐映射: Q patch (hq,wq) → K 网格中心 (hk_c,wk_c) 半径 r 邻域。
        """
        key = (Hq, Wq, Hk, Wk, self.r, device)
        mask = self._mask_cache.get(key)
        if mask is not None:
            return mask
        q_idx = torch.arange(Hq * Wq)
        hq, wq = q_idx // Wq, q_idx % Wq
        hk_c = ((hq.to(torch.float64) + 0.5) * Hk / Hq).long().clamp_(0, Hk - 1)
        wk_c = ((wq.to(torch.float64) + 0.5) * Wk / Wq).long().clamp_(0, Wk - 1)
        k_idx = torch.arange(Hk * Wk)
        hk, wk = k_idx // Wk, k_idx % Wk
        allow = ((hk[None, :] - hk_c[:, None]).abs() <= self.r) & \
                ((wk[None, :] - wk_c[:, None]).abs() <= self.r)
        allow = allow.unsqueeze(0).unsqueeze(0).to(device)  # (1,1,Nq,Nk) bool
        self._mask_cache[key] = allow
        return allow

    def forward(self, q_in: torch.Tensor, k_in: torch.Tensor, v_in: torch.Tensor,
                grid_q: Tuple[int, int], grid_k: Tuple[int, int],
                src_raw: Optional[torch.Tensor] = None,
                tgt_raw: Optional[torch.Tensor] = None) -> torch.Tensor:
        Nq, Nk = q_in.shape[0], k_in.shape[0]
        Hq, Wq = grid_q
        Hk, Wk = grid_k
        assert Hq * Wq == Nq and Hk * Wk == Nk, \
            f"grid 与 token 数不一致: grid_q={grid_q} Nq={Nq}, grid_k={grid_k} Nk={Nk}"

        dtype, device = q_in.dtype, q_in.device

        # 1. 语义投影 [1, H, N, hdim]
        q_sem = self.to_q(q_in).view(1, Nq, self.heads, self.hdim).transpose(1, 2)
        k_sem = self.to_k(k_in).view(1, Nk, self.heads, self.hdim).transpose(1, 2)
        v_sem = self.to_v(v_in).view(1, Nk, self.heads, self.hdim).transpose(1, 2)

        # 2. 几何对偶 Tile 增广 (144 语义 + 6 几何 + 10 零补齐 = 160, 对齐 Tensor Core)
        if self.use_geo_channel:
            assert src_raw is not None and tgt_raw is not None, \
                "use_geo_channel 需要 src_raw/tgt_raw 原始特征 (GAP ctx 与残差通道输入)"
            p_src = StereoGeoAlignment.build_pair_coords(
                torch.tensor([[Hq, Wq]], device=device), None).to(device)
            p_tir = StereoGeoAlignment.build_pair_coords(
                torch.tensor([[Hk, Wk]], device=device), None).to(device)
            q_geo, k_geo = self.geo_bias(src_raw, tgt_raw, p_src, p_tir)
            if os.environ.get("EXIT_FUSION_DEBUG") and (
                    bool(q_geo.isnan().any()) or bool(k_geo.isnan().any())
                    or bool(q_geo.isinf().any()) or bool(k_geo.isinf().any())):
                print(f"[ExitFusionDBG] geo tile 含 NaN/Inf: "
                      f"q_geo|max|={q_geo.abs().max().item():.3e} k_geo|max|={k_geo.abs().max().item():.3e}",
                      flush=True)
            # ×geo_scale 后转置为 [1, H, N, 6]; 与 SDPA scale=1/sqrt(144) 配合实现
            # geo_scale²/sqrt(144) = 1 的无损尺度还原 (B_geo == 算子口径)
            q_geo = (q_geo * self.geo_scale).to(dtype).unsqueeze(0).transpose(1, 2)
            k_geo = (k_geo * self.geo_scale).to(dtype).unsqueeze(0).transpose(1, 2)
            pad_10_q = torch.zeros(1, self.heads, Nq, 10, dtype=dtype, device=device)
            pad_10_k = torch.zeros(1, self.heads, Nk, 10, dtype=dtype, device=device)
            q_aug = torch.cat([q_sem, q_geo, pad_10_q], dim=-1)   # [1,H,Nq,160]
            k_aug = torch.cat([k_sem, k_geo, pad_10_k], dim=-1)   # [1,H,Nk,160]
            # V 侧几何/补齐段严格零 (只交付纯语义)
            pad_16_v = torch.zeros(1, self.heads, Nk, 16, dtype=dtype, device=device)
            v_aug = torch.cat([v_sem, pad_16_v], dim=-1)
            curr_hdim = self.aligned_hdim
        else:
            q_aug, k_aug, v_aug = q_sem, k_sem, v_sem
            curr_hdim = self.hdim

        # 3. 物理真空基态 Token 实体注入 (K/V 尾部追加第 Nk+1 个 Token)
        if self.use_vacuum_state:
            if self.use_geo_channel:
                # 几何口径: tau 注入解析能量对偶槽 (索引 hdim+2 = Q 侧常数 1.0 的
                # 配对位)。标度闭环: (geo_scale·1.0)·(tau·geo_scale)/sqrt(144) = tau
                k_vac = torch.zeros(1, self.heads, 1, curr_hdim, dtype=dtype, device=device)
                k_vac[..., self.hdim + 2] = (self.tau_raw * self.geo_scale).to(dtype) \
                    .view(1, self.heads, 1)
                v_vac = torch.zeros(1, self.heads, 1, curr_hdim, dtype=dtype, device=device)
            else:
                # 无几何口径: 语义段后追加 1 维专用配对槽 (Q 侧常数 1.0, 真实 K 恒 0),
                # tau 注入该槽; 标度闭环: 1.0·(tau·sqrt(hdim))/sqrt(hdim) = tau
                # (保证 dualvision(真空) 单开时 tau_raw 可学 —— 无死参数)
                one_q = torch.ones(1, self.heads, Nq, 1, dtype=dtype, device=device)
                zero_k = torch.zeros(1, self.heads, Nk, 1, dtype=dtype, device=device)
                q_aug = torch.cat([q_aug, one_q], dim=-1)
                k_aug = torch.cat([k_aug, zero_k], dim=-1)
                v_aug = torch.cat([v_aug, zero_k], dim=-1)
                curr_hdim += 1
                k_vac = torch.zeros(1, self.heads, 1, curr_hdim, dtype=dtype, device=device)
                k_vac[..., -1] = (self.tau_raw * math.sqrt(self.hdim)).to(dtype) \
                    .view(1, self.heads, 1)
                v_vac = torch.zeros(1, self.heads, 1, curr_hdim, dtype=dtype, device=device)
            k_aug = torch.cat([k_aug, k_vac], dim=2)   # [1, H, Nk+1, curr_hdim]
            v_aug = torch.cat([v_aug, v_vac], dim=2)

        # 4. 常量掩码 (纯静态张量, 无梯度; 真空 Token 对全部 Query 恒可见)
        attn_mask = None
        if self.r > 0:
            allow = self._allow_mask(Hq, Wq, Hk, Wk, device)   # (1,1,Nq,Nk) bool
            if self.use_vacuum_state:
                vac_allow = torch.ones(1, 1, Nq, 1, dtype=torch.bool, device=device)
                allow = torch.cat([allow, vac_allow], dim=-1)
            attn_mask = torch.zeros(allow.shape, dtype=dtype, device=device)
            attn_mask.masked_fill_(~allow, -10000.0)

        # 5. SDPA: 显式 scale=1/sqrt(144) (语义项口径不变, 几何势能无损还原)
        out = F.scaled_dot_product_attention(
            q_aug, k_aug, v_aug,
            attn_mask=attn_mask,
            dropout_p=self.attn_dropout if self.training else 0.0,
            scale=1.0 / math.sqrt(self.hdim),
            is_causal=False,
        )  # [1, H, Nq, curr_hdim]
        if os.environ.get("EXIT_FUSION_DEBUG") and \
                (bool(out.isnan().any()) or bool(out.isinf().any())):
            print(f"[ExitFusionDBG] SDPA 输出含 NaN/Inf: r={self.r}, "
                  f"q|max|={q_aug.abs().max().item():.3e}, k|max|={k_aug.abs().max().item():.3e}, "
                  f"v|max|={v_aug.abs().max().item():.3e}", flush=True)

        # 6. 切片提取前 144 维纯语义输出 (丢弃几何/补齐通道), 回投影
        out = out[..., :self.hdim].transpose(1, 2).reshape(Nq, self.dim)
        return self.to_out(out)


class ExitFusionBlock(nn.Module):
    """Pre-Norm 交叉注意力块, 恰好两个残差 (与 DualVision 原版一致):
      1) q = q + Dropout(CrossAttn(LN(q), LN(k), LN(v)))
      2) q = q + Dropout(FFN(LN(q)))"""

    def __init__(self, embed_dim: int, num_heads: int, window_radius: int = 1,
                 attn_dropout: float = 0.1, resid_dropout: float = 0.1,
                 ffn_mult: float = 4.0, ffn_dropout: float = 0.1,
                 ffn_gated: bool = True, use_geo_channel: bool = False,
                 use_vacuum_state: bool = False, disparity_heads: int = 8):
        super().__init__()
        self.norm_q_attn = nn.LayerNorm(embed_dim)
        self.norm_q_ffn = nn.LayerNorm(embed_dim)
        self.norm_kv = nn.LayerNorm(embed_dim)

        self.attn = ExitFusionCrossAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            window_radius=window_radius,
            attn_dropout=attn_dropout,
            use_geo_channel=use_geo_channel,
            use_vacuum_state=use_vacuum_state,
            disparity_heads=disparity_heads,
        )
        self.drop_resid_attn = nn.Dropout(resid_dropout)
        self.ffn = ExitFusionFeedForward(embed_dim, mult=ffn_mult,
                                         dropout=ffn_dropout, gated=ffn_gated)
        self.drop_resid_ffn = nn.Dropout(resid_dropout)

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                grid_q: Tuple[int, int], grid_k: Tuple[int, int]) -> torch.Tensor:
        # ---- attention 残差 ----
        attn_out = self.attn(
            self.norm_q_attn(q), self.norm_kv(k), self.norm_kv(v), grid_q, grid_k,
            src_raw=q, tgt_raw=k,
        )
        q = q + self.drop_resid_attn(attn_out)
        # ---- FFN 残差 ----
        ffn_in = self.norm_q_ffn(q)
        ffn_out = self.ffn(ffn_in)
        if os.environ.get("EXIT_FUSION_DEBUG") and \
                (bool(ffn_out.isnan().any()) or bool(ffn_out.isinf().any())):
            print(f"[ExitFusionDBG] FFN 输出含 NaN/Inf: ffn_in|max|={ffn_in.abs().max().item():.3e}",
                  flush=True)
        q = q + self.drop_resid_ffn(ffn_out)
        return q


class DualVisionExitFusion(nn.Module):
    """DualVision 出口融合容器: n_blocks 个 ExitFusionBlock 串联, K/V 恒为原始
    TIR 特征 (原版 fusion_encoder.local_xattn_forward: out = block(out, m1, m1));
    window_radius > 0 时窗口半径逐块递增 1..n_blocks, 否则全部禁用掩码 (全局注意力)。

    init_mode:
      "identity" (默认): to_out 与 FFN 出口零初始化 → 残差恒等冷启动 (与仓库
        StereoGeoAlignment out_proj 零初始化纪律一致), 训练中逐步学习融合强度;
      "xavier": DualVision 原版 (QKVO/FFN 全 xavier_uniform, 依赖残差近似直通)。"""

    def __init__(self, hidden_dim: int, n_blocks: int = 3, n_heads: int = 1,
                 window_radius: int = 1, attn_dropout: float = 0.1,
                 resid_dropout: float = 0.1, ffn_dropout: float = 0.1,
                 ffn_mult: float = 4.0, ffn_gated: bool = True,
                 init_mode: str = "identity", use_geo_channel: bool = False,
                 use_vacuum_state: bool = False, disparity_heads: int = 8):
        super().__init__()
        assert init_mode in ("identity", "xavier"), f"未知 init_mode: {init_mode}"
        # ---- 口径开关 (V3.1 use_geo_channel/use_vacuum_state 在出口融合的同构复用):
        # 几何口径要求注意力头数 = 视差头数 (逐头深度假设映射到注意力头), 自动收口
        if use_geo_channel:
            n_heads = int(disparity_heads)
        self.use_geo_channel = bool(use_geo_channel)
        self.use_vacuum_state = bool(use_vacuum_state)
        if window_radius > 0:
            radii = list(range(1, n_blocks + 1))
        else:
            radii = [-1] * n_blocks
        self.blocks = nn.ModuleList([
            ExitFusionBlock(
                embed_dim=hidden_dim,
                num_heads=n_heads,
                window_radius=radii[i],
                attn_dropout=attn_dropout,
                resid_dropout=resid_dropout,
                ffn_mult=ffn_mult,
                ffn_dropout=ffn_dropout,
                ffn_gated=ffn_gated,
                use_geo_channel=use_geo_channel,
                use_vacuum_state=use_vacuum_state,
                disparity_heads=disparity_heads,
            )
            for i in range(n_blocks)
        ])
        self.init_mode = init_mode
        self._reset_parameters()

    def _reset_parameters(self):
        """完整容器初始化 (对齐 StereoGeoAlignment 容器纪律):
        from_pretrained 走 meta-device 低内存加载时, __init__ 中的 xavier 在 meta
        张量上是空操作, 缺失键仅派发本函数 —— 因此全部融合参数必须在此重置,
        否则 QKVO/FFN 权重保留 meta/garbage 值 (1e31/NaN) → 前向即 NaN。
        identity 模式在此之上再做残差出口置零 (恒等冷启动)。"""
        for block in self.blocks:
            for m in (block.attn.to_q, block.attn.to_k, block.attn.to_v,
                      block.attn.to_out):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)
            nn.init.xavier_uniform_(block.ffn.fc_in.weight)
            nn.init.zeros_(block.ffn.fc_in.bias)
            nn.init.xavier_uniform_(block.ffn.fc_out.weight)
            nn.init.zeros_(block.ffn.fc_out.bias)
        if self.init_mode == "identity":
            # 残差出口零初始化 → 初始输出逐位等于输入
            for block in self.blocks:
                nn.init.zeros_(block.attn.to_out.weight)
                nn.init.zeros_(block.attn.to_out.bias)
                nn.init.zeros_(block.ffn.fc_out.weight)
                nn.init.zeros_(block.ffn.fc_out.bias)
        # LayerNorm 标准初始化 (1/0): 使容器 _reset_parameters 自洽完整 ——
        # meta-device 路径下由基类 Norm 分支兜底, 但容器级重置于本地路径亦须完备
        # (check_7 初始化覆盖回归会校验全参)
        for block in self.blocks:
            for ln in (block.norm_q_attn, block.norm_q_ffn, block.norm_kv):
                nn.init.ones_(ln.weight)
                nn.init.zeros_(ln.bias)
        # 真空阈值 tau_raw: 全零 (Logit_vac≡0, 经典 1+Softmax 中性起点);
        # 原始 Parameter 不在 _init_weights 的 Linear/Embedding 分支内, 但仍显式
        # 守护, 防任何复合初始化路径的意外重置
        for block in self.blocks:
            if self.use_vacuum_state:
                nn.init.zeros_(block.attn.tau_raw)
        # 几何偏置子容器: 独立收进 reset (与 StereoGeoAlignment 同规); meta 路径
        # 下子 Linear 初始化是空操作, 缺失会造成垃圾权重 → 首 forward NaN (09-26 冒烟实证)
        for block in self.blocks:
            if getattr(block.attn, "geo_bias", None) is not None:
                block.attn.geo_bias._reset_parameters()

    # 输入净化钳制幅值: TIR 流对基座是分布外输入, ViT 出口特征可能达到 bf16
    # LayerNorm 方差/注意力分数溢出的量级 (基线路径直接销毁 TIR 行, 风险从未
    # 暴露; 融合是首个消费方)。DualVision 原版直接消费冻结 CLIP 的有界特征,
    # 无需此步 —— 若其输入爆炸, 原版同样 NaN。借鉴仓库 StereoGeoAlignment 的
    # 冷启动纪律: 净化只作用于投影输入, Q 流残差主干保持原值, 恒等冷启动不变;
    # NaN/Inf 的 TIR token 净化为 0 (与真空基态 "坏 token 交付零" 语义一致)。
    DEFAULT_INPUT_CLAMP = 1.0e4

    @classmethod
    def _sanitize(cls, x: torch.Tensor) -> torch.Tensor:
        """fp32 净化: NaN→0, ±Inf→±clamp, 幅值钳制到 ±input_clamp; 下转回原 dtype。
        净化仅用于注意力/FFN 的投影输入; 残差主干 (Q 流出口) 不经此路径。"""
        clamp = float(cls.DEFAULT_INPUT_CLAMP)
        x32 = x.float()
        x32 = torch.nan_to_num(x32, nan=0.0, posinf=clamp, neginf=-clamp)
        if clamp > 0:
            x32 = x32.clamp(-clamp, clamp)
        return x32.to(x.dtype)

    def forward(self, x_src: torch.Tensor, x_tgt: torch.Tensor,
                grid_q: Tuple[int, int], grid_k: Tuple[int, int]) -> torch.Tensor:
        if os.environ.get("EXIT_FUSION_DEBUG"):
            print(f"[ExitFusionDBG] 容器: x_src |max|={x_src.abs().max().item():.3e} "
                  f"nan={bool(x_src.isnan().any())} inf={bool(x_src.isinf().any())}; "
                  f"x_tgt |max|={x_tgt.abs().max().item():.3e} "
                  f"nan={bool(x_tgt.isnan().any())} inf={bool(x_tgt.isinf().any())}", flush=True)
        x_src_in = self._sanitize(x_src)
        x_tgt_in = self._sanitize(x_tgt)
        out = x_src_in
        for bi, block in enumerate(self.blocks):
            out = block(out, x_tgt_in, x_tgt_in, grid_q, grid_k)
            # 跨块再净化 (安全网): 残差流逐块累积不经钳制, 极端场景下可能放大;
            # 对正常幅值 (≪1e4) 为惰性操作, 不改变语义, 仅拦截异常累积
            out = self._sanitize(out)
        return out


class MoonVitPretrainedModel(PreTrainedModel):
    config_class = MoonViTConfig
    model_type = "moonvit"
    _no_split_modules = ["PackingTransformer"]
    _supports_flash_attn_2 = True
    _supports_sdpa = True
    supports_gradient_checkpointing = True

    def _init_weights(self, module):
        """from_pretrained 的 composite 初始化会分派本类自身的 _init_weights 到 vision 子树
        (不会走到顶层 LocateAnything 的分支), 因此必须在此处理 F_spatial 算子:
        - 命中容器 → 整体执行生产指南自定义初始化;
        - 容器直属子 Linear 已被容器分支重置, 跳过常规重置;
        - 其余模块复刻基类 PreTrainedModel._init_weights 的默认行为 (缺失 initializer_range
          时基类取 0.02), 保证基线行为不变。"""
        if isinstance(module, StereoGeoAlignment):
            module._reset_parameters()
            return
        if isinstance(module, DualVisionExitFusion):
            module._reset_parameters()
            return
        if isinstance(module, ExitGeoBias):
            # 出口融合几何通道容器: 与 F_spatial 同规 —— meta-device 加载路径下
            # __init__ 的初始化是空操作, 缺失键仅派发本函数; 该容器子 Linear 带
            # _fspatial_owned 跳过标记, 若不在此整体重置, 权重将保留 meta 垃圾值
            # (bgeo/bgv 首步 NaN 事故的根因, 2026-09-26)
            module._reset_parameters()
            return
        std = 0.02
        if isinstance(module, (nn.Linear, nn.Conv1d, nn.Conv2d, nn.Conv3d,
                               nn.ConvTranspose1d, nn.ConvTranspose2d)):
            if getattr(module, "_fspatial_owned", False):
                return
            module.weight.data.normal_(mean=0.0, std=std)
            if module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, nn.Embedding):
            module.weight.data.normal_(mean=0.0, std=std)
            if module.padding_idx is not None:
                module.weight.data[module.padding_idx].zero_()
        elif (
            isinstance(module, (nn.GroupNorm, nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d))
            or "LayerNorm" in module.__class__.__name__
            or "RMSNorm" in module.__class__.__name__
        ):
            if hasattr(module, "weight") and module.weight is not None:
                module.weight.data.fill_(1.0)
            if hasattr(module, "bias") and module.bias is not None:
                module.bias.data.zero_()

    def __init__(self, config: MoonViTConfig, *inputs, **kwargs):
        super().__init__(config, *inputs, **kwargs)
        config = deepcopy(config)
        self.merge_kernel_size = config.merge_kernel_size
        self.patch_size = config.patch_size
        self.patch_embed = MoonVisionPatchEmbed(
            out_dim=config.hidden_size,
            patch_size=config.patch_size,
            pos_emb_height=config.init_pos_emb_height,
            pos_emb_width=config.init_pos_emb_width,
        )

        self.encoder = MoonVitEncoder(
            hidden_dim=config.hidden_size,
            num_layers=config.num_hidden_layers,
            block_cfg={
                "num_heads": config.num_attention_heads,
                "hidden_dim": config.hidden_size,
                "mlp_dim": config.intermediate_size,
                "activation": PytorchGELUTanh(),
                "attn_bias": True,
                "attn_implementation": config._attn_implementation,
            },
            spatial_alignment=getattr(config, "spatial_alignment", None),
        )
        # 路线 B (双进单出): 出口修剪开关 (与 F_spatial 解耦, 独立生效)
        self.single_stream_exit = bool(getattr(config, "single_stream_exit", False))
        # DualVision 出口融合 (双进单出 v2): 在 _drop_tir_streams 之前吸收 TIR 能量;
        # 与 spatial_alignment (F_spatial) 解耦, 独立生效
        self.exit_fusion = None
        exit_fusion_cfg = getattr(config, "exit_fusion", None)
        if isinstance(exit_fusion_cfg, dict) and exit_fusion_cfg.get("enable", False):
            self.enable_exit_fusion(**{
                k: v for k, v in exit_fusion_cfg.items() if k != "enable"
            })

    def _drop_tir_streams(
        self, hidden_states: torch.Tensor, grid_hws: torch.Tensor, image_flags
    ):
        """路线 B 出口修剪: 交付块 = 配对样本的第 1 张 (RGB, 已融合 TIR 能量),
        配对样本的第 2 张 (TIR) 就地销毁; 单图/dummy 块与未配对布局保持 Route A 行为。

        块规划与 modeling_locateanything 的 forward 块消费规则严格共享
        (single_stream_block_plan), 两侧不一致会直接触发注入形状失配。
        """
        if not torch.is_tensor(grid_hws):
            grid_hws = torch.as_tensor(grid_hws)
        if not self.single_stream_exit:
            # 方法级门禁: 防止绕过 forward 开关直接调用 (Route A 语义)
            return hidden_states, grid_hws
        num_blocks = grid_hws.shape[0]
        keep_blocks, _, _ = single_stream_block_plan(num_blocks, image_flags)
        if len(keep_blocks) == num_blocks or len(keep_blocks) == 0:
            # 全量交付 (无配对布局) 或规划为空 (flags 与块数不一致) →
            # 安全回退 Route A 全量布局, 交由下游注入兜底, 不抛异常
            return hidden_states, grid_hws
        lengths = grid_hws[:, 0] * grid_hws[:, 1]
        cu = torch.cat((
            torch.zeros(1, device=grid_hws.device, dtype=grid_hws.dtype),
            lengths.cumsum(dim=0, dtype=grid_hws.dtype),
        ))
        keep_rows = torch.cat([
            torch.arange(int(cu[b]), int(cu[b + 1]), device=hidden_states.device)
            for b in keep_blocks
        ])
        hidden_states = hidden_states.index_select(
            0, keep_rows.to(hidden_states.device)).contiguous()
        grid_hws = grid_hws.index_select(
            0, torch.tensor(keep_blocks, dtype=grid_hws.dtype, device=grid_hws.device)
        ).contiguous()
        return hidden_states, grid_hws

    def enable_spatial_alignment(self, bottleneck_dim: int = 144, apply_layers: str = "all",
                                 disparity_heads: int = 8, use_geo_channel: bool = True,
                                 use_vacuum_state: bool = True, use_geo_bias: bool = True):
        """加载后动态启用几何偏置算子 (与 config 键 spatial_alignment 等效)"""
        self.encoder.enable_spatial_alignment(
            bottleneck_dim=bottleneck_dim, apply_layers=apply_layers,
            disparity_heads=disparity_heads, use_geo_channel=use_geo_channel,
            use_vacuum_state=use_vacuum_state, use_geo_bias=use_geo_bias,
        )

    def enable_exit_fusion(self, n_blocks: int = 3, n_heads: int = 1,
                           window_radius: int = 1, attn_dropout: float = 0.1,
                           resid_dropout: float = 0.1, ffn_dropout: float = 0.1,
                           ffn_mult: float = 4.0, ffn_gated: bool = True,
                           init_mode: str = "identity",
                           use_geo_channel: bool = False,
                           use_vacuum_state: bool = False,
                           disparity_heads: int = 8):
        """加载后动态启用 DualVision 出口融合 (与 config 键 exit_fusion 等效)"""
        ref = self.encoder.final_layernorm
        self.exit_fusion = DualVisionExitFusion(
            hidden_dim=self.encoder.hidden_dim,
            n_blocks=n_blocks,
            n_heads=n_heads,
            window_radius=window_radius,
            attn_dropout=attn_dropout,
            resid_dropout=resid_dropout,
            ffn_dropout=ffn_dropout,
            ffn_mult=ffn_mult,
            ffn_gated=ffn_gated,
            init_mode=init_mode,
            use_geo_channel=use_geo_channel,
            use_vacuum_state=use_vacuum_state,
            disparity_heads=disparity_heads,
        ).to(device=ref.weight.device, dtype=ref.weight.dtype)

    def _apply_exit_fusion(
        self, hidden_states: torch.Tensor, grid_hws: torch.Tensor, image_flags
    ) -> torch.Tensor:
        """DualVision 出口融合 (双进单出 v2): 对每个 RGB/TIR 配对, 以 RGB 块 token
        为 Q、TIR 块 token 为 K/V 做局部交叉注意力, 融合结果以 clone 散射写回 src
        (RGB) 行; TIR 行不修改, 仍由 _drop_tir_streams 统一销毁 (与 F_spatial 的
        散写安全规范一致, 禁止切片原位累加)。
        配对推导复用 _build_spatial_pairs (含 flags=None 的单对启发式, eval 兼容);
        未配对布局不 clone 直接返回, 保持基线逐位一致。"""
        if self.exit_fusion is None:
            return hidden_states
        if not torch.is_tensor(grid_hws):
            grid_hws = torch.as_tensor(grid_hws)
        num_blocks = grid_hws.shape[0]
        src_ids, tgt_ids = self.encoder._build_spatial_pairs(num_blocks, image_flags)
        if not src_ids:
            return hidden_states

        device = hidden_states.device
        lengths = grid_hws[:, 0] * grid_hws[:, 1]
        cu = torch.cat((
            torch.zeros(1, device=grid_hws.device, dtype=grid_hws.dtype),
            lengths.cumsum(dim=0, dtype=grid_hws.dtype),
        ))
        cu_list = cu.tolist()
        grids = grid_hws.tolist()
        out_full = hidden_states.clone()
        for src_id, tgt_id in zip(src_ids, tgt_ids):
            qs, qe = int(cu_list[src_id]), int(cu_list[src_id + 1])
            ks, ke = int(cu_list[tgt_id]), int(cu_list[tgt_id + 1])
            x_src = hidden_states[qs:qe].contiguous()
            x_tgt = hidden_states[ks:ke].contiguous()
            grid_q = (int(grids[src_id][0]), int(grids[src_id][1]))
            grid_k = (int(grids[tgt_id][0]), int(grids[tgt_id][1]))
            if os.environ.get("EXIT_FUSION_DEBUG"):
                if bool(x_src.isnan().any()) or bool(x_tgt.isnan().any()) or \
                   bool(x_src.isinf().any()) or bool(x_tgt.isinf().any()):
                    print(f"[ExitFusionDBG] pair {src_id}->{tgt_id} grid_q={grid_q} "
                          f"grid_k={grid_k}: 输入含 NaN/Inf: "
                          f"src nan={bool(x_src.isnan().any())} inf={bool(x_src.isinf().any())} "
                          f"|max|={x_src.abs().max().item():.3e}; "
                          f"tgt nan={bool(x_tgt.isnan().any())} inf={bool(x_tgt.isinf().any())} "
                          f"|max|={x_tgt.abs().max().item():.3e}", flush=True)
                b0 = self.exit_fusion.blocks[0]
                print(f"[ExitFusionDBG] pair {src_id}->{tgt_id} grid_q={grid_q} grid_k={grid_k} "
                      f"to_out|w|max={b0.attn.to_out.weight.abs().max().item():.3e} "
                      f"to_out|b|max={b0.attn.to_out.bias.abs().max().item():.3e} "
                      f"fc_out|w|max={b0.ffn.fc_out.weight.abs().max().item():.3e} "
                      f"dtype={self.exit_fusion.blocks[0].attn.to_out.weight.dtype}",
                      flush=True)
            fused = self.exit_fusion(x_src, x_tgt, grid_q, grid_k)
            if os.environ.get("EXIT_FUSION_DEBUG") and \
                    (bool(fused.isnan().any()) or bool(fused.isinf().any())):
                print(f"[ExitFusionDBG] pair {src_id}->{tgt_id}: fused 含 NaN/Inf", flush=True)
            out_full.index_copy_(
                0, torch.arange(qs, qe, device=device, dtype=torch.long), fused
            )
        return out_full

    def forward(
        self, pixel_values: torch.Tensor, grid_hws: torch.Tensor, image_flags=None
    ) -> torch.Tensor:
        """
        Args:
            pixel_values (torch.Tensor): The input pixel values.
            grid_hws (torch.Tensor): The grid height and width.
            image_flags: 每个 packed 样本的图像数, 用于推导 RGB/TIR 跨光谱配对;
                None 时不配对(与原版行为一致), 块数恰为 2 时推断为单对。

        Returns:
            torch.Tensor: The output tokens.
        """
        hidden_states = self.patch_embed(pixel_values, grid_hws)
        hidden_states = self.encoder(hidden_states, grid_hws, image_flags=image_flags)
        if self.exit_fusion is not None:
            # 双进单出 v2: 出口融合 (RGB←TIR 局部交叉注意力) 吸收 TIR 能量后,
            # TIR 块照旧由 _drop_tir_streams 销毁, 交付布局不变
            hidden_states = self._apply_exit_fusion(hidden_states, grid_hws, image_flags)
        if self.single_stream_exit:
            # 路线 B: 出口只交付融合后的可见光单流 (TIR token 就地销毁)
            hidden_states, grid_hws = self._drop_tir_streams(
                hidden_states, grid_hws, image_flags
            )
        hidden_states = patch_merger(
            hidden_states, grid_hws, merge_kernel_size=self.merge_kernel_size
        )
        return hidden_states
