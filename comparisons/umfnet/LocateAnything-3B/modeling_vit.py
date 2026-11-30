# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# NVIDIA CORPORATION and its licensors retain all intellectual property
# and proprietary rights in and to this software, related documentation
# and any modifications thereto.  Any use, reproduction, disclosure or
# distribution of this software and related documentation without an express
# license agreement from NVIDIA CORPORATION is strictly prohibited.

import math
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
from transformers.utils import is_flash_attn_2_available, logging

if is_flash_attn_2_available():
    from flash_attn import flash_attn_varlen_func
else:
    flash_attn_varlen_func = None

from transformers.configuration_utils import PretrainedConfig

logger = logging.get_logger(__name__)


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
        projection_alignment: Optional[dict] = None,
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
        # 投影层跨光谱对齐 (ViT 出口 → patch_merger → mlp1 通路) 配置, 如
        # {"enable": True, "n_blocks": 1, "bottleneck_dim": 144};
        # None = 关闭, 与路线 B 基线逐位一致; 逐块复用 ViT 端 StereoGeoAlignment
        self.projection_alignment = projection_alignment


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
    if flash_attn_varlen_func is None:
        logger.warning_once(
            "flash_attn is not available for MoonViT; falling back to sdpa attention."
        )
        return sdpa_attention(
            q,
            k,
            v,
            q_cu_seqlens=q_cu_seqlens,
            k_cu_seqlens=k_cu_seqlens,
        )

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


def _fspatial_qkv_init(module: nn.Module) -> None:
    """`_fspatial_init` 回调: QKVO 的 xavier 权重 + 零 bias (与对照模块同口径)."""
    nn.init.xavier_uniform_(module.weight)
    nn.init.zeros_(module.bias)


def _fspatial_xavier_zero_bias(module: nn.Module) -> None:
    """`_fspatial_init` 回调: xavier 权重 + 零 bias (FFN 入口)."""
    nn.init.xavier_uniform_(module.weight)
    nn.init.zeros_(module.bias)


def _fspatial_zero_exit(module: nn.Module) -> None:
    """`_fspatial_init` 回调: identity 模式的残差出口 (权重与 bias 全零)."""
    nn.init.zeros_(module.weight)
    nn.init.zeros_(module.bias)


def _fspatial_xavier_weight(module: nn.Module) -> None:
    """`_fspatial_init` 回调: 仅对权重做 xavier (bias 由各自的规则处理)."""
    nn.init.xavier_uniform_(module.weight)


def _fspatial_qkv_init_g(module: nn.Module) -> None:
    """UmfConfidenceGate 方差头 Linear 的 `_fspatial_init` 回调: xavier 权重 + 零 bias.

    末层同样取 xavier + 零 bias (而非全零): 全零输出 → log σ² ≡ 0 → Conf 逐位常数,
    门控自第一步起对方差"失明" (坑 1 同源). xavier 起点保证逐位置方差响应非退化,
    上游梯度一旦出现即可分辨可靠/可疑位置.
    """
    nn.init.xavier_uniform_(module.weight)
    nn.init.zeros_(module.bias)


def _inv_softplus(y: float) -> float:
    """softplus 的反函数: softplus(x) = y ⇒ x = log(expm1(y)) (y > 0)."""
    return float(torch.log(torch.expm1(torch.tensor(float(y)))))


class UmfConfidenceGate(nn.Module):
    """UMFNet (CVPR'26) CGM 置信度门控的本地化实现 —— v 真空基态的**外挂竞品机制**.

    机制 PK 定位 (对比实验任务书 1-B/2-B 行): 空间对齐统一锁定极线几何 g, 只对比
    抗噪机制 —— 本模块以外挂参数门控实现"不可靠 TIR 注入的乘性抑制", 与内生真空态
    v (Softmax 弃权, tau 仅 8 个参数) 形成机制对照。UAM (高斯潜变量对齐) 不移植:
    对齐职责已由 g 承担, 移植会引入第二个变量破坏"机制对机制"的公平口径。

    论文公式本地化 (Wang et al., Uncertainty-Aware Modality Fusion for Unaligned
    RGB-T Salient Object Detection, CVPR 2026, Eq.5/Eq.6):
      log σ²_M(p) = logvar_head_M(x_M(p))                  (h(·) 轻量逐像素方差头, clamp ±8)
      InvU_M(p)   = 1 / (exp(s_M · log σ²_M(p)) + ε)       (Eq.6, s_M 逐模态可学习标量)
      Conf(p)     = σ( (1/T) · ‖[InvU_v(p), InvU_t(p)]‖₂ + b )   (Eq.5 + 偏置 b)
    InvU 越大越可信 (论文原文), 故 Conf 随双模态置信度升高; T 小 → 判别更陡。
    b 为本地化补强 (可学习标量, init 0): 论文原式自变量恒正 → Conf ∈ (0.5, 1),
    结构上无法完全关断注入; 补 b 后门控恢复 (0,1) 全域能力, 与 v 的完全拒识
    (delivery→0) 同尺度 PK —— 对竞品更公平, b=0 时严格退化为论文原式。

    应用方式 (宿主算子内): delta ← delta · Conf(p), Conf 逐 Q (RGB) 位置计算、
    通道广播。对应 UMFNet Eq.8 `F_fused = F_v + P_t·(F_m − F_v)` 中的
    `P_t·(F_m − F_v)` 项 (P_t := Conf, F_m − F_v := 注入残差 delta)。
    未对齐本地化: RGB 侧 InvU_v 逐位置; TIR 侧 InvU_t 按配对段 GAP 聚合后广播
    (Q/K 不同块无逐位置对应, 段内空间选择由注意力中的 g 完成)。

    初始化纪律 (FSPATIAL_EVOLUTION_PITFALLS 坑 1/2/6 与回调补丁):
      - s_M init 0.5 (softplus 参数化保持非负): 非零起点保证 exp(s·log σ²) 自第一步
        起对预测方差有响应, 避免"近零初始化 → 前向不可见"的自锁;
      - 方差头末层 xavier + 零 bias (非全零): 全零 → Conf 逐位常数, 门控失明;
      - 标量与 Linear 全部经 `_reset_parameters` 写入 + Linear 注册 `_fspatial_init`
        回调 + 模型级 `_init_weights` 的 isinstance 分支兜底 —— meta-device 缺失键
        路径下三重保险, 任何遍历/跳过顺序都有确定初始化;
      - 宿主恒等冷启动不受扰: 出口零初始化 → delta ≡ 0, 门控乘性不破坏恒等
        (代价: 门控梯度 ∝ |delta|, 在出口离开零点前为 0 —— 外挂后置门控的固有
        时序, 与 v 自 step 0 经 softmax 直接获得梯度形成机制差异, 如实记录)。

    数值安全: log σ² clamp ±8; s·log σ² 指数 clamp ±30 (防 exp 溢出使判别方向
    反转); 全部置信度代数在 fp32 域执行后回铸输入 dtype。
    参数量 (hidden=1152, hid=64): 2×(1152·64+64 + 64+1) + 4 标量 ≈ 148K/算子。
    """

    LOGVAR_CLAMP = 8.0
    EXP_CLAMP = 30.0
    EPS = 1e-6
    S_INIT = 0.5    # Eq.6 逐模态温度初值 (softplus 域存储)
    T_INIT = 1.0    # Eq.5 可学习缩放初值 (softplus 域存储, >0)

    def __init__(self, hidden_dim: int = 1152, logvar_hidden: int = 64):
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.logvar_hidden = int(logvar_hidden)
        self.logvar_head_v = nn.Sequential(
            nn.Linear(self.hidden_dim, self.logvar_hidden), nn.GELU(),
            nn.Linear(self.logvar_hidden, 1))
        self.logvar_head_t = nn.Sequential(
            nn.Linear(self.hidden_dim, self.logvar_hidden), nn.GELU(),
            nn.Linear(self.logvar_hidden, 1))
        # s_M / T 标量: softplus 参数化 (前向恒正, 反向无死区); b: Eq.5 偏置
        # (可正可负, 恢复 (0,1) 全域门控; init 0 ≡ 论文原式)
        self.s_v_raw = nn.Parameter(torch.tensor(_inv_softplus(self.S_INIT)))
        self.s_t_raw = nn.Parameter(torch.tensor(_inv_softplus(self.S_INIT)))
        self.t_raw = nn.Parameter(torch.tensor(_inv_softplus(self.T_INIT)))
        self.b_raw = nn.Parameter(torch.tensor(0.0))
        self._reset_parameters()

    def _reset_parameters(self):
        """生产初始化 (幂等): meta-device 路径下由缺失键分派重新执行."""
        for head in (self.logvar_head_v, self.logvar_head_t):
            nn.init.xavier_uniform_(head[0].weight)
            nn.init.zeros_(head[0].bias)
            nn.init.xavier_uniform_(head[2].weight)
            nn.init.zeros_(head[2].bias)
            head[0]._fspatial_init = _fspatial_qkv_init_g
            head[2]._fspatial_init = _fspatial_qkv_init_g
            head[0]._fspatial_owned = True
            head[2]._fspatial_owned = True
        with torch.no_grad():
            self.s_v_raw.fill_(_inv_softplus(self.S_INIT))
            self.s_t_raw.fill_(_inv_softplus(self.S_INIT))
            self.t_raw.fill_(_inv_softplus(self.T_INIT))
            self.b_raw.fill_(0.0)

    def forward(self, x_src: torch.Tensor, x_tgt: torch.Tensor,
                cu_seqlens_q, cu_seqlens_k) -> torch.Tensor:
        """逐位置置信图 Conf(p) ∈ (0,1), 返回 [ΣNq, 1] (宿主侧通道广播).

        x_src/x_tgt: [ΣNq, D] / [ΣNk, D] —— RGB (Q) 侧 / TIR (K) 侧特征, 与宿主
        算子语义通道同源; cu_seqlens_q/k: [B+1] 逐段边界 (int32/int64 均可)。

        未对齐本地化要点: Q/K 属不同图像块, 不存在逐位置对应 (正是 UMFNet 的
        研究对象) —— RGB 侧 InvU_v 保留逐位置判别; TIR 侧 InvU_t 按配对段 GAP
        聚合为段级可靠度标量后广播到该段全部 Q 位置 (段内空间选择已由注意力
        里的几何势能 g 完成)。单模态退化 (x_tgt is None) 由宿主短路。
        """
        logvar_v = self.logvar_head_v(x_src).float().clamp(
            -self.LOGVAR_CLAMP, self.LOGVAR_CLAMP)
        logvar_t = self.logvar_head_t(x_tgt).float().clamp(
            -self.LOGVAR_CLAMP, self.LOGVAR_CLAMP)
        s_v = F.softplus(self.s_v_raw).float()
        s_t = F.softplus(self.s_t_raw).float()
        temp = F.softplus(self.t_raw).float()
        invu_v = 1.0 / (torch.exp((s_v * logvar_v).clamp(
            -self.EXP_CLAMP, self.EXP_CLAMP)) + self.EPS)
        invu_t = 1.0 / (torch.exp((s_t * logvar_t).clamp(
            -self.EXP_CLAMP, self.EXP_CLAMP)) + self.EPS)

        # TIR 侧段级 GAP (全程 GPU 张量, 无 host 同步; 与 GeoVacCore._segment_gather
        # 同一聚合语义, 向量化实现)
        n_pairs = int(cu_seqlens_k.shape[0]) - 1
        seg_q = torch.repeat_interleave(
            torch.arange(n_pairs, device=x_src.device),
            (cu_seqlens_q[1:] - cu_seqlens_q[:-1]).long())
        seg_k = torch.repeat_interleave(
            torch.arange(n_pairs, device=x_tgt.device),
            (cu_seqlens_k[1:] - cu_seqlens_k[:-1]).long())
        seg_sum = torch.zeros(n_pairs, 1, device=x_tgt.device,
                              dtype=invu_t.dtype).index_add_(0, seg_k, invu_t)
        seg_cnt = (cu_seqlens_k[1:] - cu_seqlens_k[:-1]).to(invu_t.dtype).unsqueeze(1)
        invu_t_q = (seg_sum / seg_cnt).index_select(0, seg_q)   # [ΣNq, 1]

        conf = torch.sigmoid(
            torch.sqrt(invu_v ** 2 + invu_t_q ** 2) / temp + self.b_raw.float())
        return conf.to(x_src.dtype)

    def extra_repr(self) -> str:
        return (f"hidden_dim={self.hidden_dim}, logvar_hidden={self.logvar_hidden}, "
                f"s_v={F.softplus(self.s_v_raw).item():.4f}, "
                f"s_t={F.softplus(self.s_t_raw).item():.4f}, "
                f"T={F.softplus(self.t_raw).item():.4f}, b={float(self.b_raw):.4f}")


def _varlen_latent_attention(q, k, v, cu_seqlens_q, cu_seqlens_k,
                             max_seqlen_q, max_seqlen_k, dropout_p: float = 0.0):
    """单头 varlen 缩放点积注意力 (UAM 潜空间跨模态一致性用).

    q/k/v: [N, d] (输入 dtype); 段分隔与既有算子一致 (FA2 varlen);
    CPU/无 FA2 时逐段 fp32 数学等价回退 (dropout 必须为 0, 显式断言不静默忽略).
    返回 [Nq, d] (输入 dtype).
    """
    dim = q.shape[-1]
    if (flash_attn_varlen_func is not None and q.is_cuda
            and q.dtype in (torch.bfloat16, torch.float16)):
        out = flash_attn_varlen_func(
            q=q.unsqueeze(1).contiguous(), k=k.unsqueeze(1).contiguous(),
            v=v.unsqueeze(1).contiguous(),
            cu_seqlens_q=cu_seqlens_q.to(dtype=torch.int32).contiguous(),
            cu_seqlens_k=cu_seqlens_k.to(dtype=torch.int32).contiguous(),
            max_seqlen_q=int(max_seqlen_q), max_seqlen_k=int(max_seqlen_k),
            dropout_p=dropout_p, softmax_scale=1.0 / math.sqrt(dim), causal=False,
        )
        return out.squeeze(1)
    assert dropout_p == 0.0, (
        "CPU/无 FA2 回退路径不支持注意力 dropout: 请使用 CUDA + flash-attn")
    outs = []
    n_seg = len(cu_seqlens_q) - 1
    for b in range(n_seg):
        qs, qe = int(cu_seqlens_q[b]), int(cu_seqlens_q[b + 1])
        ks, ke = int(cu_seqlens_k[b]), int(cu_seqlens_k[b + 1])
        logits = (q[qs:qe].float() @ k[ks:ke].float().T) / math.sqrt(dim)
        outs.append(torch.softmax(logits, -1) @ v[ks:ke].float())
    return torch.cat(outs, 0).to(q.dtype)


class UmfUamCore(nn.Module):
    """UMFNet **UAM** (CVPR'26 §3.2, Eq.1-4) 的数学核心 —— ViT 与投影层包装共用.

    论文机制 (Uncertainty Alignment Module, 解决未配准):
      Eq.1: 逐像素潜高斯 z_M(p) ~ N(μ_M(p), σ²_M(p)), M ∈ {可见光, 红外};
      Eq.2: 重参数化 z̄_M = μ_M + σ_M ⊙ ε (训练采样 ε~N(0,I); **eval 取 ε=0 = μ**,
            推理确定性 —— 论文未规定采样时机, 本地化口径);
      Eq.3: KL(z_M || N(0,1)) = ½(σ² + μ² − 1 − log σ²), 逐 token 均值;
      Eq.4: 条件融合分布 (μ_fvt, σ²_fvt) 由 [attn(z̄_v, z̄_t), z̄_v] 经轻量 MLP 推断,
            潜空间注意力为单头 varlen (段内 softmax, 与打包口径一致);
      对齐: F_t' 由映射 [attn_out, z̄_fvt] → D 重建 (零初始化出口 → 恒等冷启动),
            无显式几何配准 —— 对齐能力来自潜空间一致性 (与 g 的极线几何机制正面对决).

    本地化口径:
      - 潜维 d = latent_dim (默认 144, 与算子语义瓶颈一致; 论文未给维度);
      - 潜空间/KL 代数在 fp32, 注意力在输入 dtype (FA2), logσ² clamp ±8 防漂移;
      - KL 项每次 forward 覆写收集于 `_kl_terms` (不随 state_dict 持久化),
        损失端经 `pop_kl_terms()` 抽取并清空 (防跨步泄漏);
      - 参数: 4×D·d 潜高斯头 + 4×d² 注意力/融合投影 + 2d·D 出口 ≈ 1.3M (D=1152,d=144)。
    """

    LOGVAR_CLAMP = 8.0

    def __init__(self, hidden_dim: int = 1152, latent_dim: int = 144):
        super().__init__()
        d = int(latent_dim)
        self.hidden_dim = int(hidden_dim)
        self.latent_dim = d
        self.norm_v = nn.LayerNorm(hidden_dim)
        self.norm_t = nn.LayerNorm(hidden_dim)
        # 逐模态潜高斯头 (μ, log σ²)
        self.mu_v = nn.Linear(hidden_dim, d)
        self.logvar_v = nn.Linear(hidden_dim, d)
        self.mu_t = nn.Linear(hidden_dim, d)
        self.logvar_t = nn.Linear(hidden_dim, d)
        # 潜空间跨模态一致性注意力 (单头)
        self.q_proj = nn.Linear(d, d)
        self.k_proj = nn.Linear(d, d)
        self.v_proj = nn.Linear(d, d)
        # 条件融合分布头 (Eq.4)
        self.mu_fvt = nn.Linear(2 * d, d)
        self.logvar_fvt = nn.Linear(2 * d, d)
        # 对齐特征映射 (零初始化 → 恒等冷启动)
        self.out_proj = nn.Linear(2 * d, hidden_dim)
        self._kl_terms = []
        self._reset_parameters()

    def _reset_parameters(self):
        """生产初始化 (幂等; meta-device 缺失键路径由 _init_weights 分派重新执行)."""
        for lin in (self.mu_v, self.logvar_v, self.mu_t, self.logvar_t,
                    self.q_proj, self.k_proj, self.v_proj,
                    self.mu_fvt, self.logvar_fvt):
            nn.init.xavier_uniform_(lin.weight)
            nn.init.zeros_(lin.bias)
            lin._fspatial_owned = True
            lin._fspatial_init = _fspatial_qkv_init_g
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)
        self.out_proj._fspatial_owned = True
        self.out_proj._fspatial_init = _fspatial_zero_exit
        for ln in (self.norm_v, self.norm_t):
            nn.init.ones_(ln.weight)
            nn.init.zeros_(ln.bias)
        self._kl_terms = []

    def pop_kl_terms(self):
        """抽取并清空本步 KL 项 (损失端调用; 空列表 = 本步无 UAM 前向)."""
        terms = self._kl_terms
        self._kl_terms = []
        return terms

    def _sample(self, mu, logvar):
        sigma = torch.exp(0.5 * logvar)
        if self.training:
            return mu + sigma * torch.randn_like(mu)
        return mu

    def forward(self, x_src, x_tgt, cu_seqlens_q, cu_seqlens_k,
                max_seqlen_q=None, max_seqlen_k=None):
        """UAM 前向: 返回 (delta [Nq, D], kl_sum 标量)."""
        dtype = x_src.dtype
        # Eq.1: 逐模态潜高斯 (fp32 代数)
        mu_v = self.mu_v(self.norm_v(x_src)).float()
        lv_v = self.logvar_v(self.norm_v(x_src)).float().clamp(
            -self.LOGVAR_CLAMP, self.LOGVAR_CLAMP)
        mu_t = self.mu_t(self.norm_t(x_tgt)).float()
        lv_t = self.logvar_t(self.norm_t(x_tgt)).float().clamp(
            -self.LOGVAR_CLAMP, self.LOGVAR_CLAMP)
        # Eq.2: 重参数化采样
        z_v = self._sample(mu_v, lv_v)
        z_t = self._sample(mu_t, lv_t)
        # 潜空间一致性注意力: Q=z_v, K/V=z_t (段内跨模态)
        max_q = int(max_seqlen_q) if max_seqlen_q is not None else x_src.shape[0]
        max_k = int(max_seqlen_k) if max_seqlen_k is not None else x_tgt.shape[0]
        q = self.q_proj(z_v.to(dtype)).contiguous()
        k = self.k_proj(z_t.to(dtype)).contiguous()
        v = self.v_proj(z_t.to(dtype)).contiguous()
        attn_out = _varlen_latent_attention(
            q, k, v, cu_seqlens_q, cu_seqlens_k, max_q, max_k).float()
        # Eq.4: 条件融合分布 (由 [attn_out, z_v] 推断) + 重参数化
        # (融合头吃输入 dtype, 输出上采 fp32 做 KL/采样代数)
        cat = torch.cat([attn_out, z_v], dim=-1).to(dtype)
        mu_f = self.mu_fvt(cat).float()
        lv_f = self.logvar_fvt(cat).float().clamp(
            -self.LOGVAR_CLAMP, self.LOGVAR_CLAMP)
        z_f = self._sample(mu_f, lv_f)
        # 对齐特征映射 (零初始化 → delta₀ = 0)
        delta = self.out_proj(torch.cat([attn_out, z_f], dim=-1).to(dtype))
        # Eq.3: KL 正则 (逐 token 均值; 三分布: v / t / 融合)
        kl = 0.5 * (
            (torch.exp(lv_v) + mu_v ** 2 - 1.0 - lv_v).mean()
            + (torch.exp(lv_t) + mu_t ** 2 - 1.0 - lv_t).mean()
            + (torch.exp(lv_f) + mu_f ** 2 - 1.0 - lv_f).mean())
        self._kl_terms = [kl]
        return delta, kl

    def extra_repr(self) -> str:
        return (f"hidden_dim={self.hidden_dim}, latent_dim={self.latent_dim}")


class UmfUncertaintyAlignment(nn.Module):
    """UMFNet UAM 的 **ViT 逐层包装** (对齐槽位, 替换几何 g; UMFNet 无几何/真空).

    契约与 `StereoGeoAlignment` 完全一致 (apply_pair_cross_alignment / encoder
    ModuleList / 逐层注入零改动): 返回 x_src + delta, delta 零初始化 (恒等冷启动),
    TIR 行原样透传 (公理 2 由调用方保证).

    `use_umf_gate=True` 叠加 CGM 置信度门控 = **完整 UMFNet** (UAM + CGM);
    False = 纯 UAM (对齐对决行)。KL 项透传 `uam.pop_kl_terms()`。
    """

    def __init__(self, hidden_dim: int = 1152, latent_dim: int = 144,
                 use_umf_gate: bool = False, umf_logvar_hidden: int = 64):
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.latent_dim = int(latent_dim)
        self.use_umf_gate = bool(use_umf_gate)
        self.uam = UmfUamCore(hidden_dim=hidden_dim, latent_dim=latent_dim)
        self.umf_gate = (UmfConfidenceGate(hidden_dim=hidden_dim,
                                           logvar_hidden=umf_logvar_hidden)
                         if self.use_umf_gate else None)
        self._reset_parameters()

    def _reset_parameters(self):
        self.uam._reset_parameters()
        if self.umf_gate is not None:
            self.umf_gate._reset_parameters()

    def pop_kl_terms(self):
        return self.uam.pop_kl_terms()

    def forward(self, x_src, x_tgt, cu_seqlens_q, cu_seqlens_k,
                grid_hws_q=None, grid_hws_k=None,
                max_seqlen_q=None, max_seqlen_k=None,
                geo_src=None, geo_tgt=None, dropout_p: float = 0.0):
        """隐式对齐残差注入: x_src + delta (grid_hws 不参与 UAM, 仅为契约兼容)."""
        if x_tgt is None:
            return x_src
        delta, _ = self.uam(x_src, x_tgt, cu_seqlens_q, cu_seqlens_k,
                            max_seqlen_q, max_seqlen_k)
        # 完整 UMFNet: CGM 置信度门控 (与 v 的机制 PK 同一实现)
        if self.umf_gate is not None:
            delta = delta * self.umf_gate(x_src, x_tgt, cu_seqlens_q, cu_seqlens_k)
        return x_src + delta


class GeoVacCore(nn.Module):
    """几何 + 真空**数学核心** —— ViT 端单头包装与投影层多头包装共用的唯一实现.

    只含几何子模块与真空阈值 (语义投影 / 出口 / 注意力载体属于各包装自身), 因此
    "只消费几何 + 真空"的调用方 (投影层融合块) 不持有任何未使用参数 —— 无需冻结逻辑,
    从结构上消除"零梯度参数 → DeepSpeed 归约读未初始化缓存 → NaN"的隐患。

    对外:
      `build_geo_core(src_geo, tgt_geo, p_src, p_tir, cu_q, cu_k)`
          → (q_ana, k_ana, q_res, k_res, tau_share_raw);  `_build_geo_core` 为同函数别名
      `_geo_analytic` / `build_pair_coords` / `_segment_gather` / `_eps_m`  工具与解析对偶
    消融开关 (与包装共享): `use_geo_channel` (整条几何通道) / `use_vacuum_state` (真空阈值)
    / `use_geo_bias` (K 侧几何段); 几何通道关闭时全部几何子模块与 `tau_raw` 都不创建。
    """

    ANALYTIC_HEAD_DIM = 4      # [M·p̃_x, M·p̃_y, 1.0, −0.5 p̃ᵀM p̃] ↔ [p'_x, p'_y, K_energy, 1.0]
    RESIDUAL_HEAD_DIM = 2      # 逐头残差维 (8 头 × 2 = 16, 与解析 32 守恒几何总维 48)
    MLP_HIDDEN = 288

    def __init__(self, hidden_dim: int = 1152, bottleneck_dim: int = 144,
                 disparity_heads: int = 8, use_geo_channel: bool = True,
                 use_vacuum_state: bool = True, use_geo_bias: bool = True):
        super().__init__()
        d, h = int(bottleneck_dim), int(disparity_heads)
        self.hidden_dim = int(hidden_dim)
        self.bottleneck_dim = d
        self.disparity_heads = h
        self.use_geo_channel = bool(use_geo_channel)
        # 真空基态 / 几何偏置的槽位在解析段内 → 依赖几何通道, 消融模式强制关闭;
        # 属性定义在 use_geo_channel 分支之外 (包装侧 forward 无条件引用, E16)
        self.use_vacuum_state = bool(use_vacuum_state) and self.use_geo_channel
        self.use_geo_bias = bool(use_geo_bias) and self.use_geo_channel
        if self.use_geo_channel:
            self.ana_dim = self.ANALYTIC_HEAD_DIM * h   # 32: 双齐次对偶 (8 头 × 4)
            self.res_dim = self.RESIDUAL_HEAD_DIM * h   # 16: 逐头残差 (8 头 × 2)
            self.aligned_dim = d + self.ana_dim + self.res_dim  # 192 = 144+32+16, Tile 对齐
            self.geo_dim = self.ana_dim + self.res_dim  # 48: 几何总维守恒 (32 解析 + 16 残差)
            self.geo_scale = d ** 0.25             # 144^(1/4): FA2 内精确还原几何势能标度
            if self.use_vacuum_state:
                # 真空基态阈值: tau_raw [H] 逐头静态可学习 (无逐样本调制;
                # GAP 上下文 ctx 仅供 v_global/A/b/L 内部使用)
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
            self.aligned_dim = d                   # 纯语义口径 (无几何子模块/真空阈值)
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
        """几何核心初始化 (设计书 §六): 第一步退化为纯解析几何 (M = I₂ 严格)."""
        if not self.use_geo_channel:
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
        if self.use_vacuum_state:
            nn.init.zeros_(self.tau_raw)
        for m in (self.mlp_v_global[0], self.mlp_v_global[2],
                  self.mlp_v_local[0], self.mlp_v_local[2],
                  self.mlp_mu[0], self.mlp_mu[2],
                  self.mlp_A[0], self.mlp_A[2],
                  self.mlp_b[0], self.mlp_b[2],
                  self.mlp_L[0], self.mlp_L[2],
                  self.mlp_q_res[0], self.mlp_q_res[2],
                  self.mlp_k_res[0], self.mlp_k_res[2]):
            m._fspatial_owned = True

    def _geo_analytic(self, x_src, x_tgt, p_src, p_tir,
                      cu_seqlens_q, cu_seqlens_k):
        """构造 32 维双齐次解析对偶 (逐头深度假设) + 全局仿射/容差隐状态 (V3.1).

        Returns:
            q_ana [ΣNq, 4H], k_ana [ΣNk, 4H]  (fp32, 未乘 geo_scale)
        (GAP 上下文 ctx 仅供本函数内部 mlp_v_global/mlp_A/mlp_b/mlp_L 使用,
        不向外传递 —— 无外部消费方)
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

    def build_geo_core(self, src_geo, tgt_geo, p_src, p_tir, cu_seqlens_q, cu_seqlens_k):
        """几何 + 真空**数学核心** —— ViT 端单头包装与投影层多头包装共用的唯一实现.

        Returns (全部 fp32, 未乘 geo_scale; `use_geo_channel=False` 时前四项为 None):
            q_ana [ΣNq, 4H]  Q 侧双齐次解析对偶 [M·p̃, 1.0, −0.5 p̃ᵀM p̃] 逐头
            k_ana [ΣNk, 4H]  K 侧 [p'_x, p'_y, K_energy, 1.0] 逐头
            q_res [ΣNq, 2H] / k_res [ΣNk, 2H]   逐头几何残差
            tau_share_raw [H]  真空标度**原始值** = tau_raw · geo_scale
                (**不含 /H**: 1/H 是 ViT 端单头 192 包装的归一化, 不属于真空数学核心;
                 投影层多头包装直接使用本值, 每头独立 softmax 下 vacuum logit = tau_raw_h)

        `use_geo_bias=False` 时仅置零 K 侧几何段 (解析 + 残差), Q 侧保持 (真空配对位依赖它)。
        接口口径 (与设计书一致): `l21 = L_raw[..., 1]` 无界; `v_global` 用默认 eps;
        `ctx` 为逐段 GAP; `A: [B,2,2]` / `b: [B,2]`。
        """
        if not self.use_geo_channel:
            return None, None, None, None, None
        q_ana, k_ana = self._geo_analytic(src_geo, tgt_geo, p_src, p_tir,
                                          cu_seqlens_q, cu_seqlens_k)
        q_res = self.mlp_q_res(torch.cat([src_geo, p_src.to(src_geo.dtype)], dim=-1)).float()
        k_res = self.mlp_k_res(torch.cat([tgt_geo, p_tir.to(tgt_geo.dtype)], dim=-1)).float()
        if not self.use_geo_bias:
            k_ana = torch.zeros_like(k_ana)
            k_res = torch.zeros_like(k_res)
        if self.use_vacuum_state:
            tau_share_raw = (self.tau_raw * self.geo_scale).float()
        else:
            tau_share_raw = torch.zeros(self.disparity_heads, device=src_geo.device,
                                        dtype=torch.float32)
        return q_ana, k_ana, q_res, k_res, tau_share_raw
    # 兼容别名 (既有调用点使用下划线名)
    _build_geo_core = build_geo_core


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
    的 F_i ≪ Logit_vac 时交付坍缩为零。tau_raw ∈ R^H 逐头静态可学习基础阈值
    (无逐样本调制分支; 消融实验证明逐样本调制在 Φ_tir 坍缩区梯度饥饿, 已废弃)。

    冷启动恒等: W_proj 零初始化 → 第一步输出 ≡ x_rgb (恒等映射);
    TIR 不被修改 (公理 TIR 辅助), 由 ViT 出口统一销毁。
    """

    # 几何常量/工具在类级别转发到核心 (同一对象, 既有调用点零改动)
    ANALYTIC_HEAD_DIM = GeoVacCore.ANALYTIC_HEAD_DIM
    RESIDUAL_HEAD_DIM = GeoVacCore.RESIDUAL_HEAD_DIM
    MLP_HIDDEN = GeoVacCore.MLP_HIDDEN
    _eps_m = staticmethod(GeoVacCore._eps_m)
    build_pair_coords = staticmethod(GeoVacCore.build_pair_coords)
    _segment_gather = staticmethod(GeoVacCore._segment_gather)

    def __init__(self, hidden_dim: int = 1152, bottleneck_dim: int = 144,
                 disparity_heads: int = 8, use_geo_channel: bool = True,
                 use_vacuum_state: bool = True, use_geo_bias: bool = True,
                 out_proj_init: str = "zero", use_umf_gate: bool = False,
                 umf_logvar_hidden: int = 64):
        """out_proj_init: 出口 W_proj 初始化模式 —— "zero" (默认, ReZero 恒等冷启动纪律,
        ViT 端口径) / "xavier" (复刻对照模块的非恒等起点)。

        几何 + 真空由 `self.geo` (GeoVacCore) 持有并实现; 本算子只是它的**单头 192 包装**
        (语义 144 + 解析 32 + 残差 16 单头 Tile + 真空 packing + FA2 调用)。

        use_umf_gate: 外挂 UMFNet 置信度门控 (UmfConfidenceGate, v 的竞品机制) ——
        True 时在残差出口乘性门控 delta; 与 use_geo_channel / use_vacuum_state 正交
        (机制 PK 中 v 关、门控开, g 保持)。False (默认) 零构建零参数, 前向逐位一致。
        """
        super().__init__()
        d, h = int(bottleneck_dim), int(disparity_heads)
        assert out_proj_init in ("zero", "xavier"), f"未知 out_proj_init: {out_proj_init}"
        self._out_proj_init = str(out_proj_init)
        self.hidden_dim = hidden_dim
        self.bottleneck_dim = d
        self.disparity_heads = h
        # 外挂 UMFNet 置信度门控 (默认关闭, 零参数零代码路径)
        self.use_umf_gate = bool(use_umf_gate)
        self.umf_gate = (UmfConfidenceGate(hidden_dim=hidden_dim,
                                           logvar_hidden=umf_logvar_hidden)
                         if self.use_umf_gate else None)
        # 几何 + 真空数学核心 (唯一实现)
        self.geo = GeoVacCore(hidden_dim=hidden_dim, bottleneck_dim=bottleneck_dim,
                              disparity_heads=disparity_heads,
                              use_geo_channel=use_geo_channel,
                              use_vacuum_state=use_vacuum_state,
                              use_geo_bias=use_geo_bias)
        # 消融开关: 由下方的属性代理读写核心的同名开关 (运行期翻转同样生效)
        # ---- Step 1: 语义通道 (标准跨模态 Q/K/V 投影, Xavier) ----
        self.q_sem = nn.Linear(hidden_dim, d, bias=False)
        self.k_sem = nn.Linear(hidden_dim, d, bias=False)
        self.v_sem = nn.Linear(hidden_dim, d, bias=False)
        # ---- Step 6: 残差输出 (零初始化 → 恒等冷启动) ----
        self.out_proj = nn.Linear(d, hidden_dim, bias=False)

        self._reset_parameters()
    def _reset_parameters(self):
        """算子直属组件初始化 (几何部分由 `self.geo` 自持, 与核心同规)。

        冷启动恒等: `out_proj = 0` → delta ≡ 0 (不破坏预训练)。
        """
        for lin in (self.q_sem, self.k_sem, self.v_sem):
            nn.init.xavier_uniform_(lin.weight)
        self._init_out_proj()
        # 几何核心同样必须在此重置: meta-device / from_pretrained 缺失键路径下
        # GeoVacCore.__init__ 的初始化在 meta 张量上是空操作, 只有本函数被重新分派
        # (核心子层带 _fspatial_owned 标记 → 常规 _init_weights 会跳过) —— 漏掉这一步
        # 会让几何权重保留 meta/garbage 值 → 前向即 NaN
        self.geo._reset_parameters()
        # 外挂 UMFNet 门控同规: 容器分支被分派时连带重置 (其 Linear 另有
        # _fspatial_init 回调兜底, 此处保证容器路径一次性覆盖全部标量/Linear)
        if self.umf_gate is not None:
            self.umf_gate._reset_parameters()
        if not self.use_geo_channel:
            self.out_proj._fspatial_owned = True
            for lin in (self.q_sem, self.k_sem, self.v_sem):
                lin._fspatial_owned = True
            for lin in (self.q_sem, self.k_sem, self.v_sem):
                lin._fspatial_init = _fspatial_xavier_weight
            self.out_proj._fspatial_init = lambda m: self._init_out_proj()
            return
        # 标记直属子层 + **注册生产初始化回调**:
        # HF 的缺失键初始化路径必定访问每个未标记参数的所属子层, 但父容器可能因
        # "子层已标记"被整体跳过 (实测: _initialize_weights 访问算子即被跳过) —— 只设
        # `_fspatial_owned` 跳过标记会让这些权重在 meta-device 路径下永远不被写入。
        # `_fspatial_init` 让模型级 _init_weights 在访问子层时直接执行设计初始化。
        for m in (self.q_sem, self.k_sem, self.v_sem, self.out_proj):
            m._fspatial_owned = True
        for lin in (self.q_sem, self.k_sem, self.v_sem):
            lin._fspatial_init = _fspatial_xavier_weight
        self.out_proj._fspatial_init = lambda m: self._init_out_proj()
    def _init_out_proj(self):
        """出口 W_proj 初始化 (模式由构造参数 out_proj_init 决定; 幂等, 可重复调用)."""
        if self._out_proj_init == "xavier":
            nn.init.xavier_uniform_(self.out_proj.weight)
        else:
            nn.init.zeros_(self.out_proj.weight)

    # ---- 消融开关代理: 读写都落到几何核心 (运行期翻转与既有调用点均生效) ----

    @property
    def use_geo_channel(self) -> bool:
        return self.geo.use_geo_channel

    @use_geo_channel.setter
    def use_geo_channel(self, value: bool) -> None:
        self.geo.use_geo_channel = bool(value)

    @property
    def use_vacuum_state(self) -> bool:
        return self.geo.use_vacuum_state

    @use_vacuum_state.setter
    def use_vacuum_state(self, value: bool) -> None:
        # 真空槽位在解析段内 → 依赖几何通道 (与构造期 gating 同规)
        self.geo.use_vacuum_state = bool(value) and self.geo.use_geo_channel

    @property
    def use_geo_bias(self) -> bool:
        return self.geo.use_geo_bias

    @use_geo_bias.setter
    def use_geo_bias(self, value: bool) -> None:
        self.geo.use_geo_bias = bool(value) and self.geo.use_geo_channel

    def __getattr__(self, name):
        """几何核心的属性/子模块转发 (几何子模块与真空阈值都住在 `self.geo`).

        仅在常规查找 (nn.Module 的参数/缓冲/子模块) 失败后触发; 未启用几何通道时
        `tau_raw` / `mlp_*` 不存在 → 照常抛 AttributeError (消融语义不变)。
        """
        try:
            return super().__getattr__(name)
        except AttributeError:
            geo = self.__dict__.get("_modules", {}).get("geo")
            if geo is not None and hasattr(geo, name):
                return getattr(geo, name)
            raise


    # ---- 主前向 ----

    def _attn_delta(self, x_src, x_tgt, cu_seqlens_q, cu_seqlens_k,
                    grid_hws_q, grid_hws_k, max_seqlen_q, max_seqlen_k,
                    geo_src=None, geo_tgt=None, dropout_p: float = 0.0):
        """算子核心: 返回几何偏置 + 真空基态的**残差** delta = W_proj(out_aug[..., :d]).

        两个消费者:
          - ViT 逐层注入走 `forward` (= x_src + delta, 完整特征, 供 clone+scatter);
          - 投影层融合块走本方法 (纯 delta, 供 Pre-Norm 双残差)。
        tgt 缺失 → delta ≡ 0 (公理 2 单模态自然退化: 交互项代数注销)。

        geo_src / geo_tgt (可选旁路): 几何通道的输入来源 —— 解析对偶 (GAP 上下文 /
        极线 / 视差 / 仿射 / 容差) 与残差通道 (mlp_q_res / mlp_k_res) 全部走这一路。
        `None` → 与 x_src/x_tgt 同源, 即 ViT 端逐层注入的既有口径 (**逐位不变**)。
        投影层融合块传**未归一化**的 raw 特征 (语义通道仍用 LayerNorm 后的输入), 复刻
        DualVision baseline 出口融合块 forward 的 `src_raw/tgt_raw` 双输入源
        (该类已在本仓剥离):
        语义与 DualVision 对齐, 几何与 ViT 端算子对齐 (ViT 算子吃编码器未归一化输出)。

        dropout_p: **注意力权重级** dropout, 直接透传 FA2 的 `dropout_p` (覆盖
        192 维 tile 的全 logits); 默认 0.0 = ViT 端既有行为。CPU/eager 回退路径不支持
        非零值 —— 显式断言, 不静默忽略。
        """
        if x_tgt is None:
            return torch.zeros_like(x_src)

        src_geo = x_src if geo_src is None else geo_src
        tgt_geo = x_tgt if geo_tgt is None else geo_tgt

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
            # 几何通道一律取 src_geo/tgt_geo (旁路; 默认与 x_src/x_tgt 同源)
            p_src = self.build_pair_coords(grid_hws_q, cu_seqlens_q).to(src_geo.dtype).float()
            p_tir = self.build_pair_coords(grid_hws_k, cu_seqlens_k).to(tgt_geo.dtype).float()
            # 几何 + 真空数学核心 (与投影层多头包装同一实现; 旁路默认与语义同源)
            q_ana, k_ana, q_res, k_res, tau_share_raw = self.geo.build_geo_core(
                src_geo, tgt_geo, p_src, p_tir, cu_seqlens_q, cu_seqlens_k)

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
            # 逐头静态可学习基础阈值
            # 标度严格补偿 (任务书 §3.5): Logit_vac = mean_h(tau_raw)
            # Q 侧索引 2 = geo_scale·1.0; tau_share 自带补偿因子 → 闭环后 ≡ mean_h(tau_raw)
            # 单头 192 包装专属归一化: 核心给 tau_share_raw (不除 H), 此处除 H
            # 使 Logit_vac ≡ mean_h(tau_raw) (多头条不等价, 故 /H 不进核心)
            tau_share = (tau_share_raw / self.disparity_heads).to(dtype)  # [H]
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
                dropout_p=dropout_p,   # 权重级 dropout (ViT 端默认 0.0)
                softmax_scale=1.0 / math.sqrt(self.bottleneck_dim),  # 语义维度缩放
                causal=False,
            ).squeeze(1)
        else:
            assert dropout_p == 0.0, (
                "eager/CPU 回退路径不支持注意力 dropout (dropout_p>0): 请使用 "
                "CUDA + flash-attn 路径, 或把 dropout 置 0 —— 静默忽略会破坏对照口径")
            out_aug = self._fallback_attention(
                q_aug.squeeze(1), K_aug_packed.squeeze(1), V_aug_packed.squeeze(1),
                cu_seqlens_q, cu_k_ext, math.sqrt(self.bottleneck_dim))

        # Step 6: 残差输出 (W_proj 零初始化 → 第一步 delta = 0, 恒等映射)
        delta = self.out_proj(out_aug[..., :d])
        # Step 7 (可选): 外挂 UMFNet 置信度门控 —— delta ← delta · Conf(p), Conf 逐
        # Q (RGB) 位置、通道广播 (UMFNet Eq.8 的 P_t·(F_m − F_v) 本地化; 默认关闭,
        # 与 v 真空基态互斥使用的机制 PK 开关, 见 UmfConfidenceGate)
        if self.umf_gate is not None:
            delta = delta * self.umf_gate(x_src, x_tgt, cu_q_i32, cu_k_i32)
        return delta

    def forward(self, x_src, x_tgt, cu_seqlens_q, cu_seqlens_k,
                grid_hws_q, grid_hws_k, max_seqlen_q, max_seqlen_k,
                geo_src=None, geo_tgt=None, dropout_p: float = 0.0):
        """ViT 端逐层注入出口: 返回**更新后的完整 src 特征** (x_src + delta).

        算子契约是完整特征而非纯 delta —— 调用方以 clone + index_copy_ 散射覆盖 src 行,
        因此 tgt 缺失时必须恒等透传 x_src (返回零会清空 src 行, 破坏公理 2)。
        需要纯 delta (投影层融合块的 Pre-Norm 残差) 请用 `_attn_delta`。

        geo_src/geo_tgt/dropout_p 均为可选旁路: ViT 端不传 → 几何与语义同源、dropout 0,
        行为与既有实现逐位一致; 投影层融合块用它们复刻 DualVision 双输入源与权重级 dropout。
        """
        if x_tgt is None:
            return x_src
        return x_src + self._attn_delta(
            x_src, x_tgt, cu_seqlens_q, cu_seqlens_k,
            grid_hws_q, grid_hws_k, max_seqlen_q, max_seqlen_k,
            geo_src=geo_src, geo_tgt=geo_tgt, dropout_p=dropout_p)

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
    旧检查点中 mlp_tau.* 权重键无对应模块 (该组件已彻底移除), 在此过滤丢弃,
    否则触发 unexpected keys; tau_raw 语义为静态逐头阈值, 旧 ckpt 的
    tau_raw 数值直接沿用 (历史作用不可逆, 属预期近似)。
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
        # apply_layers 控制注入层位 (默认 "all"; 范围串 / 显式列表 / "final" 可选);
        # 注意: 以下属性必须无条件初始化 —— forward 尾部会读取
        # self.spatial_aligns (未启用算子时为 None), 缺失会 AttributeError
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
                use_umf_gate=spatial_alignment.get("use_umf_gate", False),
                umf_logvar_hidden=spatial_alignment.get("umf_logvar_hidden", 64),
                align_mode=spatial_alignment.get("align_mode", "geo"),
                umf_latent_dim=spatial_alignment.get("umf_latent_dim", 144),
            )

    def enable_spatial_alignment(self, bottleneck_dim: int = 144, apply_layers="all",
                                 disparity_heads: int = 8, use_geo_channel: bool = True,
                                 use_vacuum_state: bool = True, use_geo_bias: bool = True,
                                 use_umf_gate: bool = False,
                                 umf_logvar_hidden: int = 64,
                                 align_mode: str = "geo",
                                 umf_latent_dim: int = 144):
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
        self.align_mode = str(align_mode)
        assert self.align_mode in ("geo", "umf_uam"), f"未知 align_mode: {align_mode}"
        # "final" 模式 _inject_after 为空 → 尾部单次调用仍需 1 个 adapter
        # (forward 尾部以 layer_slot=0 取 spatial_aligns[0]; 空 ModuleList 会 IndexError)
        n_slots = len(self._inject_after) if self._inject_after else 1
        if self.align_mode == "umf_uam":
            # UMFNet UAM: 对齐槽位换成潜空间隐式对齐 (无几何/真空, 训练入口侧已强制
            # 三开关为 False; 此处兜底断言模式互斥)
            assert not (use_geo_channel or use_vacuum_state or use_geo_bias), (
                "align_mode=umf_uam 与几何通道/真空基态互斥: "
                f"use_geo_channel={use_geo_channel}, use_vacuum_state={use_vacuum_state}, "
                f"use_geo_bias={use_geo_bias}")
            self.spatial_aligns = nn.ModuleList([
                UmfUncertaintyAlignment(hidden_dim=self.hidden_dim,
                                        latent_dim=umf_latent_dim,
                                        use_umf_gate=use_umf_gate,
                                        umf_logvar_hidden=umf_logvar_hidden)
                for _ in range(n_slots)
            ]).to(device=self.final_layernorm.weight.device,
                  dtype=self.final_layernorm.weight.dtype)
        else:
            self.spatial_aligns = nn.ModuleList([
                StereoGeoAlignment(hidden_dim=self.hidden_dim,
                                   bottleneck_dim=bottleneck_dim,
                                   disparity_heads=disparity_heads,
                                   use_geo_channel=use_geo_channel,
                                   use_vacuum_state=use_vacuum_state,
                                   use_geo_bias=use_geo_bias,
                                   use_umf_gate=use_umf_gate,
                                   umf_logvar_hidden=umf_logvar_hidden)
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
        """(委托 `build_spatial_pairs`) 由 image_flags 推导 (RGB, TIR) 图像块配对。"""
        return build_spatial_pairs(num_blocks, image_flags)

    def _apply_spatial_alignment(
        self,
        hidden_states: torch.Tensor,
        grid_hws: torch.Tensor,
        cu_seqlens: torch.Tensor,
        image_flags,
        layer_slot: int = None,
        cu_list: list = None,
    ) -> torch.Tensor:
        """单向 RGB←TIR 几何偏置: RGB 块 token 作为 src 对相邻 TIR 块做一次
        立体几何交叉注意力 (语义 144 + 解析 32 + 残差 16 = 192 Tile), 出口 W_proj
        零初始化残差写回 (x_src + delta) 后散射覆盖 src 行; TIR 行与未配对行逐位不变
        (公理 2 单模态退化守恒, TIR 由 ViT 出口统一销毁)。"""
        num_blocks = grid_hws.shape[0]
        # cu_list 由 encoder.forward 显式传入 (同一 forward 内全层复用, 免逐层
        # GPU→CPU 同步); 未经 forward 直接调用本方法时就地转换
        if cu_list is None:
            cu_list = (cu_seqlens.tolist() if isinstance(cu_seqlens, torch.Tensor)
                       else list(cu_seqlens))

        src_ids, tgt_ids = build_spatial_pairs(num_blocks, image_flags)
        if not src_ids:
            return hidden_states

        op = self.spatial_aligns[layer_slot] if layer_slot is not None else self.spatial_aligns[0]
        return apply_pair_cross_alignment(op, hidden_states, grid_hws, cu_list, src_ids, tgt_ids)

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
        # CPU 拷贝仅在启用算子时生成: 逐层 .tolist() 会产生 27 次 GPU→CPU
        # 同步, 预转一次供全层复用; 未启用时不做该 device→host 同步
        cu_list = cu_seqlens.tolist() if self.spatial_aligns is not None else None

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
                    hidden_states, grid_hws, cu_seqlens, image_flags,
                    layer_slot=slot, cu_list=cu_list,
                )
                slot += 1

        if self.spatial_aligns is not None and not inject_after:
            hidden_states = self._apply_spatial_alignment(
                hidden_states, grid_hws, cu_seqlens, image_flags,
                layer_slot=0, cu_list=cu_list,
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


def build_spatial_pairs(num_blocks: int, image_flags) -> tuple:
    """由 image_flags (每个 packed 样本的图像数) 推导 (RGB, TIR) 图像块配对。

    Returns:
        (src_block_ids, tgt_block_ids): 两个 list[int], 逐对一一对应。
        未配对/单模态样本(flags != 2)不参与交互 (公理 2)。
        image_flags 为 None 时的推理启发式: 块数恰为 2 (batch=1 双图) 时视为单对。
        flags 全 0 (纯文本 batch) 不产生配对 → 该 step 全部算子无前向/无梯度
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


def apply_pair_cross_alignment(ops, hidden_states: torch.Tensor, grid_hws: torch.Tensor,
                               cu_list, src_ids, tgt_ids) -> torch.Tensor:
    """配对跨光谱交叉注意力 —— ViT 逐层注入与投影层共用的唯一实现。

    RGB 块 token 作 Q、相邻 TIR 块 token 作 K/V; ops 可为单个算子或算子序列
    (投影层多块串联): K/V 恒取原始 TIR 行 (TIR 不被修改, 公理 1), Q 流逐块更新。
    算子出口返回仿射调制后的完整 src 特征 (x_src + delta), 以 clone 散射覆盖
    src 行, TIR 行与未配对行逐位不变 (公理 2 单模态退化守恒)。
    安全规范: 禁止 hidden_states[src] += delta 的切片原位累加 (会破坏计算图,
    在梯度检查点下触发 inplace modification 报错)。
    """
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

    cu_q = torch.tensor(cu_seqlens_q, dtype=torch.int32, device=device)
    cu_k = torch.tensor(cu_seqlens_k, dtype=torch.int32, device=device)
    max_q = max(cu_list[b + 1] - cu_list[b] for b in src_ids)
    max_k = max(cu_list[b + 1] - cu_list[b] for b in tgt_ids)
    for op in (ops if isinstance(ops, (list, tuple, nn.ModuleList)) else (ops,)):
        x_src = op(
            x_src=x_src,
            x_tgt=x_tgt,
            cu_seqlens_q=cu_q,
            cu_seqlens_k=cu_k,
            grid_hws_q=grid_hws[src_ids],
            grid_hws_k=grid_hws[tgt_ids],
            max_seqlen_q=max_q,
            max_seqlen_k=max_k,
        )

    out_full = hidden_states.clone()
    out_full.index_copy_(0, src_index, x_src)
    return out_full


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


class ProjFusionFeedForward(nn.Module):
    """出口融合 FFN (DualVision 原版形态, 逐位保留).

    gated=True → SwiGLU (fc_in 出 2*inner 拆 gate/value), 否则 GELU MLP;
    Linear 用 xavier_uniform + 零 bias。标记 _fspatial_owned 复用容器
    _reset_parameters / _init_weights 的直属子 Linear 跳过通道。
    """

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


class ProjFusionGeoVacAttention(nn.Module):
    """出口融合的交叉注意力槽位 —— 窗口注意力换成"几何 + 真空"算子 (满维多头包装).

    载体 (对齐 DualVision 原版): 语义通道 = **满维 QKVO** (embed_dim → embed_dim,
    heads × hdim, 无 bias); 多头各自 softmax。每头 Tile =
    [hdim 语义 | 4 解析 + 2 残差 | 10 零补齐] = hdim + 16 维 (Tensor Core 对齐)。
    算子 (与 ViT 端共用数学核心): 几何对偶 / 逐头残差 / 真空参数全部来自
    `GeoVacCore.build_geo_core` (ViT 端 `StereoGeoAlignment` 的组合子模块) —— 同一实现,
    非克隆。每段尾部追加 1 个真空 Token,
    逐头注入解析段索引 2 (= hdim + 2; 对应 Q 侧常数 1.0), V 严格全零。
    注意力: **FA2 varlen** (与 ViT 端同一路径) —— `cu_seqlens` 段分隔 + 块级在线
    softmax + fp32 累加; 布局 `[N, H, D]` 需显式 `.contiguous()`。CPU/无 FA2 时回退
    SDPA 且**仅限单对** (B==1), 多对打包直接断言失败, 不做静默回退。
    标度: 几何项乘 geo_scale, 与语义项共享 `softmax_scale = 1/sqrt(hdim)`
    (geo_scale² / sqrt(144) = 1 → B_geo 无损还原)。
    真空标度: `tau_share_raw = tau_raw·geo_scale` **不除 H** —— 多头各自 softmax 下
    vacuum logit = tau_raw_h; /H 是 ViT 端**单头 192** 包装的归一化 (mean_h 语义),
    不属于真空数学核心。
    窗口掩码: 已整体删除 (无半径参数 / 无许可掩码 / 无掩码缓存); 满维 QKVO 保留
    (1152→1152, 与对照模块同口径);
    段分隔改由 FA2 varlen 的 `cu_seqlens` 原生完成 (与 ViT 端一致), 多对打包天然逐对独立。
    K/V 恒为原始 TIR 特征; 本槽位只返回 delta (残差由 `ProjFusionBlock` 相加)。
    """

    def __init__(self, embed_dim: int, num_heads: int = 8, bottleneck_dim: int = 144,
                 disparity_heads: int = 8, use_geo_channel: bool = True,
                 use_vacuum_state: bool = True, use_geo_bias: bool = True,
                 attn_dropout: float = 0.0, init_mode: str = "identity"):
        super().__init__()
        assert embed_dim % num_heads == 0, \
            f"embed_dim {embed_dim} 不能被 num_heads {num_heads} 整除"
        # 几何对偶按头分配: q_ana [Nq, 4*disparity_heads] → view(Nq, heads, 4)
        # 要求注意力头数 == 视差头数 (几何口径)
        assert int(num_heads) == int(disparity_heads), (
            f"几何口径要求注意力头数 == 视差头数: num_heads={num_heads} != "
            f"disparity_heads={disparity_heads}")
        self.dim = int(embed_dim)
        self.heads = int(num_heads)
        self.hdim = self.dim // self.heads              # 144 (几何口径)
        self.aligned_hdim = self.hdim + 6 + 10          # 160
        self.geo_scale = float(self.hdim ** 0.25)
        self.use_geo_channel = bool(use_geo_channel)
        self.use_vacuum_state = bool(use_vacuum_state) and self.use_geo_channel
        self.use_geo_bias = bool(use_geo_bias) and self.use_geo_channel
        self.attn_dropout = float(attn_dropout)

        # 几何 + 真空数学核心 (与 ViT 端**同一实现**, 非克隆); 本包装只消费几何输出。
        # 只持核心 → 无语义投影/出口等死参数, 无需任何冻结逻辑
        self.geo = GeoVacCore(hidden_dim=embed_dim, bottleneck_dim=bottleneck_dim,
                              disparity_heads=disparity_heads,
                              use_geo_channel=use_geo_channel,
                              use_vacuum_state=use_vacuum_state,
                              use_geo_bias=use_geo_bias)

        # 满维 QKVO (DualVision 原版形态: dim → dim, **bias=True** —— 与对照模块同口径,
        # 消融差额才干净归因到"窗口掩码 / 几何真空算子", 不混入 bias 有无)
        self.to_q = nn.Linear(embed_dim, embed_dim, bias=True)
        self.to_k = nn.Linear(embed_dim, embed_dim, bias=True)
        self.to_v = nn.Linear(embed_dim, embed_dim, bias=True)
        self.to_out = nn.Linear(embed_dim, embed_dim, bias=True)
        for m in (self.to_q, self.to_k, self.to_v, self.to_out):
            m._fspatial_owned = True    # 容器 _reset_parameters 统一负责, 跳过常规重置
            nn.init.xavier_uniform_(m.weight)
            nn.init.zeros_(m.bias)      # bias 必须零初始化 (不破坏 identity 冷启动)
        # 多头包装不消费算子自带的语义投影/出口 → **构造即冻结** (谁实例化、走哪条加载
        # 路径都默认 requires_grad=False); 容器 _reset_parameters 里另有防御性再冻结

    def forward(self, q_in: torch.Tensor, k_in: torch.Tensor,
                cu_seqlens_q, cu_seqlens_k, grid_hws_q, grid_hws_k,
                max_seqlen_q, max_seqlen_k,
                geo_src=None, geo_tgt=None) -> torch.Tensor:
        """q_in/k_in = 语义输入 (LayerNorm 后); geo_src/geo_tgt = 几何输入 (raw 旁路)."""
        dtype, device = q_in.dtype, q_in.device
        Nq, Nk = q_in.shape[0], k_in.shape[0]
        H, hdim = self.heads, self.hdim
        src_geo = q_in if geo_src is None else geo_src
        tgt_geo = k_in if geo_tgt is None else geo_tgt

        # ---- 1. 语义多头投影 [1, H, N, hdim] ----
        q_sem = self.to_q(q_in).view(1, Nq, H, hdim).transpose(1, 2)
        k_sem = self.to_k(k_in).view(1, Nk, H, hdim).transpose(1, 2)
        v_sem = self.to_v(k_in).view(1, Nk, H, hdim).transpose(1, 2)

        cu_q = cu_seqlens_q.to(dtype=torch.int32, device=device)
        cu_k = cu_seqlens_k.to(dtype=torch.int32, device=device)
        B = int(cu_q.shape[0]) - 1

        # ---- 2. 几何对偶按头分配 (数学核心与 ViT 端共用) + 10 维零补齐 ----
        if self.use_geo_channel:
            p_src = StereoGeoAlignment.build_pair_coords(grid_hws_q, cu_seqlens_q).to(dtype)
            p_tir = StereoGeoAlignment.build_pair_coords(grid_hws_k, cu_seqlens_k).to(dtype)
            q_ana, k_ana, q_res, k_res, tau_share_raw = self.geo.build_geo_core(
                src_geo, tgt_geo, p_src, p_tir, cu_seqlens_q, cu_seqlens_k)
            q_geo = torch.cat([q_ana.view(Nq, H, 4), q_res.view(Nq, H, 2)], dim=-1) \
                * self.geo_scale                                  # [Nq, H, 6]
            k_geo = torch.cat([k_ana.view(Nk, H, 4), k_res.view(Nk, H, 2)], dim=-1) \
                * self.geo_scale                                  # [Nk, H, 6]
            q_aug = torch.cat([
                q_sem, q_geo.permute(1, 0, 2).unsqueeze(0).to(dtype),
                torch.zeros(1, H, Nq, 10, dtype=dtype, device=device)], dim=-1)
            k_aug = torch.cat([
                k_sem, k_geo.permute(1, 0, 2).unsqueeze(0).to(dtype),
                torch.zeros(1, H, Nk, 10, dtype=dtype, device=device)], dim=-1)
            v_aug = torch.cat([
                v_sem, torch.zeros(1, H, Nk, 16, dtype=dtype, device=device)], dim=-1)
        else:
            # 消融模式: 纯语义多头注意力 (Tile = hdim, 无几何/真空)
            q_aug, k_aug, v_aug = q_sem, k_sem, v_sem

        # ---- 3. 真空基态: **每段各追加 1 个** Token, 逐头注入解析索引 2 (不除 H), V 全零 ----
        # 整数索引 packing (与 ViT 算子 Step 4.5 同一惯例): 真空块位于尾部, 由
        # `src = where(is_vac, (Nk-1)+cum, pos-cum)` 搬到各段末尾 —— 全程无 host 同步
        cu_k_ext = cu_k
        if self.use_vacuum_state:
            cu_k_ext = cu_k + torch.arange(B + 1, device=device, dtype=torch.int32)
            curr_dim = k_aug.shape[-1]
            Nk = k_aug.shape[2]
            k_vac = torch.zeros(1, H, B, curr_dim, dtype=dtype, device=device)
            k_vac[..., self.hdim + 2] = tau_share_raw.to(dtype).view(1, H, 1).expand(1, H, B)
            cat_k = torch.cat([k_aug, k_vac], dim=2)
            cat_v = torch.cat([v_aug, torch.zeros_like(k_vac)], dim=2)
            total = Nk + B
            vac_idx = (cu_k_ext[1:] - 1).long()
            is_vac = torch.zeros(total, dtype=torch.long, device=device)
            is_vac[vac_idx] = 1
            pos = torch.arange(total, device=device)
            cum = torch.cumsum(is_vac, 0)
            src = torch.where(is_vac.bool(), (Nk - 1) + cum, pos - cum)
            k_aug = cat_k.index_select(2, src)
            v_aug = cat_v.index_select(2, src)

        # ---- 4. 注意力: FA2 varlen —— 与 ViT 端**同一路径** (cu_seqlens 段分隔 +
        # 块级在线 softmax + fp32 累加); 无掩码、无后端重排。
        # 回退 SDPA 仅限 B==1: bool 掩码会把 SDPA 打回 math/mem_efficient 后端,
        # 失去在线 softmax 稳定化, 多对打包下会 NaN —— 故 B>1 时硬断言而不是静默回退。
        if flash_attn_varlen_func is not None and q_aug.is_cuda:
            q_flat = q_aug.squeeze(0).transpose(0, 1).contiguous()   # [Nq, H, D]
            k_flat = k_aug.squeeze(0).transpose(0, 1).contiguous()   # [Nk_ext, H, D]
            v_flat = v_aug.squeeze(0).transpose(0, 1).contiguous()
            out = flash_attn_varlen_func(
                q=q_flat, k=k_flat, v=v_flat,
                cu_seqlens_q=cu_q,          # int32, 不含真空
                cu_seqlens_k=cu_k_ext,      # int32, 含真空 (+1/段)
                max_seqlen_q=int(max_seqlen_q),
                max_seqlen_k=int(max_seqlen_k) + (1 if self.use_vacuum_state else 0),
                dropout_p=self.attn_dropout if self.training else 0.0,
                softmax_scale=1.0 / math.sqrt(self.hdim),
                causal=False,
            )                                        # [Nq, H, D]
            out = out.transpose(0, 1).unsqueeze(0)   # [1, H, Nq, D]
        else:
            assert B == 1, (
                "CPU/无 FA2 回退路径不支持多对打包 (B>1): bool 掩码会把 SDPA 打回 "
                "math/mem_efficient 后端, 失去在线 softmax 稳定化 —— 请使用 CUDA + flash-attn")
            out = F.scaled_dot_product_attention(
                q_aug, k_aug, v_aug, attn_mask=None,
                dropout_p=self.attn_dropout if self.training else 0.0,
                scale=1.0 / math.sqrt(self.hdim), is_causal=False,
            )   # [1, H, Nq, curr_dim]

        # ---- 5. 切片取前 hdim 维纯语义输出 → 回投影 (残差由 Block 相加) ----
        out = out[..., :hdim].transpose(1, 2).reshape(Nq, self.dim)
        return self.to_out(out)
class ProjUmfUamAttention(nn.Module):
    """投影层 **UAM** 注意力槽位 (DualVision 底座内的跨模态对齐; 只返回 delta).

    与 `ProjFusionGeoVacAttention` 同签名 (ProjFusionBlock 调用零改动), 用 UAM
    潜空间隐式对齐替代几何+真空: 语义通道取 Pre-Norm 后的输入, 对齐通道取
    raw 特征 (geo_src/geo_tgt, 与 ViT 端 UAM 吃编码器原始输出同口径)。

    参数远轻于几何槽位 (≈1.3M vs 25M/块, 满维 QKVO 不参与) —— 这是 UMFNet
    真实机制属性, 延迟/参数量照报, 不做参数对齐注水。
    KL 项透传 `uam.pop_kl_terms()`; block 级 CGM 门控 (use_umf_gate) 由
    ProjFusionBlock 统一实现 (attn_out · Conf), 本槽位不重复挂。
    """

    def __init__(self, embed_dim: int, latent_dim: int = 144,
                 attn_dropout: float = 0.0):
        super().__init__()
        self.dim = int(embed_dim)
        self.attn_dropout = float(attn_dropout)
        self.uam = UmfUamCore(hidden_dim=embed_dim, latent_dim=latent_dim)
        self._reset_parameters()

    def _reset_parameters(self):
        self.uam._reset_parameters()

    def pop_kl_terms(self):
        return self.uam.pop_kl_terms()

    def forward(self, x_src, x_tgt, cu_seqlens_q=None, cu_seqlens_k=None,
                grid_hws_q=None, grid_hws_k=None,
                max_seqlen_q=None, max_seqlen_k=None,
                geo_src=None, geo_tgt=None, dropout_p: float = 0.0):
        """返回 delta [Nq, D] (残差由 ProjFusionBlock 相加)."""
        src = x_src if geo_src is None else geo_src
        tgt = x_tgt if geo_tgt is None else geo_tgt
        if tgt is None:
            return torch.zeros_like(src)
        delta, _ = self.uam(src, tgt, cu_seqlens_q, cu_seqlens_k,
                            max_seqlen_q, max_seqlen_k)
        return delta


class ProjFusionBlock(nn.Module):
    """Pre-Norm 出口融合块 (DualVision 原版形态, 恰好两个残差):

      1) q = q + Dropout(GeoVacAttn(LN(q), LN(k)))   ← 窗口注意力已换为 ViT 同构算子
      2) q = q + Dropout(FFN(LN(q)))

    K/V 恒为原始 TIR 特征 (块间不更新, 与 DualVision 原版一致)。

    dropout 分工 (与 baseline 同名同位置/同语义):
      - `attn_dropout` → 注意力**权重级** dropout (透传算子 FA2 `dropout_p`,
        覆盖 192 维 Tile 全 logits; baseline 路线覆盖其 160 维 tile);
      - `resid_dropout` → `drop_resid_attn` + `drop_resid_ffn` (两个残差各一次);
      - `ffn_dropout`   → `ProjFusionFeedForward.drop` (FFN 内部)。
    """

    def __init__(self, embed_dim: int, num_heads: int = 8, bottleneck_dim: int = 144,
                 disparity_heads: int = 8, use_geo_channel: bool = True,
                 use_vacuum_state: bool = True, use_geo_bias: bool = True,
                 attn_dropout: float = 0.0, resid_dropout: float = 0.0,
                 ffn_mult: float = 4.0, ffn_dropout: float = 0.0,
                 ffn_gated: bool = True, use_umf_gate: bool = False,
                 umf_logvar_hidden: int = 64, attn_mode: str = "geo",
                 umf_latent_dim: int = 144):
        super().__init__()
        assert attn_mode in ("geo", "umf_uam"), f"未知 attn_mode: {attn_mode}"
        self.attn_mode = str(attn_mode)
        self.norm_q_attn = nn.LayerNorm(embed_dim)
        self.norm_q_ffn = nn.LayerNorm(embed_dim)
        self.norm_kv = nn.LayerNorm(embed_dim)

        if self.attn_mode == "umf_uam":
            # UMFNet 无几何/真空: 与 g/v 互斥 (训练入口侧已强制置 False, 此处兜底断言)
            assert not (use_geo_channel or use_vacuum_state or use_geo_bias), (
                "attn_mode=umf_uam 与几何通道/真空基态互斥: "
                f"use_geo_channel={use_geo_channel}, use_vacuum_state={use_vacuum_state}, "
                f"use_geo_bias={use_geo_bias}")
            self.attn = ProjUmfUamAttention(
                embed_dim=embed_dim, latent_dim=umf_latent_dim,
                attn_dropout=attn_dropout)
        else:
            self.attn = ProjFusionGeoVacAttention(
                embed_dim=embed_dim, num_heads=num_heads, bottleneck_dim=bottleneck_dim,
                disparity_heads=disparity_heads, use_geo_channel=use_geo_channel,
                use_vacuum_state=use_vacuum_state, use_geo_bias=use_geo_bias,
                attn_dropout=attn_dropout)
        self.drop_resid_attn = nn.Dropout(resid_dropout)
        self.ffn = ProjFusionFeedForward(embed_dim, mult=ffn_mult,
                                         dropout=ffn_dropout, gated=ffn_gated)
        self.drop_resid_ffn = nn.Dropout(resid_dropout)
        # 外挂 UMFNet 置信度门控 (逐块独立实例, 默认关闭零构建): 门控跨模态注意力
        # 残差 attn_out, FFN 残差不门控 (融合底座本体, 非注入路径)
        self.use_umf_gate = bool(use_umf_gate)
        self.umf_gate = (UmfConfidenceGate(hidden_dim=embed_dim,
                                           logvar_hidden=umf_logvar_hidden)
                         if self.use_umf_gate else None)

    def forward(self, q: torch.Tensor, k: torch.Tensor,
                cu_seqlens_q, cu_seqlens_k, grid_hws_q, grid_hws_k,
                max_seqlen_q, max_seqlen_k) -> torch.Tensor:
        attn_out = self.attn(
            self.norm_q_attn(q), self.norm_kv(k),          # 语义通道: Pre-Norm 后
            geo_src=q, geo_tgt=k,                          # 几何通道: 未归一化 raw
            cu_seqlens_q=cu_seqlens_q, cu_seqlens_k=cu_seqlens_k,
            grid_hws_q=grid_hws_q, grid_hws_k=grid_hws_k,
            max_seqlen_q=max_seqlen_q, max_seqlen_k=max_seqlen_k)
        # 外挂 UMFNet 置信度门控: 注入残差 ← attn_out · Conf(p) (Conf 由块输入
        # q/k 计算, TIR 侧按配对段聚合; 对应 UMFNet Eq.8 的 P_t·(F_m − F_v)
        # 本地化; 默认关闭逐位一致)
        if self.umf_gate is not None:
            attn_out = attn_out * self.umf_gate(q, k, cu_seqlens_q, cu_seqlens_k)
        q = q + self.drop_resid_attn(attn_out)
        q = q + self.drop_resid_ffn(self.ffn(self.norm_q_ffn(q)))
        return q


class ProjFusionAlignment(nn.Module):
    """投影层跨光谱融合容器 (DualVision 出口融合底座形态).

    n_blocks 个 Pre-Norm 块串联, K/V 恒为原始 TIR 特征; 出口返回**更新后的 RGB 特征**
    (x_src + Σdelta), 由调用方以 clone + index_copy_ 散射 (与 ViT 逐层注入同一函数
    `apply_pair_cross_alignment`)。调用签名与 `StereoGeoAlignment` 一致, 可直接作为
    算子插槽使用。

    init_mode:
      "identity" (默认): 块内算子出口 out_proj 与 FFN 出口零初始化 → 残差恒等冷启动
        (与 ViT 端算子同一纪律);
      "xavier": 复刻 DualVision 原版 (依赖残差近似直通, 出口不全零)。
    _sanitize 口径 (与 DualVision 出口融合容器逐条一致, 已按源码核对):
      - 位置: 入口对 `x_src` / `x_tgt` 各一次 + **每个 block 输出各一次** (跨块安全网);
      - `x_tgt` 只净化一次, 全部 block 复用同一份净化后张量 (K/V 恒取原始 TIR, 只读);
      - 静默: NaN→0, ±Inf→±clamp, 不打日志/不抛异常 (坏 token 交付零, 与真空基态语义一致);
      - 钳制幅值 `±1e4` (`DEFAULT_INPUT_CLAMP`): "表达上限换数值安全" 的取舍 —— 正常
        训练幅值远小于此、钳制惰性, 但若某 block 合法需要 1e5 量级输出会被削平;
      - 作用范围: 只覆盖 block 的输入与输出, **不触及 block 内部残差** (注意力/FFN 残差
        内部的 `q` 保持原值, Q 流主干不经此路径);
      - 代价: `x.float() → … → x.to(dtype)` 每块两次 dtype 往返 (bf16 下非惰性; 正常幅值里
        `nan_to_num`/`clamp` 本身惰性)。
    TIR 对基座是分布外模态, 出口特征可能达到 bf16 溢出量级 (基线路径直接销毁 TIR 行,
    风险从未暴露; 融合是首个消费方), 故保留这条安全网。

    每块参数: 满维 QKVO 5,313,024 (= 4×(1152²+1152), 含 bias, 与对照模块同口径)
    + GeoVacCore 4,006,170 + SwiGLU FFN 15,935,616 + 3×LayerNorm 6,912 = 25,261,722;
    n_blocks=3 容器 = 75,785,166 —— 与 DualVision 全量**完全相等**。
    注: 几何核心 `GeoVacCore` 只含几何子模块与真空阈值, 与 `StereoGeoAlignment` 的几何
    部分逐位同一实现; 本包装不持有语义投影/出口, **无任何未使用参数** (无需冻结逻辑)。
    """

    DEFAULT_INPUT_CLAMP = 1.0e4

    def __init__(self, hidden_dim: int, n_blocks: int = 3, num_heads: int = 8,
                 bottleneck_dim: int = 144, disparity_heads: int = 8,
                 use_geo_channel: bool = True, use_vacuum_state: bool = True,
                 use_geo_bias: bool = True, init_mode: str = "identity",
                 attn_dropout: float = 0.1, resid_dropout: float = 0.1,
                 ffn_dropout: float = 0.1, ffn_mult: float = 4.0, ffn_gated: bool = True,
                 use_umf_gate: bool = False, umf_logvar_hidden: int = 64,
                 attn_mode: str = "geo", umf_latent_dim: int = 144):
        super().__init__()
        assert init_mode in ("identity", "xavier"), f"未知 init_mode: {init_mode}"
        assert attn_mode in ("geo", "umf_uam"), f"未知 attn_mode: {attn_mode}"
        self.init_mode = init_mode
        self.attn_mode = str(attn_mode)
        self.hidden_dim = int(hidden_dim)
        self.blocks = nn.ModuleList([
            ProjFusionBlock(
                embed_dim=hidden_dim, num_heads=num_heads, bottleneck_dim=bottleneck_dim,
                disparity_heads=disparity_heads, use_geo_channel=use_geo_channel,
                use_vacuum_state=use_vacuum_state, use_geo_bias=use_geo_bias,
                attn_dropout=attn_dropout, resid_dropout=resid_dropout,
                ffn_mult=ffn_mult, ffn_dropout=ffn_dropout, ffn_gated=ffn_gated,
                use_umf_gate=use_umf_gate, umf_logvar_hidden=umf_logvar_hidden,
                attn_mode=self.attn_mode, umf_latent_dim=umf_latent_dim)
            for _ in range(max(int(n_blocks), 1))
        ])
        self._reset_parameters()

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

    def _reset_parameters(self):
        """容器级初始化 (对齐 ViT 端容器纪律): from_pretrained 走 meta-device 低内存
        加载时 __init__ 的初始化在 meta 张量上是空操作, 缺失键仅派发本函数, 因此全部
        融合参数必须在此重置, 否则保留 meta/garbage 值 → 前向即 NaN。"""
        for blk in self.blocks:
            if blk.attn_mode == "geo":
                # 满维 QKVO: to_q/to_k/to_v 带 _fspatial_owned 跳过标记 → 常规 _init_weights
                # 不会碰它们, 必须在此显式重置, 否则 meta-device/from_pretrained 缺失键路径下
                # 保留 torch.empty 脏显存 (1e31/NaN) → 前向即 NaN (to_out 由下方 init_mode 处理)
                for m in (blk.attn.to_q, blk.attn.to_k, blk.attn.to_v):
                    nn.init.xavier_uniform_(m.weight)
                    nn.init.zeros_(m.bias)
                    m._fspatial_init = _fspatial_qkv_init
                # 算子本体 (与 ViT 端容器同规: 直接调用其生产初始化)
                blk.attn.geo._reset_parameters()
            else:
                # UAM 槽位: 生产初始化 (潜高斯头/融合头 xavier + 出口零初始化)
                blk.attn.uam._reset_parameters()
            # 外挂 UMFNet 门控 (逐块独立): 容器分支连带重置 (标量 + Linear 全覆盖)
            if blk.umf_gate is not None:
                blk.umf_gate._reset_parameters()
            # 融合底座: FFN + LayerNorm
            nn.init.xavier_uniform_(blk.ffn.fc_in.weight)
            nn.init.zeros_(blk.ffn.fc_in.bias)
            nn.init.xavier_uniform_(blk.ffn.fc_out.weight)
            nn.init.zeros_(blk.ffn.fc_out.bias)
            for ln in (blk.norm_q_attn, blk.norm_q_ffn, blk.norm_kv):
                nn.init.ones_(ln.weight)
                nn.init.zeros_(ln.bias)
            blk.ffn.fc_in._fspatial_init = _fspatial_xavier_zero_bias
        if self.init_mode == "identity":
            # 两条残差出口零初始化 → 初始输出逐位等于输入
            # (注意力槽位 to_out + FFN fc_out; 算子内部 out_proj 由 out_proj_init="zero" 负责)
            # UAM 槽位无 to_out (对齐映射 out_proj 已在 uam._reset_parameters 中零初始化)
            for blk in self.blocks:
                if blk.attn_mode == "geo":
                    nn.init.zeros_(blk.attn.to_out.weight)
                    nn.init.zeros_(blk.attn.to_out.bias)
                    blk.attn.to_out._fspatial_init = _fspatial_zero_exit
                nn.init.zeros_(blk.ffn.fc_out.weight)
                nn.init.zeros_(blk.ffn.fc_out.bias)
                blk.ffn.fc_out._fspatial_init = _fspatial_zero_exit
        else:
            # xavier: 复刻 DualVision 原版 (残差出口离开零点; bias 仍零初始化)
            for blk in self.blocks:
                if blk.attn_mode == "geo":
                    nn.init.xavier_uniform_(blk.attn.to_out.weight)
                    nn.init.zeros_(blk.attn.to_out.bias)
                    # 出口 Linear 带 bias (bias=True) → 回调必须是 xavier+零 bias,
                    # 否则 meta 路径下 bias 保留脏显存 (与 2026-09-27 NaN 事故同源)
                    blk.attn.to_out._fspatial_init = _fspatial_xavier_zero_bias
                else:
                    # UAM 槽位: xavier 模式下对齐映射出口离开零点 (复刻非恒等起点口径)
                    nn.init.xavier_uniform_(blk.attn.uam.out_proj.weight)
                    nn.init.zeros_(blk.attn.uam.out_proj.bias)
                    blk.attn.uam.out_proj._fspatial_init = _fspatial_xavier_zero_bias
                blk.ffn.fc_out._fspatial_init = _fspatial_xavier_zero_bias
        # xavier 模式无需在此覆盖算子出口: `StereoGeoAlignment(out_proj_init="xavier")`
        # 由构造参数持有该模式, _reset_parameters 重复调用亦幂等且与遍历顺序无关

    def forward(self, x_src, x_tgt, cu_seqlens_q, cu_seqlens_k,
                grid_hws_q, grid_hws_k, max_seqlen_q, max_seqlen_k):
        # 公理 2: 单模态自然退化守恒 —— tgt 缺失时恒等透传 (算子契约 = 完整 src 特征)
        if x_tgt is None:
            return x_src
        out = self._sanitize(x_src)
        tgt = self._sanitize(x_tgt)   # K/V 恒取原始 TIR (只读, 块间不更新)
        for blk in self.blocks:
            out = blk(out, tgt, cu_seqlens_q, cu_seqlens_k,
                      grid_hws_q, grid_hws_k, max_seqlen_q, max_seqlen_k)
            # 跨块再净化 (安全网): 残差流逐块累积不经钳制, 正常幅值为惰性操作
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
        if isinstance(module, ProjFusionAlignment):
            module._reset_parameters()
            return
        if isinstance(module, StereoGeoAlignment):
            module._reset_parameters()
            return
        if isinstance(module, GeoVacCore):
            # 几何核心单独被分派时也要走生产初始化 (组合式: 与算子无继承关系;
            # 算子已覆盖其内部的 core, 本分支服务于独立分派/外部直接持有核心的场景)
            module._reset_parameters()
            return
        if isinstance(module, UmfConfidenceGate):
            # 外挂 UMFNet 置信度门控单独被分派时走生产初始化 (标量 fill_ +
            # Linear xavier; 其 Linear 的 _fspatial_init 回调为子层路径兜底)
            module._reset_parameters()
            return
        if isinstance(module, UmfUamCore):
            # UAM 数学核心 (组合子模块; 包装已覆盖, 本分支服务独立分派场景)
            module._reset_parameters()
            return
        if isinstance(module, UmfUncertaintyAlignment):
            # UAM ViT 包装: 核心 + (可选)门控连带重置
            module._reset_parameters()
            return
        if isinstance(module, ProjUmfUamAttention):
            # 投影层 UAM 槽位: 生产初始化
            module._reset_parameters()
            return
        std = 0.02
        if isinstance(module, (nn.Linear, nn.Conv1d, nn.Conv2d, nn.Conv3d,
                               nn.ConvTranspose1d, nn.ConvTranspose2d)):
            # 生产初始化回调优先: HF 缺失键路径必定访问子层, 但父容器可能被整体跳过 ——
            # 回调保证算子/容器直属 Linear 的设计初始化在任何遍历顺序下都生效
            _init_fn = getattr(module, "_fspatial_init", None)
            if _init_fn is not None:
                _init_fn(module)
                return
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
        # 投影层跨光谱融合 (ViT 出口 → patch_merger → mlp1 通路): DualVision 出口融合
        # 底座 (Pre-Norm + 双残差 + SwiGLU FFN + dropout) + ViT 同构几何/真空算子槽位;
        # 由 config 键 projection_alignment 控制, 缺省关闭 (关闭时零构建/零参数)
        self.projection_fusion = None
        projection_cfg = getattr(config, "projection_alignment", None)
        if isinstance(projection_cfg, dict) and projection_cfg.get("enable", False):
            self.enable_projection_alignment(**{
                k: v for k, v in projection_cfg.items() if k != "enable"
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
                                 use_vacuum_state: bool = True, use_geo_bias: bool = True,
                                 use_umf_gate: bool = False,
                                 umf_logvar_hidden: int = 64,
                                 align_mode: str = "geo",
                                 umf_latent_dim: int = 144):
        """加载后动态启用几何偏置算子 (与 config 键 spatial_alignment 等效)"""
        self.encoder.enable_spatial_alignment(
            bottleneck_dim=bottleneck_dim, apply_layers=apply_layers,
            disparity_heads=disparity_heads, use_geo_channel=use_geo_channel,
            use_vacuum_state=use_vacuum_state, use_geo_bias=use_geo_bias,
            use_umf_gate=use_umf_gate, umf_logvar_hidden=umf_logvar_hidden,
            align_mode=align_mode, umf_latent_dim=umf_latent_dim,
        )

    def enable_projection_alignment(self, n_blocks: int = 3, num_heads: int = 8,
                                    bottleneck_dim: int = 144,
                                    disparity_heads: int = 8, use_geo_channel: bool = True,
                                    use_vacuum_state: bool = True, use_geo_bias: bool = True,
                                    init_mode: str = "identity", attn_dropout: float = 0.1,
                                    resid_dropout: float = 0.1, ffn_dropout: float = 0.1,
                                    ffn_mult: float = 4.0, ffn_gated: bool = True,
                                    use_umf_gate: bool = False,
                                    umf_logvar_hidden: int = 64,
                                    attn_mode: str = "geo",
                                    umf_latent_dim: int = 144,
                                    umf_kl_weight: float = 0.0):
        """启用投影层跨光谱融合 (ViT 出口 → patch_merger → mlp1 通路).

        底座保持 DualVision 出口融合形态: n_blocks 个 Pre-Norm 块 (双残差 + gated SwiGLU
        FFN + dropout), K/V 恒取原始 TIR 特征, identity 冷启动 (残差出口零初始化)。
        每个块的交叉注意力槽位被替换为 ViT 端同构的几何 + 真空实现 (复用组合式几何核心
        `GeoVacCore`, 与 `StereoGeoAlignment` 的几何部分同一份代码): 每头 160 维 Tile、
        FA2 原生 GEMM 求导、真空基态标度闭环 (Logit_vac ≡ mean_h(tau_raw)) —— 窗口掩码
        与 1152 维冗余 QKVO 一并移除。

        `umf_kl_weight`: 仅作**字典展开兼容形参**接收 (配置字典含该键时
        `__init__` 以 `**dict` 展开调用); 权重本身由损失钩子
        `_umf_kl_weight()` 从 vision_config 字典读取, 构造器不消费。
        `attn_mode="umf_uam"` 时槽位换成 UAM (见 `ProjUmfUamAttention`), 与 g/v 互斥。
        """
        ref = self.encoder.final_layernorm
        self.projection_fusion = ProjFusionAlignment(
            hidden_dim=self.encoder.hidden_dim,
            n_blocks=n_blocks,
            num_heads=num_heads,
            bottleneck_dim=bottleneck_dim,
            disparity_heads=disparity_heads,
            use_geo_channel=use_geo_channel,
            use_vacuum_state=use_vacuum_state,
            use_geo_bias=use_geo_bias,
            init_mode=init_mode,
            attn_dropout=attn_dropout,
            resid_dropout=resid_dropout,
            ffn_dropout=ffn_dropout,
            ffn_mult=ffn_mult,
            ffn_gated=ffn_gated,
            use_umf_gate=use_umf_gate,
            umf_logvar_hidden=umf_logvar_hidden,
            attn_mode=attn_mode,
            umf_latent_dim=umf_latent_dim,
        ).to(device=ref.weight.device, dtype=ref.weight.dtype)

    def _apply_projection_alignment(
        self, hidden_states: torch.Tensor, grid_hws: torch.Tensor, image_flags
    ) -> torch.Tensor:
        """投影层跨光谱融合: 编码器出口 (final_layernorm 之后) 与 patch_merger 之前,
        对每个 RGB/TIR 配对跑一次融合块 (RGB 为 Q, TIR 为 K/V); TIR 行原样透传, 随后仍由
        `_drop_tir_streams` 统一销毁 —— 下游交付布局与路线 B 逐位一致。
        配对/散射走 `apply_pair_cross_alignment` (与 ViT 逐层注入同一函数)。
        """
        if self.projection_fusion is None:
            return hidden_states
        if not torch.is_tensor(grid_hws):
            grid_hws = torch.as_tensor(grid_hws)
        num_blocks = grid_hws.shape[0]
        lengths = grid_hws[:, 0] * grid_hws[:, 1]
        cu = torch.cat((
            torch.zeros(1, device=grid_hws.device, dtype=grid_hws.dtype),
            lengths.cumsum(dim=0, dtype=grid_hws.dtype),
        ))
        cu_list = cu.tolist()   # 单次调用 → 每次前向一次 GPU→CPU, 无逐层放大
        src_ids, tgt_ids = build_spatial_pairs(num_blocks, image_flags)
        if not src_ids:
            return hidden_states
        return apply_pair_cross_alignment(
            self.projection_fusion, hidden_states, grid_hws, cu_list, src_ids, tgt_ids
        )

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
        if self.projection_fusion is not None:
            # 投影层跨光谱融合 (ViT 出口→patch_merger→mlp1 通路): 在 TIR 流销毁之前
            # 再交付一次配对融合, 交付布局不变
            hidden_states = self._apply_projection_alignment(
                hidden_states, grid_hws, image_flags
            )
        if self.single_stream_exit:
            # 路线 B: 出口只交付融合后的可见光单流 (TIR token 就地销毁)
            hidden_states, grid_hws = self._drop_tir_streams(
                hidden_states, grid_hws, image_flags
            )
        hidden_states = patch_merger(
            hidden_states, grid_hws, merge_kernel_size=self.merge_kernel_size
        )
        return hidden_states
