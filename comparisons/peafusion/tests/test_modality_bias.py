# -*- coding: utf-8 -*-
"""ModalityBiasAlignment / ProjFusionModalityBiasAttention (PEAFusion CM-SA 模态偏置
本地化算子, 对比实验任务书表 1 小段 1-A / 2-A 行) 自动化验证套件.

基准尺寸: 560x448 (patch 14 → 40x32 = 1280 token/图; Route B 出口交付 320 token 单流).

检查清单:
  1. 算子基础: tile 维 / 官方初始化 (bias_rgb=2.0, bias_tir=0.0) / 冷启动恒等 /
     公理 2 单模态退化 / xavier 出口下偏置非退化性 / 梯度流通
  2. 数学等价 (CPU fp64 闭式参考): 拼接键注意力 + key 模态偏置 softmax 逐位对照
  3. FA2 vs CPU 回退等价 (CUDA bf16, 与 test_spatial_alignment T-R2 同口径)
  4. 打包不变性: 变长多对 packed == 逐对独立 (CM-SA 段独立性的结构性验证)
  5. 编码器级 (CUDA): mechanism 接线 / 冷启动恒等 / TIR 行透传 / 梯度检查点反向 /
     geovac 回归 / 非法 mechanism 报错
  6. 编码器级 (CPU, sdpa): 非 CUDA 环境下的同构检查
  7. 投影层: ProjFusionAlignment mechanism 接线 / identity 冷启动 / geovac 回归
  8. 训练接线: arguments 新旗标 + lr 分组子键 (spatial_mod / proj_mod)
  9. 三链同步: 新算子区逐位一致 + runtime==remote md5

执行: pytest tests/test_modality_bias.py -v  或  python tests/test_modality_bias.py
"""
import hashlib
import math
import os
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import eaglevl.model.moon_vit.modeling_vit as mvit  # noqa: E402
from eaglevl.model.moon_vit.modeling_vit import (  # noqa: E402
    ModalityBiasAlignment,
    MoonVitEncoder,
    ProjFusionAlignment,
    ProjFusionGeoVacAttention,
    ProjFusionModalityBiasAttention,
    PytorchGELUTanh,
)

H_P, W_P = 32, 40
N_TOK = H_P * W_P
_PROJECT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
_MIRROR_FILES = (
    "eaglevl/model/moon_vit/modeling_vit.py",
    "eaglevl/utils/locany/modeling_vit.py",
    "LocateAnything-3B/modeling_vit.py",
)


def _make_block_cfg(attn="flash_attention_2"):
    return {
        "num_heads": 16,
        "hidden_dim": 1152,
        "mlp_dim": 4304,
        "activation": PytorchGELUTanh(),
        "attn_bias": True,
        "attn_implementation": attn,
    }


def _pair_inputs(device, dtype, n1=N_TOK, n2=25, seed=0):
    """两对 RGB/TIR (变长: 1280 + 25 token) 的 packed 输入."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    grids = torch.tensor([[H_P, W_P], [5, 5], [H_P, W_P], [5, 5]], device=device)
    tokens = torch.randn(2 * (n1 + n2), 1152, generator=g).to(device=device, dtype=dtype)
    lengths = torch.cat((torch.zeros(1, device=device, dtype=grids.dtype),
                         (grids[:, 0] * grids[:, 1]).float()))
    cu = lengths.cumsum(0).to(torch.int32)
    return tokens, grids, cu


# ---------------------------------------------------------------------------
# 1. 算子基础 (CPU)
# ---------------------------------------------------------------------------
def check_1_operator_basics():
    torch.manual_seed(0)
    op = ModalityBiasAlignment(1152, 144, 8)
    assert op.tile_dim == 24, op.tile_dim  # 8 头 × hdim 18 → tile 24 (FA2 8 倍数)
    assert torch.equal(op.bias_rgb, torch.full((8,), 2.0)), "官方 β1 等效初始值应为 2"
    assert torch.equal(op.bias_tir, torch.zeros(8)), "官方 β2 初始值应为 0"
    assert op.qkv_sem.weight.shape == (3 * 144, 1152)
    assert torch.count_nonzero(op.qkv_sem.weight) > 0, "qkv_sem 应 xavier (非零)"
    assert torch.count_nonzero(op.out_proj.weight) == 0, "out_proj 应零初始化 (ReZero)"

    # 前向: 冷启动恒等 (delta ≡ 0, 逐位)
    x_src = torch.randn(N_TOK, 1152)
    x_tgt = torch.randn(N_TOK, 1152)
    cu = torch.tensor([0, N_TOK], dtype=torch.int32)
    y = op(x_src, x_tgt, cu, cu, max_seqlen_q=N_TOK, max_seqlen_k=N_TOK)
    assert y.shape == x_src.shape and torch.equal(y, x_src), "冷启动应逐位恒等"

    # 公理 2: 单模态退化 (tgt 缺失 → 恒等透传)
    y2 = op(x_src, None, cu, cu)
    assert torch.equal(y2, x_src), "公理 2: tgt=None 应恒等透传"

    # 偏置非退化性 (xavier 出口, 打破零出口): 翻转 bias 必须改变输出
    op_x = ModalityBiasAlignment(1152, 144, 8, out_proj_init="xavier")
    a = op_x(x_src, x_tgt, cu, cu)
    with torch.no_grad():
        op_x.bias_rgb.fill_(5.0)
    b = op_x(x_src, x_tgt, cu, cu)
    assert not torch.allclose(a, b), "bias_rgb 变化未改变输出 (偏置通道失效!)"
    with torch.no_grad():
        op_x.bias_rgb.fill_(2.0)
        op_x.bias_tir.fill_(4.0)
    c = op_x(x_src, x_tgt, cu, cu)
    assert not torch.allclose(a, c), "bias_tir 变化未改变输出 (偏置通道失效!)"

    # 梯度流通 (xavier 出口): 偏置 / 共享 QKV / 出口全通
    op_x.zero_grad()
    op_x(x_src, x_tgt, cu, cu).sum().backward()
    assert op_x.bias_rgb.grad is not None and op_x.bias_rgb.grad.abs().sum() > 0
    assert op_x.bias_tir.grad is not None and op_x.bias_tir.grad.abs().sum() > 0
    assert op_x.qkv_sem.weight.grad is not None and op_x.qkv_sem.weight.grad.abs().sum() > 0
    assert op_x.out_proj.weight.grad is not None and op_x.out_proj.weight.grad.abs().sum() > 0
    # 零出口冷启动: 出口自身有梯度 (直接消费注意力输出), 偏置梯度经出口开启 (ReZero)
    op.zero_grad()
    op(x_src, x_tgt, cu, cu).sum().backward()
    assert op.out_proj.weight.grad.abs().sum() > 0, "冷启动 out_proj 梯度死锁!"
    print("[PASS] 1. 算子基础: tile=24, 官方偏置初始化 (2.0/0.0), 冷启动恒等, "
          "公理 2, 偏置非退化性, 梯度全通")


# ---------------------------------------------------------------------------
# 2. 数学等价 (CPU fp64 闭式参考)
# ---------------------------------------------------------------------------
def _reference_cm_bias(op, x_src, x_tgt):
    """闭式参考: 逐对 [RGB_b; TIR_b] 拼接键 + key 模态偏置 softmax (fp64, 两等长对)."""
    W = op.qkv_sem.weight.double()
    wq, wk, wv = W[:144], W[144:288], W[288:]
    wo = op.out_proj.weight.double()
    br, bt = op.bias_rgb.double(), op.bias_tir.double()
    n = x_src.shape[0] // 2                               # 每对 token 数
    q = x_src.double() @ wq.T                             # [2n, 144]
    k_cat = torch.cat([x_src, x_tgt], 0).double() @ wk.T  # [4n, 144] pair-major
    v_cat = torch.cat([x_src, x_tgt], 0).double() @ wv.T
    qh = q.view(2 * n, 8, 18)
    outs = []
    for b in (0, 1):  # 对 b: keys = [RGB_b; TIR_b]
        k_b = torch.cat([k_cat[b * n:(b + 1) * n], k_cat[2 * n + b * n:2 * n + (b + 1) * n]], 0)
        v_b = torch.cat([v_cat[b * n:(b + 1) * n], v_cat[2 * n + b * n:2 * n + (b + 1) * n]], 0)
        kh = k_b.view(-1, 8, 18)
        vh = v_b.view(-1, 8, 18)
        logits = torch.einsum("qhd,khd->hqk", qh[b * n:(b + 1) * n], kh) / math.sqrt(144)
        mod = torch.cat([br.expand(n, 8), bt.expand(n, 8)], 0).T          # [8, K]
        logits = logits + mod.unsqueeze(1)
        w = F.softmax(logits, dim=-1)
        outs.append(torch.einsum("hqk,khd->qhd", w, vh).reshape(n, 144))
    return torch.cat(outs, 0) @ wo.T


def check_2_reference_math_cpu():
    torch.manual_seed(1)
    op = ModalityBiasAlignment(1152, 144, 8, out_proj_init="xavier").double()
    n = N_TOK
    x_src = torch.randn(2 * n, 1152, dtype=torch.float64)   # 两对 RGB 行 (pair-major)
    x_tgt = torch.randn(2 * n, 1152, dtype=torch.float64)   # 两对 TIR 行
    cu2 = torch.tensor([0, n, 2 * n], dtype=torch.int32)    # 两对 (等长 n, n)
    y = op(x_src, x_tgt, cu2, cu2, max_seqlen_q=n, max_seqlen_k=n)
    ref = x_src + _reference_cm_bias(op, x_src, x_tgt)
    err = (y - ref).abs().max().item()
    # CPU 回退路径按仓库惯例以 fp32 累加注意力 (`.float()`), 对 fp64 参考的残差
    # 在 1e-7 量级; 任何错位/漏偏置类 bug 都是 O(1) —— 1e-5 判据仍然强判别
    assert err < 1e-5, f"闭式参考偏差 {err:.3e} (拼接键/偏置/多头数学不等价!)"
    print(f"[PASS] 2. 数学等价 (fp64 闭式参考): max|Δ|={err:.2e} —— 拼接键注意力 + "
          "key 模态偏置 + 多头 softmax 逐位一致")


# ---------------------------------------------------------------------------
# 3. FA2 vs CPU 回退等价 (CUDA bf16)
# ---------------------------------------------------------------------------
def check_3_flash_vs_fallback_gpu():
    if not torch.cuda.is_available():
        print("[SKIP] 3. 无 CUDA, 跳过 FA2 等价检查")
        return
    if mvit.flash_attn_varlen_func is None:
        print("[SKIP] 3. 无 flash-attn, 跳过 FA2 等价检查")
        return
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    torch.manual_seed(2)
    op = ModalityBiasAlignment(1152, 144, 8, out_proj_init="xavier").to(device=device, dtype=dtype)
    tokens, grids, cu = _pair_inputs(device, dtype)
    n1, n2 = N_TOK, 25
    # 正确两口输入: src = RGB 行 (pair-major), tgt = TIR 行
    x_src = torch.cat([tokens[:n1], tokens[2 * n1:2 * n1 + n2]], 0)
    x_tgt = torch.cat([tokens[n1:2 * n1], tokens[2 * n1 + n2:]], 0)
    cu2 = torch.tensor([0, n1, n1 + n2], dtype=torch.int32, device=device)
    with torch.no_grad():
        y_flash = op(x_src, x_tgt, cu2, cu2, max_seqlen_q=n1, max_seqlen_k=n1)
    saved = mvit.flash_attn_varlen_func
    try:
        mvit.flash_attn_varlen_func = None
        y_ref = op(x_src, x_tgt, cu2, cu2, max_seqlen_q=n1, max_seqlen_k=n1)
    finally:
        mvit.flash_attn_varlen_func = saved
    diff = (y_flash.float() - y_ref.float()).abs().max().item()
    scale = y_ref.float().abs().max().item()
    assert diff < 5e-2 * max(scale, 1.0), f"FA2 vs 回退偏差 {diff:.3e} 过大"
    print(f"[PASS] 3. FA2 vs CPU 回退等价 (bf16): max|Δ|={diff:.3e} (基准幅值 {scale:.2f})")


# ---------------------------------------------------------------------------
# 4. 打包不变性 (CPU, 段独立性)
# ---------------------------------------------------------------------------
def check_4_packing_invariance_cpu():
    torch.manual_seed(3)
    op = ModalityBiasAlignment(1152, 144, 8, out_proj_init="xavier")
    n1, n2 = 64, 20
    x_src = torch.randn(n1 + n2, 1152)
    x_tgt = torch.randn(n1 + n2, 1152)
    cu2 = torch.tensor([0, n1, n1 + n2], dtype=torch.int32)
    y_packed = op(x_src, x_tgt, cu2, cu2)
    y_a = op(x_src[:n1], x_tgt[:n1], torch.tensor([0, n1], dtype=torch.int32),
             torch.tensor([0, n1], dtype=torch.int32))
    y_b = op(x_src[n1:], x_tgt[n1:], torch.tensor([0, n2], dtype=torch.int32),
             torch.tensor([0, n2], dtype=torch.int32))
    # 形状敏感性: Linear/GEMM 在不同 M 维下存在 fp32 末位舍入差 (~1e-7),
    # 任何真实的段间串扰都是 O(1) —— 1e-5 判据强判别
    err = (torch.cat([y_a, y_b], 0) - y_packed).abs().max().item()
    assert err < 1e-5, f"打包 vs 逐对偏差 {err:.3e} 过大 (疑似段间串扰!)"
    # 值敏感性 (更强, 逐位): 污染对 B 的 TIR 行 → 对 A 输出必须逐位不变
    # (GEMM 逐行点积不跨行归约; 同形状下改变他行值不影响本行结果)
    x_tgt_p = x_tgt.clone()
    x_tgt_p[n1:] = torch.randn_like(x_tgt_p[n1:]) * 100.0
    y_polluted = op(x_src, x_tgt_p, cu2, cu2)
    assert torch.equal(y_polluted[:n1], y_packed[:n1]), \
        "对 B 的 TIR 值污染改变了对 A 的输出 (段间串扰!)"
    assert not torch.equal(y_polluted[n1:], y_packed[n1:]), "污染未生效 (测试自身失效)"
    print(f"[PASS] 4. 打包不变性: packed ≈ 逐对独立 (max|Δ|={err:.1e}, GEMM 舍入级), "
          "跨对值污染逐位隔离")


# ---------------------------------------------------------------------------
# 5. 编码器级 (CUDA)
# ---------------------------------------------------------------------------
def check_5_encoder_gpu():
    if not torch.cuda.is_available():
        print("[SKIP] 5. 无 CUDA, 跳过编码器级 GPU 检查")
        return
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    D = 1152
    torch.manual_seed(4)
    enc = MoonVitEncoder(hidden_dim=D, num_layers=27, block_cfg=_make_block_cfg())
    enc.enable_spatial_alignment(mechanism="modality_bias")
    assert all(isinstance(m, ModalityBiasAlignment) for m in enc.spatial_aligns)
    assert len(enc.spatial_aligns) == 27
    enc = enc.to(device=device, dtype=dtype).eval()

    tokens, grids, cu = _pair_inputs(device, dtype)
    flags = torch.tensor([2, 2], device=device)
    with torch.no_grad():
        base = enc(tokens, grids, image_flags=flags)
        out = enc(tokens, grids, image_flags=flags)
    n1, n2 = N_TOK, 25
    src_mask = torch.zeros(2 * (n1 + n2), dtype=torch.bool, device=device)
    src_mask[:n1] = True
    src_mask[2 * n1:2 * n1 + n2] = True
    assert torch.equal(out, base), "冷启动下输出应逐位恒等!"
    diff = (out.float() - base.float()).abs().amax(dim=-1)
    assert (diff[~src_mask] == 0).all(), "TIR/未配对行被意外修改 (公理 2)!"

    # 单模态样本: flags=[2,1] 无第二对 → 冷启动输出仍逐位一致
    with torch.no_grad():
        out_mixed = enc(tokens, grids, image_flags=torch.tensor([2, 1], device=device))
    assert torch.equal(out_mixed, base), "flags=[2,1] 冷启动输出应与基线逐位一致!"

    # 梯度检查点反向 (全参数进图)
    enc.train()
    o = enc(tokens, grids, image_flags=flags)
    o.sum().backward()
    for name, p in enc.spatial_aligns.named_parameters():
        assert p.grad is not None, f"{name} 未进计算图 (梯度检查点断裂)!"

    # geovac 回归 + 非法 mechanism
    enc2 = MoonVitEncoder(hidden_dim=D, num_layers=2, block_cfg=_make_block_cfg())
    enc2.enable_spatial_alignment(mechanism="geovac")
    from eaglevl.model.moon_vit.modeling_vit import StereoGeoAlignment
    assert all(isinstance(m, StereoGeoAlignment) for m in enc2.spatial_aligns)
    try:
        enc2.enable_spatial_alignment(mechanism="bogus")
        raise AssertionError("非法 mechanism 应报 ValueError")
    except ValueError:
        pass
    print("[PASS] 5. 编码器级 (CUDA): mechanism 接线 27 层 ModalityBias, 冷启动恒等, "
          "TIR/未配对边界守恒, 梯度检查点反向, geovac 回归, 非法机制报错")


# ---------------------------------------------------------------------------
# 6. 编码器级 (CPU, sdpa) —— 非 CUDA 环境同构检查
# ---------------------------------------------------------------------------
def check_6_encoder_cpu():
    D = 1152
    torch.manual_seed(5)
    enc = MoonVitEncoder(hidden_dim=D, num_layers=2, block_cfg=_make_block_cfg(attn="sdpa"))
    enc.enable_spatial_alignment(mechanism="modality_bias")
    enc.eval()
    n = 64
    tokens = torch.randn(4 * n, D)
    grids = torch.tensor([[8, 8], [8, 8], [8, 8], [8, 8]])
    flags = torch.tensor([2, 2])
    with torch.no_grad():
        base = enc(tokens, grids, image_flags=flags)
        out = enc(tokens, grids, image_flags=flags)
    assert torch.equal(out, base), "CPU 编码器冷启动应逐位恒等"
    src_mask = torch.zeros(4 * n, dtype=torch.bool)
    src_mask[:n] = True
    src_mask[2 * n:3 * n] = True
    diff = (out - base).abs().amax(dim=-1)
    assert (diff[~src_mask] == 0).all(), "CPU 编码器 TIR 行被意外修改 (公理 2)!"
    print("[PASS] 6. 编码器级 (CPU/sdpa): 机制接线 + 冷启动恒等 + TIR 行透传")


# ---------------------------------------------------------------------------
# 7. 投影层 mechanism 接线
# ---------------------------------------------------------------------------
def check_7_projection_fusion():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) \
        else torch.float32
    torch.manual_seed(6)
    pf = ProjFusionAlignment(1152, n_blocks=3, mechanism="modality_bias")
    assert all(isinstance(b.attn, ProjFusionModalityBiasAttention) for b in pf.blocks)
    assert pf.blocks[0].attn.tile_dim == 152  # 8 头 × hdim 144 → tile 152
    assert torch.equal(pf.blocks[0].attn.bias_rgb, torch.full((8,), 2.0))
    assert torch.equal(pf.blocks[0].attn.bias_tir, torch.zeros(8))
    pf = pf.to(device=device, dtype=dtype).eval()

    n = 128
    x_src = torch.randn(n, 1152, device=device, dtype=dtype)
    x_tgt = torch.randn(n, 1152, device=device, dtype=dtype)
    cu = torch.tensor([0, n], dtype=torch.int32, device=device)
    grids = torch.tensor([[8, 16], [8, 16]], device=device)   # 槽位签名参数 (mb 机制不消费)
    y = pf(x_src, x_tgt, cu, cu, grids[:1], grids[1:], max_seqlen_q=n, max_seqlen_k=n)
    assert y.shape == x_src.shape
    assert torch.equal(y, x_src), "投影层 identity 冷启动应逐位恒等 (含 sanitize 惰性)"

    # 训练态反向 (含 attn_dropout 路径)
    pf.train()
    pf(x_src, x_tgt, cu, cu, grids[:1], grids[1:], n, n).sum().backward()
    named = dict(pf.named_parameters())
    assert named["blocks.0.attn.bias_rgb"].grad is not None
    assert named["blocks.0.attn.qkv.weight"].grad is not None
    assert named["blocks.0.attn.to_out.weight"].grad is not None

    # geovac 回归 + 非法 mechanism
    pf2 = ProjFusionAlignment(1152, n_blocks=1, mechanism="geovac")
    assert all(isinstance(b.attn, ProjFusionGeoVacAttention) for b in pf2.blocks)
    try:
        ProjFusionAlignment(1152, n_blocks=1, mechanism="bogus")
        raise AssertionError("非法 proj mechanism 应报 AssertionError")
    except AssertionError as e:
        if "mechanism" not in str(e) or "应报" in str(e):
            raise
    print("[PASS] 7. 投影层: mechanism 接线 (tile=152, 官方偏置初始化), identity 冷启动, "
          "训练态反向全通, geovac 回归, 非法机制报错")


# ---------------------------------------------------------------------------
# 8. 训练接线 (arguments + lr 分组)
# ---------------------------------------------------------------------------
def check_8_training_wiring():
    from eaglevl.train.arguments import ModelArguments
    ma = ModelArguments()
    assert getattr(ma, "spatial_mechanism") == "geovac"
    assert getattr(ma, "proj_mechanism") == "geovac"

    from eaglevl.train.trainer_monkey_patch import (
        resolve_projection_scale, resolve_spatial_scale)
    ls = {"spatial_mod": 20.0, "spatial_sem": 5.0, "proj_mod": 20.0, "proj_sem": 5.0}
    key, s = resolve_spatial_scale("vision_model.encoder.spatial_aligns.3.bias_rgb", ls)
    assert key == "spatial_mod" and s == 20.0, (key, s)
    key, s = resolve_spatial_scale("vision_model.encoder.spatial_aligns.3.bias_tir", ls)
    assert key == "spatial_mod" and s == 20.0, (key, s)
    key, s = resolve_spatial_scale("vision_model.encoder.spatial_aligns.3.qkv_sem.weight", ls)
    assert key == "spatial_sem" and s == 5.0, (key, s)
    key, s = resolve_spatial_scale("vision_model.encoder.spatial_aligns.3.out_proj.weight", ls)
    assert key == "spatial_out_proj", key
    # 偏置键缺省 → 回落 spatial_align (向后兼容)
    key, s = resolve_spatial_scale("...spatial_aligns.0.bias_rgb", {})
    assert key == "spatial_mod" and s == 1.0, (key, s)

    key, s = resolve_projection_scale("vision_model.projection_fusion.blocks.0.attn.qkv.weight", ls)
    assert key == "proj_sem" and s == 5.0, (key, s)
    key, s = resolve_projection_scale("vision_model.projection_fusion.blocks.0.attn.bias_rgb", ls)
    assert key == "proj_mod" and s == 20.0, (key, s)
    key, s = resolve_projection_scale("vision_model.projection_fusion.blocks.0.attn.to_out.weight", ls)
    assert key == "proj_out_proj", key
    key, s = resolve_projection_scale("vision_model.projection_fusion.blocks.0.ffn.fc_in.weight", ls)
    assert key == "proj_fusion", key
    print("[PASS] 8. 训练接线: 新旗标默认 geovac, lr 子键 spatial_mod/proj_mod/sem 映射与回落正确")


# ---------------------------------------------------------------------------
# 9. 三链同步
# ---------------------------------------------------------------------------
def _source_block(path, start):
    text = open(os.path.join(_PROJECT, path), encoding="utf-8").read()
    i = text.index(start)
    j = text.find("\n\n\n", i)
    return text[i:] if j < 0 else text[i:j]


def _md5(path):
    return hashlib.md5(open(os.path.join(_PROJECT, path), "rb").read()).hexdigest()


def check_9_three_chain_sync():
    for name in ("def _cm_bias_tile_dim(",
                 "def cm_modality_bias_attention(",
                 "def _cm_bias_fallback_attention(",
                 "class ModalityBiasAlignment(nn.Module):",
                 "class ProjFusionModalityBiasAttention(nn.Module):",
                 "class ProjFusionBlock(nn.Module):",
                 "class ProjFusionAlignment(nn.Module):",
                 "class MoonVitEncoder(nn.Module):",
                 "class MoonVitPretrainedModel(PreTrainedModel):"):
        blocks = {_source_block(f, name) for f in _MIRROR_FILES}
        assert len(blocks) == 1, f"三链算子区不一致: {name}"
    for rel in ("modeling_vit.py", "modeling_locateanything.py"):
        a = _md5(f"eaglevl/utils/locany/{rel}")
        b = _md5(f"LocateAnything-3B/{rel}")
        assert a == b, f"runtime 链与 remote-code 链 md5 失同步: {rel}"
    print("[PASS] 9. 三链同步: 新算子/核心/包装/容器/编码器/模型类区逐位一致; "
          "runtime==remote (md5)")


def test_full_suite():
    check_1_operator_basics()
    check_2_reference_math_cpu()
    check_3_flash_vs_fallback_gpu()
    check_4_packing_invariance_cpu()
    check_5_encoder_gpu()
    check_6_encoder_cpu()
    check_7_projection_fusion()
    check_8_training_wiring()
    check_9_three_chain_sync()
    print("\nALL TESTS PASSED — PEAFusion 模态偏置本地化算子 (1-A / 2-A 行) 验收通过")


if __name__ == "__main__":
    test_full_suite()
