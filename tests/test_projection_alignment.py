# -*- coding: utf-8 -*-
"""投影层跨光谱融合 (projection_fusion) 验证套件 —— 满维多头条版本.

被测组件: ViT 出口 → patch_merger → mlp1 通路上的**出口融合块**:
  底座 = DualVision 原版 (Pre-Norm + 双残差 + gated SwiGLU FFN + dropout + init_mode + sanitize);
  注意力槽位 = **满维 QKVO 多头包装** (1152 → 1152, 8 头 × 144), 其中几何/真空来自
  ViT 端 `StereoGeoAlignment._build_geo_core` (同一份数学核心, 非克隆).

断言清单:
  1. 结构: 底座 + 槽位组成 (满维 QKVO / 160 Tile / 无窗口掩码); 关闭时零构建; 参数量;
  2. 公共机制: 配对推导 + clone/index_copy_ 散射 (与 ViT 逐层注入同一函数);
  3. 冷启动恒等: identity 初始化下开启/关闭逐位一致; 单图/dummy 安全退化;
  4. 反向梯度: 底座 (FFN/QKVO) 与算子几何通道 (g/v) 两步内打通;
  5. LR 独立可控: proj_fusion (底座) / proj_sem (QKV) / proj_out_proj / proj_geo (g) /
     proj_vac (v) 逐名生效, 且 g/v 与 ViT 端 spatial 线同倍率;
  6. **数学核心一致**: `_build_geo_core` 五输出在"ViT 端调用"与"投影层调用"下逐位一致;
     真空语义两端各自成立 (ViT: mean_h(tau_raw); 投影层: 逐头 tau_raw_h, 不除 H);
  7. 拍板三项: geo 旁路 (语义吃 norm / 几何吃 raw) / dropout_p 落点 / 参数量标注;
  8. init_mode 路径: identity → 残差出口严格零; xavier → 非零 (与 DFS 遍历顺序解耦).

执行: pytest tests/test_projection_alignment.py -v  或 python tests/test_projection_alignment.py
"""
import glob
import math
import os
import sys

import torch
import torch.nn as nn

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
_PROJECT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
CKPT = os.path.join(_PROJECT, "LocateAnything-3B")

D = 1152
H_P, W_P = 32, 40
N_TOK = H_P * W_P
N_LAYERS = 27
PER_BLOCK = 25_261_722          # QKVO 5,313,024 (含 bias) + GeoVacCore 4,006,170 + FFN 15,935,616 + LN 6,912
CONTAINER_3 = 75_785_166        # 3 × PER_BLOCK = DualVision 全量, 零死参数全部可训


def _build_vision_model(device, dtype, proj=None, spatial_layers=None, seed=0,
                        single_stream_exit=True):
    from eaglevl.model.moon_vit.modeling_vit import MoonViTConfig, MoonVitPretrainedModel

    torch.manual_seed(seed)
    cfg = MoonViTConfig(
        hidden_size=D, num_hidden_layers=N_LAYERS, num_attention_heads=16,
        intermediate_size=4304, patch_size=14, init_pos_emb_height=64,
        init_pos_emb_width=64, merge_kernel_size=(2, 2),
        projection_alignment=proj, single_stream_exit=single_stream_exit,
    )
    cfg._attn_implementation = "flash_attention_2"
    cfg.dtype = torch.bfloat16
    model = MoonVitPretrainedModel(cfg)
    from safetensors import safe_open

    prefix = "vision_model."
    state = {}
    for shard in sorted(glob.glob(os.path.join(CKPT, "model-*.safetensors"))):
        with safe_open(shard, framework="pt") as f:
            for key in f.keys():
                if key.startswith(prefix):
                    state[key[len(prefix):]] = f.get_tensor(key)
    model.load_state_dict(state, strict=False)
    model = model.eval().to(device=device, dtype=dtype)
    if spatial_layers is not None:
        model.enable_spatial_alignment(apply_layers=spatial_layers)
    return model


def _forward(model, device, dtype, flags=(2,), seed=1, dummy_grid=(2, 2), grad=False):
    blocks = []
    for f in flags:
        if int(f) == 0:
            blocks.append(list(dummy_grid))
        else:
            blocks.extend([[H_P, W_P]] * int(f))
    n_tok = sum(h * w for h, w in blocks)
    torch.manual_seed(seed)
    px = torch.randn(n_tok, 3, 14, 14, device=device, dtype=dtype)
    grid = torch.tensor(blocks, device=device)
    ctx = torch.enable_grad() if grad else torch.no_grad()
    with ctx:
        return model(px, grid, image_flags=torch.tensor(list(flags), device=device))


def _capture_packed(m):
    """包裹 _fallback_attention (CPU 路径), 捕获算子内部实际喂入的 packed K/V."""
    captured = {}
    original = m._fallback_attention

    def wrapper(q, k, v, cu_q, cu_k, scale_d):
        captured.update(q=q, k=k, v=v, cu_q=cu_q, cu_k=cu_k)
        return original(q, k, v, cu_q, cu_k, scale_d)

    m._fallback_attention = wrapper
    return captured


def _capture_sdpa():
    """包裹 torch.nn.functional.scaled_dot_product_attention, 捕获多头槽位的实际输入."""
    import torch.nn.functional as Fn

    captured = {}
    orig = Fn.scaled_dot_product_attention

    def wrapper(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False,
                scale=None, **kw):
        captured.update(q=query, k=key, v=value, mask=attn_mask,
                        dropout_p=dropout_p, scale=scale)
        return orig(query, key, value, attn_mask=attn_mask, dropout_p=dropout_p,
                    is_causal=is_causal, scale=scale, **kw)

    Fn.scaled_dot_product_attention = wrapper
    return captured, (lambda: setattr(Fn, "scaled_dot_product_attention", orig))


class _RecordingOp(nn.Module):
    """记录 (x_src, x_tgt) 并返回 x_src + 1.0 的哑算子."""

    def __init__(self):
        super().__init__()
        self.calls = []

    def forward(self, x_src, x_tgt, cu_seqlens_q, cu_seqlens_k,
                grid_hws_q, grid_hws_k, max_seqlen_q, max_seqlen_k):
        self.calls.append((x_src.clone(), x_tgt.clone(), grid_hws_q.clone()))
        return x_src + 1.0


# ---------------------------------------------------------------------------
# 1. 结构
# ---------------------------------------------------------------------------
def check_1_structure():
    from eaglevl.model.moon_vit.modeling_vit import (
        GeoVacCore, ProjFusionAlignment, ProjFusionBlock, ProjFusionFeedForward,
        ProjFusionGeoVacAttention, StereoGeoAlignment)

    container = ProjFusionAlignment(hidden_dim=D, n_blocks=3)
    assert isinstance(container, ProjFusionAlignment) and len(container.blocks) == 3
    blk = container.blocks[0]
    # 底座: Pre-Norm + 双残差 dropout + gated SwiGLU FFN
    assert isinstance(blk, ProjFusionBlock)
    for ln in (blk.norm_q_attn, blk.norm_q_ffn, blk.norm_kv):
        assert isinstance(ln, nn.LayerNorm)
    assert isinstance(blk.drop_resid_attn, nn.Dropout) and isinstance(blk.drop_resid_ffn, nn.Dropout)
    assert isinstance(blk.ffn, ProjFusionFeedForward) and blk.ffn.gated is True
    assert blk.ffn.fc_in.out_features == 2 * 4 * D
    # 槽位: 满维 QKVO (1152→1152, 8 头 × 144) + 几何/真空核心; 无窗口掩码
    slot = blk.attn
    assert isinstance(slot, ProjFusionGeoVacAttention)
    assert slot.heads == 8 and slot.hdim == 144 and slot.aligned_hdim == 160
    for name in ("to_q", "to_k", "to_v", "to_out"):
        lin = getattr(slot, name)
        assert tuple(lin.weight.shape) == (D, D), (name, lin.weight.shape)
        assert lin.bias is not None and lin.bias.abs().max().item() == 0.0, \
            f"{name} 应为 bias=True 且零初始化 (与对照模块同口径)"
    assert isinstance(slot.geo, GeoVacCore), "投影层槽位应持几何核心 (非整个算子)"
    assert slot.geo.aligned_dim == 192 and slot.geo.tau_raw.shape == (8,)
    for gone in ("window_radius", "_allow_mask", "_mask_cache", "geo_bias", "attn_dropout_p"):
        assert not hasattr(slot, gone), f"槽位不应再有 {gone}"
    assert not hasattr(slot, "drop"), "注意力 dropout 已改为权重级 (无输出 dropout 模块)"
    # 参数量
    n_block = sum(p.numel() for p in blk.parameters())
    assert n_block == PER_BLOCK, (n_block, PER_BLOCK)
    assert sum(p.numel() for p in container.parameters()) == CONTAINER_3
    # 零死参数 (槽位只持几何核心): 全部参数均为训练所需, 无冻结逻辑
    slot0 = ProjFusionGeoVacAttention(embed_dim=D, num_heads=8)
    assert all(prm.requires_grad for prm in slot0.parameters())
    assert not hasattr(slot0, "op") and not hasattr(slot0, "unused_parameters")
    cont0 = ProjFusionAlignment(D, n_blocks=3)
    assert all(prm.requires_grad for prm in cont0.parameters())
    assert sum(prm.numel() for prm in cont0.parameters()) == CONTAINER_3

    # 关闭时零构建
    off = _build_vision_model("cpu", torch.float32, proj=None)
    assert off.projection_fusion is None
    assert not any("projection_fusion" in n for n, _ in off.named_parameters())
    print(f"[PASS] 1. 结构: 满维 QKVO (4×(1152²+1152)=5,313,024, bias 零初始化) + GeoVacCore 4,006,170 + SwiGLU FFN "
          f"15,935,616 + LN 6,912 = {PER_BLOCK:,}/块, 3 块 {CONTAINER_3:,}; "
          f"160 Tile (144+6+10); 无窗口掩码; 关闭时零构建")


# ---------------------------------------------------------------------------
# 2. 公共机制
# ---------------------------------------------------------------------------
def check_2_shared_mechanism():
    from eaglevl.model.moon_vit.modeling_vit import (
        build_spatial_pairs, apply_pair_cross_alignment)

    assert build_spatial_pairs(4, [2, 2]) == ([0, 2], [1, 3])
    assert build_spatial_pairs(3, [0, 2]) == ([1], [2])
    assert build_spatial_pairs(1, [1]) == ([], [])
    assert build_spatial_pairs(2, None) == ([0], [1])
    assert build_spatial_pairs(1, None) == ([], [])
    # 推理无 flags: 偶数块按相邻成对 (双流 4 块 = 两对), 奇数块不配对
    assert build_spatial_pairs(4, None) == ([0, 2], [1, 3])
    assert build_spatial_pairs(6, None) == ([0, 2, 4], [1, 3, 5])
    assert build_spatial_pairs(3, None) == ([], [])

    N = 4
    hidden = torch.arange(4 * N, dtype=torch.float32).reshape(4 * N, 1).repeat(1, 4)
    grid = torch.tensor([[2, 2], [2, 2], [2, 2], [2, 2]])
    cu_list = [0, N, 2 * N, 3 * N, 4 * N]
    src_ids, tgt_ids = build_spatial_pairs(4, [2, 2])
    ops = [_RecordingOp(), _RecordingOp()]
    out = apply_pair_cross_alignment(ops, hidden, grid, cu_list, src_ids, tgt_ids)
    tir_rows = torch.cat([torch.arange(N, 2 * N), torch.arange(3 * N, 4 * N)])
    src_rows = torch.cat([torch.arange(0, N), torch.arange(2 * N, 3 * N)])
    assert torch.equal(out[tir_rows], hidden[tir_rows]), "TIR 行必须逐位不变"
    assert torch.equal(out[src_rows], hidden[src_rows] + 2.0)
    c0, c1 = ops[0].calls[0], ops[1].calls[0]
    assert torch.equal(c1[1], c0[1]) and torch.equal(c1[0], c0[0] + 1.0)
    print("[PASS] 2. 公共机制: 配对全分支; 只写 src 行; 多块串联 K/V 恒定 + Q 流更新")


# ---------------------------------------------------------------------------
# 3. 冷启动恒等 / 布局 (GPU)
# ---------------------------------------------------------------------------
def check_3_cold_start_and_layout(device, dtype):
    proj = {"enable": True, "n_blocks": 3}
    model_on = _build_vision_model(device, dtype, proj=proj)
    model_off = _build_vision_model(device, dtype, proj=None)

    out_on = _forward(model_on, device, dtype, flags=(2,))
    out_off = _forward(model_off, device, dtype, flags=(2,))
    assert len(out_on) == 1 == len(out_off)
    diff = (out_on[0].float() - out_off[0].float()).abs().max().item()
    assert diff == 0.0, f"冷启动应逐位恒等, 实测 {diff:.3e}"

    assert torch.equal(_forward(model_on, device, dtype, flags=(1,))[0],
                      _forward(model_off, device, dtype, flags=(1,))[0])
    mix_on = _forward(model_on, device, dtype, flags=(0, 2))
    mix_off = _forward(model_off, device, dtype, flags=(0, 2))
    assert len(mix_on) == 2 and mix_on[0].shape[0] == 1
    assert all(torch.equal(a, b) for a, b in zip(mix_on, mix_off))

    model_both = _build_vision_model(device, dtype, proj=proj, spatial_layers="6-26")
    out_both = _forward(model_both, device, dtype, flags=(2,))
    assert (out_both[0].float() - out_off[0].float()).abs().max().item() == 0.0
    assert not hasattr(model_off.encoder, "_cu_cpu_list")
    print("[PASS] 3. 冷启动恒等 max_diff=0.0 (叠编码器 21 层算子亦然) + 路线 B 布局不变")


# ---------------------------------------------------------------------------
# 4. 反向梯度
# ---------------------------------------------------------------------------
def check_4_grad_flow(device, dtype):
    model = _build_vision_model(device, dtype, proj={"enable": True, "n_blocks": 3})
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    losses = []
    for step in (1, 2):
        opt.zero_grad(set_to_none=True)
        out = _forward(model, device, dtype, flags=(2,), seed=step, grad=True)
        loss = out[0].float().sum()
        loss.backward()
        for name, p in model.named_parameters():
            if p.grad is None:
                continue
            assert not torch.isnan(p.grad).any(), f"Step {step} NaN: {name}"
            assert not torch.isinf(p.grad).any(), f"Step {step} Inf: {name}"
        blk = model.projection_fusion.blocks[0]
        if step == 1:
            assert blk.attn.to_out.weight.grad.abs().max().item() > 0, \
                "Step 1: 注意力槽位出口 (to_out) 必须首先收到梯度"
            assert blk.ffn.fc_out.weight.grad.abs().max().item() > 0
        else:
            assert blk.attn.to_q.weight.grad.abs().max().item() > 0, "Step 2 QKVO 上游未打通"
            for pname in ("mlp_q_res.2.weight", "mlp_L.2.weight"):
                g = blk.attn.geo.get_parameter(pname).grad
                assert g is not None and g.abs().max().item() > 0, f"Step 2 {pname} 梯度为零"
            assert blk.attn.geo.tau_raw.grad.abs().max().item() > 0, "Step 2 v 算子梯度为零"
            assert blk.ffn.fc_in.weight.grad.abs().max().item() > 0
        losses.append(loss.item())
        opt.step()
    print(f"[PASS] 4. 反向梯度: 2 步 AdamW 全参数梯度有限; Step 2 QKVO 与算子 g/v 通道打通 "
          f"(loss {losses[0]:.3e} → {losses[1]:.3e})")


# ---------------------------------------------------------------------------
# 5. LR 独立可控
# ---------------------------------------------------------------------------
def check_5_lr_groups():
    from eaglevl.train.trainer_monkey_patch import (
        build_lr_groups, resolve_projection_scale, resolve_spatial_scale)

    BASE_LR = 1e-5
    scale = {'vision_model': 1.0, 'llm': 1.0, 'mlp': 1.0,
             'spatial_geo': 10.0, 'spatial_tau_head': 20.0,
             'proj_fusion': 8.0, 'proj_align': 10.0, 'proj_geo': 10.0, 'proj_vac': 20.0}
    P = "vision_model.projection_fusion.blocks.0."
    mocks = [
        (P + "norm_q_attn.weight", 'proj_fusion', 8.0),
        (P + "ffn.fc_in.weight", 'proj_fusion', 8.0),
        (P + "attn.to_q.weight", 'proj_sem', 10.0),
        (P + "attn.to_v.weight", 'proj_sem', 10.0),
        (P + "attn.to_out.weight", 'proj_out_proj', 10.0),
        (P + "attn.geo.mu_max_raw", 'proj_mu', 10.0),
        (P + "attn.geo.mlp_A.2.bias", 'proj_geo', 10.0),
        (P + "attn.geo.mlp_k_res.2.weight", 'proj_geo', 10.0),
        (P + "attn.geo.tau_raw", 'proj_vac', 20.0),
    ]
    names = [n for n, _, _ in mocks]
    params = [(n, nn.Parameter(torch.zeros(4))) for n in names]
    decay = {n for n in names if 'bias' not in n}
    grouped = build_lr_groups(params, BASE_LR, scale, decay, 0.01)

    def group_of(grouping, param):
        for gk, g in grouping:
            if any(q is param for q in g["params"]):
                return gk, g
        return None, None

    for (name, ek, em), (_, p) in zip(mocks, params):
        key, mult = resolve_projection_scale(name, scale)
        assert (key, mult) == (ek, em), (name, key, mult)
        gk, g = group_of(grouped, p)
        assert gk is not None and abs(g['lr'] - BASE_LR * em) < 1e-15, f"{name}: lr {g['lr']}"
    # 回落 / 别名 / 两族同倍率互不干扰
    assert resolve_projection_scale(P + "ffn.fc_in.weight", {'proj_align': 7.0}) == ('proj_fusion', 7.0)
    assert resolve_projection_scale(P + "attn.geo.tau_raw", {'proj_tau_head': 5.0}) == ('proj_vac', 5.0)
    assert resolve_projection_scale(P + "attn.geo.mlp_A.0.weight", scale) == ('proj_geo', 10.0)
    assert resolve_spatial_scale("vision_model.encoder.spatial_aligns.0.mlp_A.0.weight",
                                scale) == ('spatial_geo', 10.0)
    assert resolve_projection_scale(P + "attn.geo.tau_raw", scale) == ('proj_vac', 20.0)
    assert resolve_spatial_scale("vision_model.encoder.spatial_aligns.0.tau_raw",
                                scale) == ('spatial_tau_head', 20.0)
    for name, expect in (("vision_model.encoder.layers.0.mlp.fc0.weight", 'vision'),
                         ("language_model.weight", 'llm'), ("mlp1.weight", 'mlp')):
        p = nn.Parameter(torch.zeros(4))
        groups = build_lr_groups([(name, p)], BASE_LR, scale, set(), 0.01)
        assert len(groups) == 1 and groups[0][0][0] == expect, (name, groups)
    print("[PASS] 5. LR 独立可控: proj_fusion 底座 8× / QKVO+语义 10× / 出口 10× / "
          "g 10×≡spatial_geo / v 20×≡spatial_tau_head / 回落与别名正确")


# ---------------------------------------------------------------------------
# 6. 数学核心一致 + 真空语义两端
# ---------------------------------------------------------------------------
def check_6_core_parity_and_vacuum():
    from eaglevl.model.moon_vit.modeling_vit import (
        ProjFusionGeoVacAttention, StereoGeoAlignment)

    N = 4
    grids = torch.tensor([[2, 2], [2, 2]])
    cu = torch.tensor([0, N, 2 * N], dtype=torch.int32)
    torch.manual_seed(11)
    x_src = torch.randn(2 * N, D)
    x_tgt = torch.randn(2 * N, D)

    # (a) 数学核心一致: 同输入同权重 → 五输出逐位相等
    op_a = StereoGeoAlignment(D, 144, 8)          # "ViT 端"
    op_b = StereoGeoAlignment(D, 144, 8)          # "投影层"
    op_b.load_state_dict(op_a.state_dict())
    with torch.no_grad():
        op_a.tau_raw.copy_(torch.linspace(0.1, 0.9, 8))
        op_b.tau_raw.copy_(torch.linspace(0.1, 0.9, 8))
        p_src = StereoGeoAlignment.build_pair_coords(grids, cu).float()
        p_tir = StereoGeoAlignment.build_pair_coords(grids, cu).float()
        core_a = op_a.geo.build_geo_core(x_src, x_tgt, p_src, p_tir, cu, cu)
        core_b = op_b.geo.build_geo_core(x_src, x_tgt, p_src, p_tir, cu, cu)
    for name, ta, tb in zip(("q_ana", "k_ana", "q_res", "k_res", "tau_share_raw"),
                            core_a, core_b):
        assert ta.shape == tb.shape
        assert torch.equal(ta, tb), f"_build_geo_core 输出 {name} 非逐位一致"
    assert core_a[0].shape == (2 * N, 32) and core_a[2].shape == (2 * N, 16)
    # 核心不含量纲外的 /H: tau_share_raw == tau_raw * geo_scale
    assert torch.allclose(core_a[4], (op_a.tau_raw.float() * op_a.geo_scale),
                          rtol=0, atol=0), "tau_share_raw 应严格等于 tau_raw·geo_scale (不含 /H)"

    # (b) ViT 端单头包装: 真空 logit = mean_h(tau_raw) (捕获 packed K/V)
    cap = _capture_packed(op_a)
    with torch.no_grad():
        op_a(x_src, x_tgt, cu, cu, grids, grids, N, N)
    k_p, v_p, cu_ext, q_cap = cap["k"], cap["v"], cap["cu_k"], cap["q"]
    vac = (cu_ext[1:] - 1).long()
    idx_tau = 144 + torch.arange(8) * StereoGeoAlignment.ANALYTIC_HEAD_DIM + 2
    logits_vac = (q_cap[:, idx_tau] * k_p[vac][0, idx_tau].unsqueeze(0)).sum(-1) / math.sqrt(144)
    assert (logits_vac - op_a.tau_raw.detach().mean().item()).abs().max().item() < 1e-6, \
        f"ViT 端 Logit_vac ≠ mean_h(tau_raw): {logits_vac.unique().tolist()}"
    assert v_p[vac].abs().max().item() == 0.0

    # (c) 投影层多头包装: 逐头注入 hdim+2, 值为 tau_raw_h·geo_scale (不除 H), V 全零, 160 Tile
    #     回退 SDPA 仅支持单对 (B==1), 故此处用 1 对; 多对打包由 check_7 的 CUDA+FA2 覆盖
    Np = 4
    grids1 = torch.tensor([[2, 2]])
    cu1 = torch.tensor([0, Np], dtype=torch.int32)
    x1, t1 = x_src[:Np].contiguous(), x_tgt[:Np].contiguous()
    slot = ProjFusionGeoVacAttention(embed_dim=D, num_heads=8, attn_dropout=0.0)
    slot.geo.load_state_dict(op_a.geo.state_dict())
    with torch.no_grad():
        slot.geo.tau_raw.copy_(torch.linspace(0.1, 0.9, 8))
    captured, restore = _capture_sdpa()
    try:
        slot.eval()
        with torch.no_grad():
            slot(x1, t1, cu1, cu1, grids1, grids1, Np, Np, geo_src=x1, geo_tgt=t1)
    finally:
        restore()
    q4, k4, v4 = captured["q"], captured["k"], captured["v"]
    assert tuple(q4.shape) == (1, 8, Np, 160), q4.shape
    assert tuple(k4.shape) == (1, 8, Np + 1, 160), k4.shape      # 单对: 段尾 1 个真空 Token
    assert abs(captured["scale"] - 1.0 / math.sqrt(144)) < 1e-12
    # 真空列: 每段末尾, 逐头 hdim+2 位 = tau_raw_h·geo_scale, 其余分量严格零
    vac_k = k4[0, :, -1, :]                                   # [H, 160]
    expect_vac = (slot.geo.tau_raw.float() * slot.geo.geo_scale)   # [H]
    assert torch.allclose(vac_k[:, slot.hdim + 2], expect_vac, rtol=1e-6, atol=1e-6), \
        f"逐头真空值应 = tau_raw_h·geo_scale (不除 H): {vac_k[:, slot.hdim + 2]} vs {expect_vac}"
    assert abs(expect_vac[0].item() - expect_vac.mean().item()) > 0.01  # 逐头不同 → 非 mean 语义
    off = torch.ones(160, dtype=torch.bool); off[slot.hdim + 2] = False
    assert vac_k[:, off].abs().max().item() == 0.0, "真空 K 其余分量必须严格为零"
    assert v4[0, :, -1, :].abs().max().item() == 0.0, "真空 V 必须严格全零"
    # 几何段 (144:150) 与核心输出逐位一致 (乘 geo_scale 后)
    core = slot.geo.build_geo_core(
        x1, t1,
        StereoGeoAlignment.build_pair_coords(grids1, cu1).float(),
        StereoGeoAlignment.build_pair_coords(grids1, cu1).float(), cu1, cu1)
    q_geo_expected = torch.cat([core[0].view(Np, 8, 4), core[2].view(Np, 8, 2)],
                               dim=-1) * slot.geo_scale
    assert torch.allclose(q4[0].permute(1, 0, 2)[:, :, 144:150], q_geo_expected,
                          rtol=0, atol=0), "投影层几何段与 _build_geo_core 输出非逐位一致"
    assert q4[..., 150:].abs().max().item() == 0.0, "0 补齐段必须严格为零"
    assert q4[..., :144].shape[-1] == 144
    print("[PASS] 6. 数学核心一致 (五输出逐位 ==): ViT 端 Logit_vac = mean_h(tau_raw); "
          "投影层逐头 = tau_raw_h·geo_scale (不除 H, 逐头可区分); 160 Tile / 零补齐 / V 全零")


# ---------------------------------------------------------------------------
# 7. 拍板三项 (geo 旁路 / dropout 落点 / 参数标注)
# ---------------------------------------------------------------------------
def check_7_decisions(device=None, dtype=None):
    from eaglevl.model.moon_vit.modeling_vit import (
        ProjFusionAlignment, ProjFusionGeoVacAttention, StereoGeoAlignment)

    N = 4
    grids2 = torch.tensor([[2, 2], [2, 2]])
    cu2 = torch.tensor([0, N, 2 * N], dtype=torch.int32)      # 2 对 (B=2)
    grids1 = torch.tensor([[2, 2]])
    cu1 = torch.tensor([0, N], dtype=torch.int32)             # 1 对 (B=1)
    torch.manual_seed(21)
    x_src = torch.randn(2 * N, D)
    x_tgt = torch.randn(2 * N, D)

    # (a) ViT 端默认行为逐位不变 (geo 旁路 / dropout_p 默认不改变结果)
    op = StereoGeoAlignment(D, 144, 8)
    op.eval()
    with torch.no_grad():
        d_base = op._attn_delta(x_src, x_tgt, cu2, cu2, grids2, grids2, N, N)
        d_same = op._attn_delta(x_src, x_tgt, cu2, cu2, grids2, grids2, N, N,
                                geo_src=x_src, geo_tgt=x_tgt)
        f_base = op(x_src, x_tgt, cu2, cu2, grids2, grids2, N, N)
        f_same = op(x_src, x_tgt, cu2, cu2, grids2, grids2, N, N,
                    geo_src=x_src, geo_tgt=x_tgt, dropout_p=0.0)
    assert torch.equal(d_base, d_same) and torch.equal(f_base, f_same)
    op.train()
    with torch.no_grad():
        assert torch.equal(op._attn_delta(x_src, x_tgt, cu2, cu2, grids2, grids2, N, N,
                                          dropout_p=0.0), d_base)
    op.eval()

    # (b) geo 旁路: 几何吃 raw, 语义吃 norm (单对: 回退路径仅支持 B==1)
    slot = ProjFusionGeoVacAttention(embed_dim=D, num_heads=8, attn_dropout=0.0)
    slot.eval()
    torch.manual_seed(22)
    q_norm, k_norm = torch.randn(N, D), torch.randn(N, D)
    q_raw, k_raw = torch.randn(N, D), torch.randn(N, D)
    seen = {}
    orig_geo = slot.geo._geo_analytic

    def spy(src, tgt, *a, **k):
        seen["geo"] = (src, tgt)
        return orig_geo(src, tgt, *a, **k)

    slot.geo._geo_analytic = spy
    sem = {}

    def _capture_input(key):
        # 注意: pre-hook 必须返回 None, 否则其返回值会被 PyTorch 当作"替换输入"
        def _hook(m, inp):
            sem.setdefault(key, inp[0])
            return None
        return _hook

    slot.to_q.register_forward_pre_hook(_capture_input("q"))
    slot.to_k.register_forward_pre_hook(_capture_input("k"))
    captured, restore = _capture_sdpa()
    try:
        with torch.no_grad():
            slot(q_norm, k_norm, cu1, cu1, grids1, grids1, N, N,
                 geo_src=q_raw, geo_tgt=k_raw)
    finally:
        restore()
    assert torch.equal(seen["geo"][0], q_raw) and torch.equal(seen["geo"][1], k_raw), \
        "几何通道未吃到 raw 旁路"
    assert torch.equal(sem["q"], q_norm) and torch.equal(sem["k"], k_norm), \
        "语义通道未吃到 LayerNorm 后的输入"
    assert captured["q"].shape[-1] == 160

    # (c) dropout 落点: 回退 SDPA 的 dropout_p (CPU); CUDA 上另验 FA2 透传
    captured, restore = _capture_sdpa()
    try:
        slot.train()
        with torch.no_grad():
            slot(q_norm, k_norm, cu1, cu1, grids1, grids1, N, N, geo_src=q_raw, geo_tgt=k_raw)
        assert captured["dropout_p"] == 0.0
        slot.attn_dropout = 0.1
        with torch.no_grad():
            slot(q_norm, k_norm, cu1, cu1, grids1, grids1, N, N, geo_src=q_raw, geo_tgt=k_raw)
        assert captured["dropout_p"] == 0.1, captured["dropout_p"]
        slot.eval()
        with torch.no_grad():
            slot(q_norm, k_norm, cu1, cu1, grids1, grids1, N, N, geo_src=q_raw, geo_tgt=k_raw)
        assert captured["dropout_p"] == 0.0
    finally:
        restore()
    # ViT 端 CPU 回退路径: 显式拒绝 dropout_p>0
    cpu_op = StereoGeoAlignment(D, 144, 8).train()
    try:
        cpu_op._attn_delta(x_src, x_tgt, cu2, cu2, grids2, grids2, N, N, dropout_p=0.1)
        raised = False
    except AssertionError:
        raised = True
    assert raised

    # (d) 多对打包: CPU 回退必须硬失败 (设计); CUDA + FA2 用 cu_seqlens 段分隔
    try:
        slot.eval()
        with torch.no_grad():
            slot(x_src, x_tgt, cu2, cu2, grids2, grids2, N, N, geo_src=x_src, geo_tgt=x_tgt)
        raised2 = False
    except AssertionError:
        raised2 = True
    assert raised2, "CPU 回退路径必须拒绝 B>1 (防 bool 掩码 → SDPA math 后端 → NaN)"
    if device is not None and device.type == "cuda":
        import eaglevl.model.moon_vit.modeling_vit as mv
        real_fa2 = mv.flash_attn_varlen_func
        rec = {}

        def _wrap(**kw):
            rec.update(kw)
            return real_fa2(**kw)

        mv.flash_attn_varlen_func = _wrap
        try:
            slot_c = ProjFusionGeoVacAttention(embed_dim=D, num_heads=8,
                                               attn_dropout=0.1).to(device=device, dtype=dtype)
            xc = torch.randn(2 * N, D, device=device, dtype=dtype)
            tc = torch.randn_like(xc)
            cu_d, grids_d = cu2.to(device), grids2.to(device)
            slot_c.train()
            with torch.no_grad():
                outc = slot_c(xc, tc, cu_d, cu_d, grids_d, grids_d, N, N,
                              geo_src=xc, geo_tgt=tc)
            assert tuple(rec["q"].shape) == (2 * N, 8, 160), rec["q"].shape
            assert tuple(rec["k"].shape) == (2 * N + 2, 8, 160), rec["k"].shape    # +1/段
            assert rec["cu_seqlens_k"].tolist() == [0, N + 1, 2 * N + 2]
            assert rec["max_seqlen_k"] == N + 1, rec["max_seqlen_k"]              # 含真空
            assert rec["max_seqlen_q"] == N
            assert abs(rec["softmax_scale"] - 1.0 / math.sqrt(144)) < 1e-12
            assert rec["dropout_p"] == 0.1, rec["dropout_p"]                      # 权重级
            assert tuple(outc.shape) == (2 * N, D) and torch.isfinite(outc).all()
            slot_c.eval()
            with torch.no_grad():
                slot_c(xc, tc, cu_d, cu_d, grids_d, grids_d, N, N, geo_src=xc, geo_tgt=tc)
            assert rec["dropout_p"] == 0.0
        finally:
            mv.flash_attn_varlen_func = real_fa2

    # (e) 参数量 (任务书口径)
    n_qkvo = sum(p.numel() for p in ProjFusionGeoVacAttention(
        embed_dim=D, num_heads=8).to_q.parameters())
    assert n_qkvo == D * D + D
    assert sum(p.numel() for p in ProjFusionAlignment(D, n_blocks=3).parameters()) == CONTAINER_3
    print(f"[PASS] 7. (a) ViT 端默认行为逐位不变; (b) 几何吃 raw、语义吃 norm; "
          f"(c) dropout_p 训练 0.1 / 推理 0.0; (d) CPU 回退 B>1 硬断言 + CUDA FA2 "
          f"(cu_k_ext +1/段, max_seqlen_k+1, 权重级 dropout); (e) QKVO {n_qkvo:,}/头矩阵, "
          f"容器 {CONTAINER_3:,}")


def check_8_init_mode_path():
    from eaglevl.model.moon_vit.modeling_vit import (
        MoonViTConfig, MoonVitPretrainedModel, StereoGeoAlignment)

    for mode, expect_pos in (("identity", False), ("xavier", True)):
        cfg = MoonViTConfig(hidden_size=64, num_hidden_layers=2, num_attention_heads=4,
                            intermediate_size=128, patch_size=14, init_pos_emb_height=64,
                            init_pos_emb_width=64,
                            projection_alignment={"enable": True, "n_blocks": 2,
                                                  "num_heads": 4, "disparity_heads": 4,
                                                  "init_mode": mode})
        cfg._attn_implementation = "flash_attention_2"
        model = MoonVitPretrainedModel(cfg)
        missing = [k for k in model.state_dict() if "projection_fusion" in k]
        assert missing
        model._initialize_missing_keys(missing_keys=missing, is_quantized=False)
        # 脏显存守卫 (本轮 NaN 根因回归): 全部融合参数必须有限且幅值正常 ——
        # to_q/to_k/to_v 带 _fspatial_owned 跳过标记, 若容器 _reset_parameters 漏掉它们,
        # meta-device 路径下会保留 torch.empty 的 1e31/NaN 值 (前向即 NaN)
        for n, prm in model.named_parameters():
            if "projection_fusion" not in n:
                continue
            assert torch.isfinite(prm).all(), f"{mode}: 参数含非有限值 (未初始化脏显存): {n}"
            assert prm.abs().max().item() < 100.0, \
                f"{mode}: 参数幅值异常 (疑似未初始化脏显存): {n} |max|={prm.abs().max().item():.3e}"
        for i, blk in enumerate(model.projection_fusion.blocks):
            for qkv in ("to_q", "to_k", "to_v"):
                w = getattr(blk.attn, qkv).weight
                assert torch.isfinite(w).all() and (w != 0).any(), \
                    f"{mode} block{i}: {qkv} 未被容器 _reset_parameters 初始化"
            if mode == "identity":
                assert blk.attn.to_out.weight.abs().max().item() == 0.0
            else:
                assert (blk.attn.to_out.weight != 0).any()
            # 几何核心参数: 两种模式下都由核心自持 xavier 初始化 → 恒非零
            mx_geo = blk.attn.geo.mlp_v_global[0].weight.abs().max().item()
            assert mx_geo > 0, f"{mode} block{i}: 几何核心未初始化 (|max|={mx_geo})"
            # 两条残差出口: identity 严格零 / xavier 非零
            for label, tensor in (("to_out", blk.attn.to_out.weight),
                                  ("ffn.fc_out", blk.ffn.fc_out.weight)):
                mx = tensor.abs().max().item()
                assert (mx > 0) == expect_pos, f"{mode} block{i} {label}|max|={mx}"
        model2 = MoonVitPretrainedModel(cfg)
        model2.apply(model2._initialize_weights)
        mx = model2.projection_fusion.blocks[0].attn.to_out.weight.abs().max().item()
        assert (mx > 0) == expect_pos, f"{mode}: apply(_initialize_weights) 后 to_out|max|={mx}"
    op_x = StereoGeoAlignment(D, 144, 8, out_proj_init="xavier")
    op_x._reset_parameters()
    assert op_x.out_proj.weight.abs().max().item() > 0
    op_z = StereoGeoAlignment(D, 144, 8)
    op_z._reset_parameters()
    assert op_z.out_proj.weight.abs().max().item() == 0.0
    print("[PASS] 8. init_mode: identity → to_out/op.out_proj/fc_out 严格零; xavier → 非零 "
          "(缺失键路径 + apply(_initialize_weights) + 独立构造三处一致, 不依赖遍历顺序)")


# ---------------------------------------------------------------------------
# 9. meta-device 加载路径初始化 (B1/B2 回归)
# ---------------------------------------------------------------------------
def _xavier_bound(lin) -> float:
    """xavier_uniform_ 的幅值上界 sqrt(6/(fan_in+fan_out)) —— 用于"xavier 是否生效"断言."""
    fan = lin.weight.shape[0] + lin.weight.shape[1]
    return (6.0 / fan) ** 0.5


def check_9_meta_init_path():
    """meta-device 加载路径初始化 (B1/B2 + 出口 bias 回调回归).

    HF `low_cpu_mem_usage` 流程: meta 构建 → `to_empty()` 未初始化显存 →
    `_initialize_missing_keys` 只对缺失模块重新分派 `_init_weights`。该路径有两条坑:
      1. 带 `_fspatial_owned` 跳过标记的子层会被"跳过但仍标记已初始化", 进而使父容器
         被整体跳过 → 必须靠算子 `_reset_parameters` 显式重置核心 (B1) +
         `_fspatial_init` 回调在子层级别兜底 (与遍历顺序无关);
      2. 出口 Linear 带 bias (`bias=True`), 回调必须同时处理 bias —— 否则 xavier 模式下
         bias 保留脏显存 (前向可能 NaN)。
    因此本检查在 identity 与 xavier 两种模式下都走真实 meta→to_empty 路径。
    """
    from accelerate import init_empty_weights

    from eaglevl.model.moon_vit.modeling_vit import MoonViTConfig, MoonVitPretrainedModel

    b0 = float(torch.log(torch.expm1(torch.tensor(1.0 - 1e-7))))
    for mode, exit_pos in (("identity", False), ("xavier", True)):
        cfg = MoonViTConfig(hidden_size=64, num_hidden_layers=2, num_attention_heads=4,
                            intermediate_size=128, patch_size=14, init_pos_emb_height=64,
                            init_pos_emb_width=64, single_stream_exit=True,
                            spatial_alignment={"enable": True, "apply_layers": "all",
                                               "bottleneck_dim": 144, "disparity_heads": 8},
                            projection_alignment={"enable": True, "n_blocks": 2,
                                                  "num_heads": 8, "disparity_heads": 8,
                                                  "init_mode": mode})
        cfg._attn_implementation = "flash_attention_2"
        with init_empty_weights():
            model = MoonVitPretrainedModel(cfg)
        model = model.to_empty(device="cpu")
        missing = [k for k in model.state_dict()
                   if ("spatial_aligns" in k or "projection_fusion" in k)]
        assert missing
        model._initialize_missing_keys(missing_keys=missing, is_quantized=False)

        # (a) ViT 端算子: 几何核心 (B1/B2) + 语义 xavier + 出口零初始化
        op = model.encoder.spatial_aligns[0]
        w = op.geo.mlp_v_global[0].weight
        assert torch.isfinite(w).all() and w.abs().max().item() > 0, "ViT 几何核心未初始化"
        lb = op.geo.mlp_L[2].bias
        assert torch.allclose(lb[0::3], torch.full_like(lb[0::3], b0), atol=1e-5)
        assert (lb[1::3] == 0).all() and (op.geo.mlp_L[2].weight == 0).all()
        assert (op.geo.tau_raw == 0).all()
        assert 0 < op.q_sem.weight.abs().max().item() \
            <= _xavier_bound(op.q_sem) + 1e-6, "语义投影 xavier 未生效"
        assert op.out_proj.weight.abs().max().item() == 0.0, "出口应零初始化 (恒等冷启动)"
        assert all(torch.isfinite(prm).all() and prm.abs().max().item() < 100.0
                   for _, prm in op.named_parameters())

        # (b) 投影层融合块: 几何核心 + 满维 QKVO + FFN + 残差出口
        for blk in model.projection_fusion.blocks:
            assert blk.attn.geo.mlp_v_global[0].weight.abs().max().item() > 0
            assert 0 < blk.attn.to_q.weight.abs().max().item() \
                <= _xavier_bound(blk.attn.to_q) + 1e-6, "QKVO xavier 未生效"
            assert 0 < blk.ffn.fc_in.weight.abs().max().item() \
                <= _xavier_bound(blk.ffn.fc_in) + 1e-6
            # bias 一律严格零 (xavier 模式的出口回调必须覆盖 bias)
            for label, b in (("to_q", blk.attn.to_q.bias), ("to_k", blk.attn.to_k.bias),
                             ("to_v", blk.attn.to_v.bias), ("to_out", blk.attn.to_out.bias),
                             ("fc_in", blk.ffn.fc_in.bias), ("fc_out", blk.ffn.fc_out.bias)):
                assert b is not None and b.abs().max().item() == 0.0, \
                    f"{mode}: {label}.bias 非零 ({b.abs().max().item():.3e}) —— 回调漏了 bias?"
            # 残差出口权重按模式 (identity 严格零 / xavier 非零)
            assert (blk.attn.to_out.weight.abs().max().item() > 0) == exit_pos, mode
            assert (blk.ffn.fc_out.weight.abs().max().item() > 0) == exit_pos, mode
            assert all(torch.isfinite(prm).all() and prm.abs().max().item() < 100.0
                       for _, prm in blk.named_parameters())

        # (c) 独立分派 GeoVacCore 也走生产初始化 (B2 直接路径)
        core = model.projection_fusion.blocks[0].attn.geo
        for prm in core.parameters():
            prm.data.zero_()
        core._is_hf_initialized = False
        model._init_weights(core)
        assert core.mlp_v_global[0].weight.abs().max().item() > 0, "GeoVacCore 分支未生效"
    print("[PASS] 9. meta 路径 (identity + xavier 两模式): ViT 端算子与投影层核心均正确初始化; "
          "QKVO/FFN/出口 bias 严格零 (含 xavier 出口回调), 残差出口按模式, 无脏显存")


def test_full_suite():
    check_1_structure()
    check_8_init_mode_path()
    check_9_meta_init_path()
    check_2_shared_mechanism()
    check_5_lr_groups()
    check_6_core_parity_and_vacuum()
    if torch.cuda.is_available():
        device = torch.device("cuda")
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        check_3_cold_start_and_layout(device, dtype)
        check_4_grad_flow(device, dtype)
        check_7_decisions(device, dtype)
    else:
        check_7_decisions(None, None)
        print("[SKIP] 3/4. 无 CUDA, 跳过 GPU 用例")
    print("\nALL TESTS PASSED — 投影层跨光谱融合 (满维多头条 + ViT 同构核心) 验证通过")


if __name__ == "__main__":
    test_full_suite()
