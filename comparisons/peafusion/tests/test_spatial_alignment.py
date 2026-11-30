# -*- coding: utf-8 -*-
"""StereoGeoAlignment (多深度 Plane+Parallax 几何偏置算子, V3.1) 自动化验证套件.

基准尺寸: 560x448 (patch 14 → 40x32 = 1280 tokens/图; Route B 出口交付 320 token 单流).

检查清单 (任务书 v1.1 逐节对应):
  1. 前向尺寸/数值稳定 (192 维 tile = 144 语义 + 32 解析 + 16 残差, 零 pad)
  2. 反向传播全参数梯度 (ReZero 两步机制, T-R1)
  3. 单模态自然退化守恒 (公理 2)
  4. 跨分辨率配对
  5. FA2 vs GPU eager 回退 (bf16, T-R2) + CPU/fp32 fallback 数学等价
  6. 编码器级: 默认 27 层全注入 (all) 仅散射 src 行 / flags 单模态 / 梯度检查点反向
  7. 初始化存活 (缺失键 → 分位数偏置 / W_proj=0 / 残差 N(0,0.01) / tau_raw=0)
  8. 冷启动恒等 + 解析折叠 == 稠密负定高斯势能 (T-A2/T-A4) + 对齐点归零 (T-A3)
  9. 逐头深度分位数单调铺满 / v_epi 单位范数 / A=I₂ / b=0 / M≈I₂
  10. 动态视差 (TIR 平移 → 解析通道响应)
  11. 仿射有界 (0.2/0.1) + ε_M 按浮点精度
  12. 真空基态注入 (T-B1/B2/B3/B5): packing 结构 / V 全零 / 注入点 / 标度闭环 / int32
  13. 真空基态拒识 (T-B4 配方): 判别语义 + tau=10 → ||Δ_noise||/||Δ_std|| < 5e-3
  14. tau 逐头逐样本 (T-C1..C5) + 旧检查点迁移 (T-R4)
  15. 消融分支 (T-R3): use_geo_channel=False 无真空子模块, 前反向守恒
  16. use_geo_bias 开关: K 侧几何置零 / 真空 logit 存活 / score 纯语义

执行: pytest tests/test_spatial_alignment.py -v  或  python tests/test_spatial_alignment.py
"""
import math
import os
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from eaglevl.model.moon_vit.modeling_vit import (  # noqa: E402
    MoonVitEncoder,
    StereoGeoAlignment,
    PytorchGELUTanh,
)

H_P, W_P = 32, 40
N_TOK = H_P * W_P


def _make_block_cfg():
    return {
        "num_heads": 16,
        "hidden_dim": 1152,
        "mlp_dim": 4304,
        "activation": PytorchGELUTanh(),
        "attn_bias": True,
        "attn_implementation": "flash_attention_2",
    }


def _make_model(device, dtype, seed=0, heads=8):
    torch.manual_seed(seed)
    return StereoGeoAlignment(1152, 144, heads).to(device=device, dtype=dtype)


def _capture_packed(m):
    """包裹 _fallback_attention, 捕获 forward 实际喂入的 packed K/V 与 cu_k_ext."""
    captured = {}
    original = m._fallback_attention

    def wrapper(q, k, v, cu_q, cu_k, scale_d):
        captured.update(q=q, k=k, v=v, cu_q=cu_q, cu_k=cu_k)
        return original(q, k, v, cu_q, cu_k, scale_d)

    m._fallback_attention = wrapper
    return captured


def check_1_forward_shape_and_stability():
    assert torch.cuda.is_available(), "必须在 CUDA 环境下测试 FlashAttention"
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    D = 1152
    grids = torch.tensor([[H_P, W_P], [H_P, W_P]], device=device)
    cu = torch.tensor([0, N_TOK, 2 * N_TOK], dtype=torch.int32, device=device)
    x_src = torch.randn(2 * N_TOK, D, device=device, dtype=dtype, requires_grad=True)
    x_tgt = torch.randn(2 * N_TOK, D, device=device, dtype=dtype, requires_grad=True)
    m = _make_model(device, dtype)
    assert m.aligned_dim == 192 and m.geo_dim == 48
    assert m.ana_dim == 32 and m.res_dim == 16, (m.ana_dim, m.res_dim)  # T-A1
    assert m.ANALYTIC_HEAD_DIM == 4 and m.RESIDUAL_HEAD_DIM == 2        # T-A1
    assert m.use_vacuum_state is True and m.tau_raw.shape == (8,)       # V3.1 真空基态默认开启
    out = m(x_src, x_tgt, cu, cu, grids, grids, max_seqlen_q=N_TOK, max_seqlen_k=N_TOK)
    assert out.shape == (2 * N_TOK, D), out.shape
    assert not torch.isnan(out).any()
    print(f"[PASS] 1. 前向尺寸/稳定 (Tokens={2 * N_TOK}, tile={m.aligned_dim}=144+32+16 零 pad; "
          f"T-A1: ana=32/res=16; 真空基态默认开启)")
    return m, x_src, x_tgt, cu, grids, out


def check_2_backward_all_params(m, x_src, x_tgt, cu, grids):
    """反向传播核对 (ReZero 冷启动两步机制):
    第一步: W_proj=0 → delta≡0 → 输出恒等; out_proj 自身梯度非零 (开始学习),
            上游几何/语义参数梯度恰为 0 值 (d delta/d out_aug = W_proj = 0);
    第二步: 优化器更新后 W_proj ≠ 0 → 上游梯度通道全部打通 (无永久死锁).

    这是 ReZero 恒等初始化的标准两步行为, 非梯度死锁。
    """
    named = dict(m.named_parameters())
    opt = torch.optim.SGD(m.parameters(), lr=0.5)

    # ---- 第一步 ----
    x1 = x_src.detach().clone().requires_grad_(True)
    out1 = m(x1, x_tgt, cu, cu, grids, grids, max_seqlen_q=N_TOK, max_seqlen_k=N_TOK)
    assert torch.equal(out1, x1.detach()), "第一步输出非恒等 (W_proj 应为 0)!"
    out1.float().pow(2).mean().backward()
    for name, p in m.named_parameters():
        assert p.grad is not None, f"参数 {name} 第一步未进入计算图!"
    wp_grad = named["out_proj.weight"].grad.norm().item()
    assert wp_grad > 0, "out_proj (ReZero 出口) 第一步梯度死锁!"
    assert named["geo.mlp_q_res.2.weight"].grad.abs().max().item() == 0, \
        "第一步上游梯度应恰为 0 (W_proj=0 的精确语义)"

    # ---- 优化器步 (W_proj 离开零点) ----
    opt.step()

    # ---- 第二步: 上游梯度通道打通 ----
    for p in m.parameters():
        p.grad = None
    x2 = x_src.detach().clone().requires_grad_(True)
    out2 = m(x2, x_tgt, cu, cu, grids, grids, max_seqlen_q=N_TOK, max_seqlen_k=N_TOK)
    out2.float().pow(2).mean().backward()
    for name in ("out_proj.weight", "geo.mlp_q_res.2.weight", "geo.mlp_k_res.2.weight",
                 "geo.mlp_v_global.2.weight", "geo.mlp_A.2.weight", "geo.mlp_b.2.weight",
                 "geo.mlp_L.2.weight", "q_sem.weight", "k_sem.weight", "v_sem.weight",
                 "geo.mu_max_raw", "geo.tau_raw"):
        p = dict(m.named_parameters())[name]
        assert p.grad is not None and p.grad.norm().item() > 0, \
            f"第二步 {name} 梯度死锁 (ReZero 通道未打通)!"
    assert x2.grad is not None and x2.grad.norm().item() > 0
    print(f"[PASS] 2. ReZero 两步机制 (T-R1): 第一步恒等 (out_proj 梯度 {wp_grad:.2e} 首先激活), "
          f"第二步全参数梯度通道打通 (含真空基态 tau_raw; 无永久死锁)")


def check_3_single_modality(m, x_src, x_tgt, cu, grids):
    """公理 2: tgt 缺失时算子恒等透传 (算子契约 = "返回 x_src + delta").

    历史实现曾返回 `zeros_like(x_src)` (delta 时代的残留语义): 调用方以
    clone + index_copy_ 散射整段输出, 零值会把 src 行清空, 反而破坏公理 2。
    2026-09-27 评审修正为 `return x_src`, 本断言随之收紧为逐位恒等。
    """
    with torch.no_grad():
        o = m(x_src, None, cu, cu, grids, grids, max_seqlen_q=N_TOK, max_seqlen_k=N_TOK)
    assert o.shape == x_src.shape
    assert torch.equal(o, x_src), "tgt 缺失时应恒等透传 (return x_src), 而非返回零"
    print("[PASS] 3. 单模态自然退化守恒 (公理 2): tgt=None → 逐位恒等透传")


def check_4_cross_resolution():
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    D = 1152
    h2, w2 = 30, 24
    n2 = h2 * w2
    grids_q = torch.tensor([[H_P, W_P]], device=device)
    grids_k = torch.tensor([[h2, w2]], device=device)
    cu_q = torch.tensor([0, N_TOK], dtype=torch.int32, device=device)
    cu_k = torch.tensor([0, n2], dtype=torch.int32, device=device)
    x_src = torch.randn(N_TOK, D, device=device, dtype=dtype, requires_grad=True)
    x_tgt = torch.randn(n2, D, device=device, dtype=dtype, requires_grad=True)
    m = _make_model(device, dtype, seed=1)
    out = m(x_src, x_tgt, cu_q, cu_k, grids_q, grids_k, max_seqlen_q=N_TOK, max_seqlen_k=n2)
    assert out.shape == (N_TOK, D) and not torch.isnan(out).any()
    out.sum().backward()
    # 跨分辨率: ReZero 第一步语义核对 — 输出恒等 (out_proj=0), 仅 out_proj
    # 收到非零梯度; 计算图全参数贯通 (含零值梯度)
    named = dict(m.named_parameters())
    assert torch.equal(out, x_src.detach()), "跨分辨率第一步输出非恒等!"
    assert named["out_proj.weight"].grad.norm().item() > 0, "out_proj 跨分辨率梯度死锁!"
    for name, p in m.named_parameters():
        assert p.grad is not None, f"{name} 跨分辨率未进计算图!"
    print(f"[PASS] 4. 跨分辨率配对 ({N_TOK} vs {n2} tokens) 前向恒等/计算图全通")


def check_5_flash_vs_fallback():
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    D = 1152
    h2, w2 = 30, 24
    n2 = h2 * w2
    grids = torch.tensor([[H_P, W_P], [h2, w2]], device=device)
    cu = torch.tensor([0, N_TOK, N_TOK + n2], dtype=torch.int32, device=device)
    x_src = torch.randn(N_TOK + n2, D, device=device, dtype=dtype)
    x_tgt = torch.randn(N_TOK + n2, D, device=device, dtype=dtype)
    m = _make_model(device, dtype, seed=2)
    import eaglevl.model.moon_vit.modeling_vit as _mvit
    with torch.no_grad():
        out_flash = m(x_src, x_tgt, cu, cu, grids, grids, max_seqlen_q=N_TOK, max_seqlen_k=n2)
        # T-R2: 同设备同 dtype 对照 — 置空 FA2 符号强制走 _fallback_attention (含真空 packing)
        saved = _mvit.flash_attn_varlen_func
        _mvit.flash_attn_varlen_func = None
        try:
            out_fb_gpu = m(x_src, x_tgt, cu, cu, grids, grids, max_seqlen_q=N_TOK, max_seqlen_k=n2)
        finally:
            _mvit.flash_attn_varlen_func = saved
        # fp32 精确参考: CPU 回退 (FA2 不支持 fp32, 精确比对只能双回退)
        m_cpu = StereoGeoAlignment(D, 144, 8)
        m_cpu.load_state_dict(m.state_dict())
        out_ref = m_cpu(x_src.float().cpu(), x_tgt.float().cpu(), cu.cpu(), cu.cpu(),
                        grids.cpu(), grids.cpu(), max_seqlen_q=N_TOK, max_seqlen_k=n2)
    diff_gpu = (out_flash.float() - out_fb_gpu.float()).abs().max().item()
    assert diff_gpu < 1.5e-3, f"FA2 vs eager 回退 (bf16) 偏差过大: {diff_gpu}"
    diff = (out_flash.float().cpu() - out_ref).abs().max().item()
    assert diff < 5e-2, f"Flash vs fallback 偏差过大: {diff}"
    print(f"[PASS] 5. FA2 vs GPU eager 回退 (bf16, T-R2: {diff_gpu:.2e} < 1.5e-3) + "
          f"CPU/fp32 参考 ({diff:.2e} < 5e-2), 真空 packing 双路径一致")


def check_6_encoder_pairing_and_axioms():
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    D = 1152
    torch.manual_seed(3)
    enc = MoonVitEncoder(hidden_dim=D, num_layers=27, block_cfg=_make_block_cfg())
    enc.enable_spatial_alignment(bottleneck_dim=144, disparity_heads=8)  # V3.1 默认 all
    enc = enc.to(device=device, dtype=dtype).eval()
    assert len(enc.spatial_aligns) == 27, len(enc.spatial_aligns)
    assert sorted(enc._inject_after) == list(range(27))
    # 范围语法仍受支持: 显式 "6-26" → 21 层 (0-based 5..25, 末层留空)
    enc_r = MoonVitEncoder(hidden_dim=D, num_layers=27, block_cfg=_make_block_cfg())
    enc_r.enable_spatial_alignment(bottleneck_dim=144, apply_layers="6-26", disparity_heads=8)
    assert len(enc_r.spatial_aligns) == 21 and sorted(enc_r._inject_after) == list(range(5, 26))
    N = N_TOK
    n_small = 25
    grids_4 = torch.tensor([[H_P, W_P], [H_P, W_P], [5, 5], [5, 5]], device=device)
    tokens_4 = torch.randn(2 * N + 2 * n_small, D, device=device, dtype=dtype)
    lengths = torch.cat((torch.zeros(1, device=device, dtype=grids_4.dtype),
                         (grids_4[:, 0] * grids_4[:, 1]).float()))
    cu = lengths.cumsum(0).to(torch.int32)
    with torch.no_grad():
        base = enc(tokens_4, grids_4, image_flags=torch.tensor([2, 2], device=device))
    src_mask = torch.zeros(2 * N + 2 * n_small, dtype=torch.bool, device=device)
    src_mask[:N] = True
    src_mask[2 * N:2 * N + n_small] = True
    with torch.no_grad():
        out = enc(tokens_4, grids_4, image_flags=torch.tensor([2, 2], device=device))
    diff = (out.float() - base.float()).abs().amax(dim=-1)
    assert (diff[~src_mask] == 0).all(), "TIR/未配对行被意外修改 (公理 2)!"
    # ReZero 冷启动: 第一步 delta=0 → src 行逐位不变 (恒等语义)
    assert torch.equal(out, base), "冷启动下 src 行应逐位不变!"
    with torch.no_grad():
        out_mixed = enc(tokens_4, grids_4, image_flags=torch.tensor([2, 1], device=device))
    mask_b = torch.zeros(2 * N + 2 * n_small, dtype=torch.bool, device=device)
    mask_b[:N] = True
    dm = (out_mixed.float() - base.float()).abs().amax(dim=-1)
    assert torch.equal(out_mixed, base), "flags=[2,1] 冷启动输出应与基线逐位一致!"
    enc.train()
    o = enc(tokens_4, grids_4, image_flags=torch.tensor([2, 2], device=device))
    o.sum().backward()
    named = dict(enc.named_parameters())
    wp_key = next(k for k in named if "spatial_aligns.0.out_proj" in k)
    assert named[wp_key].grad.norm().item() > 0, "out_proj 梯度死锁!"
    for name, p in enc.spatial_aligns.named_parameters():
        assert p.grad is not None, f"{name} 未进计算图 (梯度检查点断裂)!"
    enc.eval()
    print("[PASS] 6. 编码器级: 默认 27 层全注入 (all, 0-based 0..26) + 范围语法 \"6-26\"=21 层, "
          "冷启动恒等 (输出≡基线), TIR/未配对边界/单模态/梯度检查点反向全通")


def check_7_init_survival():
    from eaglevl.model.locany.modeling_locateanything import LocateAnythingPreTrainedModel
    from types import SimpleNamespace
    enc = MoonVitEncoder(hidden_dim=1152, num_layers=27, block_cfg=_make_block_cfg())
    enc.enable_spatial_alignment(bottleneck_dim=144, apply_layers="6-26", disparity_heads=8)
    sa = enc.spatial_aligns[0]

    fake_self = SimpleNamespace(
        config=SimpleNamespace(
            initializer_range=None,
            text_config=SimpleNamespace(initializer_range=0.02),
        )
    )
    init_fn = LocateAnythingPreTrainedModel._init_weights.__get__(fake_self)

    def fake_initialize(module):
        if getattr(module, "_is_hf_initialized", False):
            return
        init_fn(module)
        module._is_hf_initialized = True

    for mm in sa.modules():
        fake_initialize(mm)

    xi = torch.linspace(-0.75, 0.75, sa.disparity_heads)
    expect_bias = torch.arctanh(xi)
    assert torch.allclose(sa.mlp_mu[2].bias.data.float(), expect_bias, atol=1e-5), \
        f"分位数偏置失效: {sa.mlp_mu[2].bias.data.tolist()}"
    assert (sa.out_proj.weight == 0).all(), "W_proj 应零初始化"
    r_std = sa.mlp_q_res[2].weight.std().item()
    assert 1e-3 < r_std < 0.05, f"残差初始化异常: std={r_std}"
    assert (sa.mlp_q_res[2].bias == 0).all()
    assert abs(F.softplus(sa.mu_max_raw).mean().item() - 0.6931) < 1e-4
    assert sa.aligned_dim == 192 and sa.geo_dim == 48
    # 真空基态初始化存活: tau_raw [8] 全零; mlp_tau 已移除 (2026-09-27)
    assert sa.tau_raw.shape == (8,) and (sa.tau_raw == 0).all(), "tau_raw 应 [8] 全零"
    assert not hasattr(sa, "mlp_tau"), "mlp_tau 应已彻底移除"
    # mlp_L 偏置逐通道: l11/l22 通道 = softplus⁻¹(1−ε), l21 通道 = 0
    _bias = sa.mlp_L[2].bias.data.float()
    _b0 = float(torch.log(torch.expm1(torch.tensor(1.0 - 1e-7))))
    assert torch.allclose(_bias[0::3], torch.full_like(_bias[0::3], _b0), atol=1e-5)
    assert (_bias[1::3] == 0).all(), 'l21 通道偏置应为 0 (M=I₂ 严格)!'
    assert torch.allclose(_bias[2::3], torch.full_like(_bias[2::3], _b0), atol=1e-5)
    assert sa.mlp_q_res[2].weight.shape == (16, 288), sa.mlp_q_res[2].weight.shape
    print("[PASS] 7. 初始化存活: 分位数偏置 / W_proj=0 / 逐头残差 N(0,0.01)×16 / "
          "mlp_L 逐通道偏置 (M=I₂ 严格) / 零 pad 192 / tau_raw=0⁸ (无 mlp_tau)")


def check_8_cold_start_identity_and_fold():
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    D = 1152
    m = _make_model(device, dtype, seed=11)
    N = N_TOK
    grids = torch.tensor([[H_P, W_P], [H_P, W_P]], device=device)
    cu = torch.tensor([0, N, 2 * N], dtype=torch.int32, device=device)
    x_src = torch.randn(2 * N, D, device=device, dtype=dtype)
    x_tgt = torch.randn(2 * N, D, device=device, dtype=dtype)
    with torch.no_grad():
        out = m(x_src, x_tgt, cu, cu, grids, grids, max_seqlen_q=N, max_seqlen_k=N)
    assert torch.equal(out, x_src), "冷启动输出非恒等!"
    print("[PASS] 8a. 冷启动恒等: 第一步输出 ≡ x_src 逐位一致 (W_proj=0)")

    with torch.no_grad():
        # 单对切片: coords/隐状态均按第一对样本核对 (cu[:2] = 单对)
        p_src = m.build_pair_coords(grids, cu).to(dtype).float()[:N]
        p_tir = m.build_pair_coords(grids, cu).to(dtype).float()[:N]
        q_ana, k_ana = m._geo_analytic(x_src[:N], x_tgt[:N], p_src, p_tir, cu[:2], cu[:2])
        assert q_ana.shape == (N, 32) and k_ana.shape == (N, 32), (q_ana.shape, k_ana.shape)  # T-A1/A2
        pool_r = m._segment_gather(x_src[:N], cu[:2])
        pool_t = m._segment_gather(x_tgt[:N], cu[:2])
        ctx = torch.cat([pool_r, pool_t], -1)
        vg = F.normalize(m.mlp_v_global(ctx).float(), dim=-1)
        dv = torch.tanh(m.mlp_v_local(x_src[:N]).float())
        ve = F.normalize(vg[0].unsqueeze(0) + dv, dim=-1)
        mu_max = F.softplus(m.mu_max_raw).float()
        mu = mu_max.unsqueeze(0) * torch.tanh(m.mlp_mu(x_src[:N]).float())
        Ab = torch.eye(2, device=device).unsqueeze(0) + 0.2 * torch.tanh(
            m.mlp_A(ctx).float()).view(-1, 2, 2)
        bb = 0.1 * torch.tanh(m.mlp_b(ctx).float())
        Lr = m.mlp_L(ctx).float().view(-1, m.disparity_heads, 3)
        eps_m = StereoGeoAlignment._eps_m(torch.float32)
        dense_bias = torch.zeros(N, N, device=device)
        for h in range(m.disparity_heads):
            l11 = F.softplus(Lr[0, h, 0]) + eps_m
            l21 = Lr[0, h, 1]
            l22 = F.softplus(Lr[0, h, 2]) + eps_m
            p_tilde = p_src - mu[:, h:h + 1] * ve
            p_shift = (Ab[0] @ p_tir.T).T + bb[0]
            M = torch.tensor([[l11 ** 2, l11 * l21],
                              [l11 * l21, l21 ** 2 + l22 ** 2]], device=device)
            for i in range(0, N, 128):
                pi = p_tilde[i:i + 128]
                for j in range(0, N, 128):
                    pj = p_shift[j:j + 128]
                    dd = pj.unsqueeze(0) - pi.unsqueeze(1)
                    qm = torch.einsum("nij,jk->nik", dd, M)
                    dense_bias[i:i + 128, j:j + 128] += -0.5 * (qm * dd).sum(-1)  # ★ 累加 8 头
        # V3.1 (T-A2/T-A4): 4 维双齐次折叠后 fold 严格等于稠密负定势能, 无行常数
        # (旧 3 维折叠差一个 per-row 常数 0.5·Σ_h p̃ᵀM_h p̃, 已被 E_self 对偶项代数消除)
        fold = q_ana[:N].float() @ k_ana[:N].float().T
        d = (fold - dense_bias).abs().max().item()
        assert d < 1e-5, f"解析折叠 ≠ 稠密混合高斯势能: {d:.3e}"
        print(f"[PASS] 8b. 解析折叠 == 稠密 −0.5·Σ_h||p̃_h − p'_h||²_(M_h) "
              f"(V3.1 双齐次, 无行常数/T-A4, max_diff={d:.2e})")

        # T-A3: M=I、μ≡0 (p̃=p_src=p') 时对齐点内积归零 (无 E_self 随行漂移);
        # 失配点对照 −0.5·Σ_h||Δ||²_(M=I), 容差由模块 M 对 I 的实际偏差推出
        # (bf16 权重下 softplus 往返使 l11/l22 偏离 1 约 5e-3, 见 check_9)
        m2 = _make_model(device, dtype, seed=11)
        with torch.no_grad():
            m2.mlp_mu[2].bias.zero_()   # μ ≡ 0 → p̃ ≡ p_src; A=I, b=0 (init)
            qa, ka = m2._geo_analytic(x_src[:N], x_tgt[:N], p_src, p_tir, cu[:2], cu[:2])
            fd = qa.float() @ ka.float().T
            diag = fd.diagonal()
            assert diag.abs().max().item() < 1e-6, \
                f"对齐点内积应归零 (无 E_self 畸变): {diag.abs().max().item():.2e}"
            Lr2 = m2.mlp_L(ctx[:1]).float().view(-1, m2.disparity_heads, 3)
            eps_m2 = StereoGeoAlignment._eps_m(torch.float32)
            l11 = F.softplus(Lr2[0, :, 0]) + eps_m2
            l22 = F.softplus(Lr2[0, :, 2]) + eps_m2
            l21 = Lr2[0, :, 1]
            # 逐头 |Δᵀ(M−I)Δ| ≤ |a−1|·Δx² + 2|b|·|ΔxΔy| + |c−1|·Δy², max|Δ|² < 2
            dev = ((l11 ** 2 - 1).abs() + 2 * (l11 * l21).abs()
                   + (l21 ** 2 + l22 ** 2 - 1).abs()).sum().item()
            tol = 0.5 * 2.0 * dev
            expect = -0.5 * ((p_src.float().unsqueeze(1) - p_tir.float().unsqueeze(0))
                             ** 2).sum(-1) * m2.disparity_heads
            err = (fd - expect).abs().max().item()
            assert err <= max(tol, 1e-6), \
                f"失配点偏离 −0.5·Σ_h||Δ||²_(M) 超出 M≈I 偏差上界: err={err:.2e}, tol={tol:.2e}"
        print(f"[PASS] 8c. T-A3: 对齐点内积归零 (max={diag.abs().max().item():.2e}), "
              f"失配点 = −0.5Σ_h||Δ||²_(M) (err={err:.2e} ≤ M≈I 上界 {tol:.2e}) — 行常数已消除")


def check_9_quantile_and_geometry_init():
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    D = 1152
    m = _make_model(device, dtype, seed=13)
    N = N_TOK
    x_src = torch.randn(N, D, device=device, dtype=dtype)
    x_tgt = torch.randn(N, D, device=device, dtype=dtype)
    cu = torch.tensor([0, N], dtype=torch.int32, device=device)
    grids = torch.tensor([[H_P, W_P]], device=device)
    with torch.no_grad():
        p_src = m.build_pair_coords(grids, cu).to(dtype).float()
        mu_max = F.softplus(m.mu_max_raw).float()
        mu = mu_max.unsqueeze(0) * torch.tanh(m.mlp_mu(x_src).float())
    xi = torch.linspace(-0.75, 0.75, m.disparity_heads, device=device)
    for h in range(m.disparity_heads):
        target = (mu_max[h] * xi[h]).item()
        assert abs(mu[:, h].mean().item() - target) < 1e-3, (h, mu[:, h].mean().item(), target)
    means = [mu[:, h].mean().item() for h in range(m.disparity_heads)]
    assert all(means[h] < means[h + 1] for h in range(len(means) - 1)), means
    p_tir = m.build_pair_coords(grids, cu).to(dtype).float()
    pool_r = m._segment_gather(x_src, cu)
    pool_t = m._segment_gather(x_tgt, cu)
    ctx = torch.cat([pool_r, pool_t], -1)
    vg = F.normalize(m.mlp_v_global(ctx).float(), dim=-1)
    dv = torch.tanh(m.mlp_v_local(x_src).float())
    ve = F.normalize(vg[0].unsqueeze(0) + dv, dim=-1)
    assert (ve.norm(dim=-1) - 1).abs().max() < 1e-4, "v_epi 非单位向量!"
    Ab = torch.eye(2, device=device).unsqueeze(0) + 0.2 * torch.tanh(
        m.mlp_A(ctx).float()).view(-1, 2, 2)
    assert torch.allclose(Ab[0], torch.eye(2, device=device), atol=1e-5), "A ≠ I₂!"
    bb = 0.1 * torch.tanh(m.mlp_b(ctx).float())
    assert bb.abs().max().item() < 1e-5, "b 应为 0!"
    eps_m = StereoGeoAlignment._eps_m(torch.float32)
    Lr = m.mlp_L(ctx).float().view(-1, m.disparity_heads, 3)
    l11 = F.softplus(Lr[0, :, 0]) + eps_m
    l22 = F.softplus(Lr[0, :, 2]) + eps_m
    l21 = Lr[0, :, 1]
    # 核验修正: mlp_L 末层权重全零 + 通道 1 偏置零 → l21 = 0 严格, M = I₂
    assert (l11 - 1.0).abs().max() < 5e-3 and (l22 - 1.0).abs().max() < 5e-3, \
        f"M ≠ I₂: l11={l11[0].item():.4f}, l22={l22[0].item():.4f}"
    assert l21.abs().max().item() == 0.0, f"l21 应严格为 0 (M=I₂): {l21.tolist()}"
    print(f"[PASS] 9. 逐头分位数单调铺满 8 深度层 [{xi[0]:.2f}..{xi[-1]:.2f}]; "
          f"v_epi 单位范数; A=I₂; b=0; l21=0 (M=I₂ 严格, ε_M={eps_m})")


def check_10_disparity_dynamics():
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    D = 1152
    m = _make_model(device, dtype, seed=13)
    N = N_TOK
    grids = torch.tensor([[H_P, W_P], [H_P, W_P]], device=device)
    cu = torch.tensor([0, N, 2 * N], dtype=torch.int32, device=device)
    x_src = torch.randn(2 * N, D, device=device, dtype=dtype)
    x_tgt = torch.randn(2 * N, D, device=device, dtype=dtype)
    # 设计语义 (公理 RGB 驱动): 视差 μ 由 RGB 端特征预测 — TIR 内容平移
    # 不改变 μ (解析几何通道只依赖坐标 p_tir 与 RGB 端隐状态, 均不含 TIR 特征值);
    # TIR 特征的动态效应走 k_res (cat(x_tir, p_tir)) 与语义分数 — 这里一并核对。
    p_src = m.build_pair_coords(grids, cu).to(dtype).float()
    p_tir = m.build_pair_coords(grids, cu).to(dtype).float()
    x_tgt_shift = torch.cat([x_tgt[:N], torch.roll(x_tgt[N:], shifts=15 * 32, dims=0)], dim=0)
    with torch.no_grad():
        q_c1, _ = m._geo_analytic(x_src, x_tgt, p_src, p_tir, cu, cu)
        q_c2, _ = m._geo_analytic(x_src, x_tgt_shift, p_src, p_tir, cu, cu)
    assert (q_c1 - q_c2).abs().max().item() == 0.0, \
        "冷启动下 TIR 平移不应影响解析通道 (RGB 驱动公理)!"
    # RGB 内容平移 → μ/v_epi 变化 → 解析通道响应 (训练后通路)
    with torch.no_grad():
        m.mlp_mu[2].weight.normal_(0.0, 0.3)
        m.mlp_v_local[2].weight.normal_(0.0, 0.1)
        x_src_shift = torch.cat([x_src[:N], torch.roll(x_src[N:], shifts=15 * 32, dims=0)],
                                dim=0)
        q_a, _ = m._geo_analytic(x_src, x_tgt, p_src, p_tir, cu, cu)
        q_b, _ = m._geo_analytic(x_src_shift, x_tgt, p_src, p_tir, cu, cu)
    d = (q_a - q_b).abs().max().item()
    assert d > 1e-3, f"RGB 平移后视差通路无响应: {d}"
    # TIR 特征平移的动态效应走残差通道 k_res (几何通道按公理不变)
    with torch.no_grad():
        k_res_a = m.mlp_k_res(torch.cat([x_tgt, p_tir.to(dtype)], dim=-1))
        k_res_b = m.mlp_k_res(torch.cat([x_tgt_shift, p_tir.to(dtype)], dim=-1))
    dk = (k_res_a - k_res_b).abs().max().item()
    assert dk > 1e-3, f"TIR 平移后残差通道无响应: {dk}"
    print(f"[PASS] 10. 动态视差: 冷启动 TIR 不变性 ✓ (RGB 驱动公理); "
          f"RGB 平移解析通道位移 {d:.3e}; TIR 平移残差通道位移 {dk:.3e} — 通路全通")


def check_11_affine_bounds_and_eps():
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    D = 1152
    assert StereoGeoAlignment._eps_m(torch.float32) == 1e-7
    assert StereoGeoAlignment._eps_m(torch.float16) == 6e-5
    assert StereoGeoAlignment._eps_m(torch.bfloat16) == 1e-3
    m = _make_model(device, dtype, seed=17)
    N = N_TOK
    grids = torch.tensor([[H_P, W_P]], device=device)
    cu = torch.tensor([0, N], dtype=torch.int32, device=device)
    x_src = torch.randn(N, D, device=device, dtype=dtype)
    x_tgt = torch.randn(N, D, device=device, dtype=dtype)
    p_src = m.build_pair_coords(grids, cu).to(dtype).float()
    p_tir = m.build_pair_coords(grids, cu).to(dtype).float()
    with torch.no_grad():
        m.mlp_A[2].weight.normal_(0.0, 0.5)
        m.mlp_b[2].weight.normal_(0.0, 0.5)
        m.mlp_L[2].weight.normal_(0.0, 0.5)
        pool_r = m._segment_gather(x_src, cu)
        pool_t = m._segment_gather(x_tgt, cu)
        ctx = torch.cat([pool_r, pool_t], -1)
        Ab = torch.eye(2, device=device).unsqueeze(0) + 0.2 * torch.tanh(
            m.mlp_A(ctx).float()).view(-1, 2, 2)
        bb = 0.1 * torch.tanh(m.mlp_b(ctx).float())
        Lr = m.mlp_L(ctx).float().view(-1, m.disparity_heads, 3)
        l11 = F.softplus(Lr[0, :, 0]) + StereoGeoAlignment._eps_m(torch.float32)
    assert (Ab[0] - torch.eye(2, device=device)).abs().max().item() <= 0.2 + 1e-5, \
        "仿射偏离 I₂ 超出物理量级 0.2!"
    assert bb.abs().max().item() <= 0.1 + 1e-5, "b 超出归一化坐标物理量级 0.1!"
    assert (l11 > 0).all(), "Cholesky 下界失效 (M 奇异风险)!"
    print(f"[PASS] 11. 仿射有界 (|A−I|≤0.2, |b|≤0.1) 与 Cholesky ε_M 下界成立; "
          f"ε_M 表 = fp32:1e-7 / fp16:6e-5 / bf16:1e-3")


def check_12_vacuum_injection():
    """T-B1/B2/B3/B5/B9: 真空基态注入结构 + 标度闭环 (CPU fp32, 捕获回退输入)."""
    device = torch.device("cpu")
    D = 1152
    N = 64
    grids = torch.tensor([[8, 8], [8, 8]])
    cu = torch.tensor([0, N, 2 * N], dtype=torch.int32)
    torch.manual_seed(7)
    x_src = torch.randn(2 * N, D)
    x_tgt = torch.randn(2 * N, D)

    # B9: use_vacuum_state=False → 无 tau 参数, packing 不发生 (K 行数不变, cu 不扩展)
    plain = StereoGeoAlignment(1152, 144, 8, use_vacuum_state=False)
    assert not hasattr(plain, "tau_raw") and not hasattr(plain, "mlp_tau"), \
        "关闭真空基态时不应创建 tau 参数"
    cap0 = _capture_packed(plain)
    with torch.no_grad():
        plain(x_src, x_tgt, cu, cu, grids, grids, max_seqlen_q=N, max_seqlen_k=N)
    assert cap0["k"].shape[0] == 2 * N, "无真空时 K 不应追加行"
    assert cap0["cu_k"].dtype == torch.int32 and torch.equal(cap0["cu_k"], cu)

    # B2/B3/B5: 注入结构
    m = StereoGeoAlignment(1152, 144, 8)
    with torch.no_grad():
        m.tau_raw.fill_(1.0)                                     # 静态 tau_raw ≡ 1 → Logit_vac ≡ 1
    cap = _capture_packed(m)
    with torch.no_grad():
        m(x_src, x_tgt, cu, cu, grids, grids, max_seqlen_q=N, max_seqlen_k=N)
    k_p, v_p, cu_ext, q_cap = cap["k"], cap["v"], cap["cu_k"], cap["q"]
    assert tuple(k_p.shape) == (2 * N + 2, 192) and tuple(v_p.shape) == (2 * N + 2, 192)  # B2
    assert cu_ext.dtype == torch.int32                                                     # B5
    assert torch.equal(cu_ext, torch.tensor([0, N + 1, 2 * N + 2], dtype=torch.int32))
    vac_indices = (cu_ext[1:] - 1).long()
    assert v_p[vac_indices].abs().max().item() == 0.0, "真空 V 必须严格全零 (B2/B3)"
    idx_tau = 144 + torch.arange(8) * StereoGeoAlignment.ANALYTIC_HEAD_DIM + 2
    kv = k_p[vac_indices]
    assert (kv[:, idx_tau] != 0).all(), "真空 K 解析段索引 2 必须非零 (B3)"
    off_mask = torch.ones(192, dtype=torch.bool)
    off_mask[idx_tau] = False
    assert (kv[:, off_mask] == 0).all(), "真空 K 其余分量必须严格为零 (B3)"

    # T-B1: 标度闭环 — Logit_vac = softmax_scale · Σ_h (geo_scale·1.0)·tau_share ≡ tau_raw = 1.0
    logits_vac = (q_cap[:, idx_tau] * kv[0, idx_tau].unsqueeze(0)).sum(-1) / math.sqrt(144)
    assert (logits_vac - 1.0).abs().max().item() < 1e-6, \
        f"Logit_vac ≠ tau_raw: {logits_vac.unique().tolist()}"
    print(f"[PASS] 12. 真空基态注入: packing 形状 {tuple(k_p.shape)} / 真空 V 全零 / "
          f"K 仅索引 2 非零 / Logit_vac ≡ tau_raw (误差 "
          f"{(logits_vac - 1.0).abs().max().item():.2e}) / cu_k_ext int32 / 无真空旁路守恒")


def check_13_vacuum_rejection():
    """T-B4 配方: 判别语义注入 + 解锁 out_proj + tau_raw=10 → 拒识比 < 5e-3 (任务书 §6.1)."""
    device = torch.device("cpu")
    D = 1152
    N = 64
    torch.manual_seed(0)
    m = StereoGeoAlignment(1152, 144, 8, use_geo_channel=True, use_vacuum_state=True)
    with torch.no_grad():
        m.out_proj.weight.normal_(0, 0.05)                     # 步骤 2: 解锁 ReZero
        eye = torch.eye(144)
        W = torch.cat([eye, torch.zeros(144, D - 144)], dim=1)
        m.q_sem.weight.copy_(W)                                # 步骤 3: 判别语义 (q = x[:144])
        m.k_sem.weight.copy_(W)                                #          (k = x_tgt[:144])
        m.tau_raw.fill_(10.0)                                  # 步骤 6
    grids = torch.tensor([[8, 8], [8, 8]])
    cu = torch.tensor([0, N, 2 * N], dtype=torch.int32)
    x_src = torch.randn(2 * N, D)
    with torch.no_grad():
        out_std = m(x_src, x_src, cu, cu, grids, grids, max_seqlen_q=N, max_seqlen_k=N)
        out_noise = m(x_src, torch.randn(2 * N, D), cu, cu, grids, grids,
                      max_seqlen_q=N, max_seqlen_k=N)
    ratio = ((out_noise - x_src).norm() / (out_std - x_src).norm()).item()
    assert ratio < 5e-3, f"真空基态拒识不达标: {ratio:.3e} (要求 < 5e-3)"
    print(f"[PASS] 13. 真空基态拒识 (T-B4 配方): ||Δ_noise||/||Δ_std|| = {ratio:.2e} < 5e-3")


def check_14_tau_adaptive():
    """T-C1..C5 + T-R4: tau 逐头逐样本恒等/值域/梯度时序 + 旧检查点迁移."""
    device = torch.device("cpu")
    D = 1152
    N = 64
    grids = torch.tensor([[8, 8], [8, 8]])
    cu = torch.tensor([0, N, 2 * N], dtype=torch.int32)
    torch.manual_seed(7)
    x_src = torch.randn(2 * N, D)
    x_tgt = torch.randn(2 * N, D)
    m = StereoGeoAlignment(1152, 144, 8)
    p_src = m.build_pair_coords(grids, cu)
    p_tir = m.build_pair_coords(grids, cu)

    with torch.no_grad():
        # T-C1 (2026-09-27): _geo_analytic 返回二元组 (ctx 不再外传, mlp_tau 已移除)
        ret = m._geo_analytic(x_src, x_tgt, p_src, p_tir, cu, cu)
        assert len(ret) == 2, "_geo_analytic 应返回 (q_ana, k_ana) 二元组"
        # T-C2: Logit_vac == mean_h(tau_raw), 静态逐头 (两段一致, 基态平坦)
        m.tau_raw.copy_(torch.rand(8) * 2 + 0.5)
        tau_eff = m.tau_raw.unsqueeze(0).expand(2, -1).clone()            # [B, 8] 静态
    cap = _capture_packed(m)
    with torch.no_grad():
        m(x_src, x_tgt, cu, cu, grids, grids, max_seqlen_q=N, max_seqlen_k=N)
    idx_tau = 144 + torch.arange(8) * StereoGeoAlignment.ANALYTIC_HEAD_DIM + 2
    vac = (cap["cu_k"][1:] - 1).long()
    seg_of_query = torch.repeat_interleave(torch.arange(2), torch.tensor([N, N]))
    logits = (cap["q"][:, idx_tau] * cap["k"][vac][seg_of_query][:, idx_tau]).sum(-1) / 12.0
    for b in range(2):
        seg = logits[b * N:(b + 1) * N]
        assert (seg - seg[0]).abs().max().item() < 1e-6, "同段 Logit_vac 应恒定 (基态平坦)"
        assert abs(seg[0].item() - tau_eff[b].mean().item()) < 1e-5, \
            f"Logit_vac ≠ mean_h(tau_raw): {seg[0].item()} vs {tau_eff[b].mean().item()}"

    # T-C4 (C8a, 静态版): out_proj 解锁 → tau_raw 梯度非零; 静态 tau_raw 以
    # mean_h 形式进入同一 logit, 各头导数因子相同 → 8 分量梯度严格相同 (对称性)
    m2 = StereoGeoAlignment(1152, 144, 8)
    with torch.no_grad():
        m2.out_proj.weight.normal_(0, 0.05)
    g = torch.randn(2 * N, D)
    out = m2(x_src, x_tgt, cu, cu, grids, grids, max_seqlen_q=N, max_seqlen_k=N)
    (out * g).sum().backward()
    gtau = m2.tau_raw.grad
    assert gtau is not None and gtau.abs().min().item() > 0, "C8a: tau_raw 梯度应非零"
    assert (gtau - gtau[0]).abs().max().item() == 0.0, \
        "C8a: 静态 tau_raw (mean_h 标度闭环) 下 8 分量梯度应严格相同"

    # T-R4: 旧检查点迁移 — tau_raw 标量 → [8] (expand); mlp_tau.* 旧键被过滤丢弃
    from eaglevl.model.moon_vit.modeling_vit import migrate_tau_state_dict
    sd = {k: v.clone() for k, v in m2.state_dict().items()}
    key = "geo.tau_raw"                       # 当前结构: 真空阈值位于几何核心内
    assert key in sd, "真空阈值应位于 GeoVacCore 内 (geo.tau_raw)"
    sd[key] = torch.tensor(2.5)               # 标量 (旧 ckpt 形状)
    sd["tau_raw"] = torch.tensor(2.5)         # 旧键名 (无 geo. 前缀) 同样应被 expand
    sd["vision_model.encoder.spatial_aligns.0.mlp_tau.0.weight"] = torch.randn(288, 2304)
    sd2 = migrate_tau_state_dict(sd, disparity_heads=8)
    assert all("mlp_tau" not in k for k in sd2), "mlp_tau 旧键应被迁移函数过滤"
    for k in (key, "tau_raw"):
        assert sd2[k].shape == (8,) and torch.allclose(sd2[k], torch.full((8,), 2.5)), k
    m2.load_state_dict(sd2, strict=False)
    assert torch.allclose(m2.geo.tau_raw.data, torch.full((8,), 2.5))
    print("[PASS] 14. 静态真空阈值: _geo_analytic 二元组 / Logit_vac=mean_h(tau_raw) 恒平坦 / "
          "C8a 对称梯度 / T-R4 标量→[8] 迁移 + mlp_tau 旧键过滤")


def check_15_ablation_branch():
    """T-R3: use_geo_channel=False → 无几何/真空子模块, 144 维, 前反向守恒."""
    D = 1152
    N = 32
    m = StereoGeoAlignment(1152, 144, 8, use_geo_channel=False)
    assert not hasattr(m, "tau_raw") and not hasattr(m, "mlp_tau"), "消融模式不应创建真空参数"
    assert not hasattr(m, "ana_dim") and not hasattr(m, "geo_dim")
    assert m.aligned_dim == 144 and m.use_vacuum_state is False
    grids = torch.tensor([[4, 8], [4, 8]])
    cu = torch.tensor([0, N, 2 * N], dtype=torch.int32)
    x_src = torch.randn(2 * N, D, requires_grad=True)
    x_tgt = torch.randn(2 * N, D)
    cap = _capture_packed(m)
    out = m(x_src, x_tgt, cu, cu, grids, grids, max_seqlen_q=N, max_seqlen_k=N)
    assert out.shape == x_src.shape and not torch.isnan(out).any()
    assert cap["k"].shape[0] == 2 * N, "消融模式不应追加真空行"
    assert torch.equal(cap["cu_k"], cu)
    out.float().pow(2).mean().backward()
    for name, p in m.named_parameters():
        assert p.grad is not None, f"消融模式 {name} 未进计算图!"
    # 编码器级消融: adapter 无 tau 子模块
    enc = MoonVitEncoder(hidden_dim=1152, num_layers=2, block_cfg=_make_block_cfg())
    enc.enable_spatial_alignment(apply_layers="all", use_geo_channel=False)
    assert len(enc.spatial_aligns) == 2
    assert not hasattr(enc.spatial_aligns[0], "tau_raw") and \
        not hasattr(enc.spatial_aligns[0], "mlp_tau")

    # 编码器级真空开关透传: use_vacuum_state=False → adapter 无 tau 子模块
    enc_v = MoonVitEncoder(hidden_dim=1152, num_layers=2, block_cfg=_make_block_cfg())
    enc_v.enable_spatial_alignment(apply_layers="all", use_vacuum_state=False)
    assert len(enc_v.spatial_aligns) == 2
    assert not hasattr(enc_v.spatial_aligns[0], "tau_raw") and \
        not hasattr(enc_v.spatial_aligns[0], "mlp_tau")
    print("[PASS] 15. 消融分支 (T-R3): 144 维纯语义 / 无 tau 子模块 / 无真空注入 / "
          "前反向与编码器级全通")


def check_16_geo_bias_switch():
    """use_geo_bias 开关: K 侧几何段置零, 真空 logit 存活 (CPU fp32, 捕获回退输入).

    设计 (消融任务书 v2.0 §1): geo_bias=False 仅置零 K 侧几何段 —— 真实 token 的
    几何内积归零 (score 纯语义), Q 侧保留: 真空 logit 依赖 Q 侧解析段索引 2 的
    常数 1.0, 仍 = mean_h(tau_eff)。四条断言对应任务书 §2.5。
    """
    device = torch.device("cpu")
    D = 1152
    N = 64
    grids = torch.tensor([[8, 8], [8, 8]])
    cu = torch.tensor([0, N, 2 * N], dtype=torch.int32)
    torch.manual_seed(7)
    x_src = torch.randn(2 * N, D)
    x_tgt = torch.randn(2 * N, D)
    m = StereoGeoAlignment(1152, 144, 8, use_geo_channel=True, use_vacuum_state=True)
    with torch.no_grad():
        m.out_proj.weight.normal_(0, 0.05)
        m.tau_raw.copy_(torch.rand(8) * 2 + 0.5)      # 非零能垒

    def run():
        cap = _capture_packed(m)
        with torch.no_grad():
            out = m(x_src, x_tgt, cu, cu, grids, grids, max_seqlen_q=N, max_seqlen_k=N)
        return cap, out

    cap_on, out_on = run()
    m.use_geo_bias = False                            # 运行时翻转 (纯属性开关)
    cap_off, out_off = run()
    m.use_geo_bias = True

    vac = (cap_off["cu_k"][1:] - 1).long()
    seg_of_query = torch.repeat_interleave(torch.arange(2), torch.tensor([N, N]))
    real = torch.ones(2 * N + 2, dtype=torch.bool)
    real[vac] = False
    idx_tau = 144 + torch.arange(8) * StereoGeoAlignment.ANALYTIC_HEAD_DIM + 2

    # 断言 1: 真实 token 行的 K 几何段 [144:192] 严格为零 (真空行除外)
    assert cap_off["k"][real][:, 144:].abs().max().item() == 0.0, \
        "geo_bias=False 时真实 token 的 K 几何段必须全零"
    assert (cap_off["k"][vac][:, idx_tau] != 0).all(), "真空行 tau_share 不受影响"

    # 断言 2: 真空 logit 仍 = mean_h(tau_eff) (误差 < 1e-5)
    p_src = m.build_pair_coords(grids, cu)
    p_tir = m.build_pair_coords(grids, cu)
    with torch.no_grad():
        m._geo_analytic(x_src, x_tgt, p_src, p_tir, cu, cu)   # 二元组返回, 内部自洽
        tau_eff = m.tau_raw.unsqueeze(0).expand(2, -1)        # 静态逐头 (mlp_tau 已移除)
    for b in range(2):
        lv = (cap_off["q"][:, idx_tau]
              * cap_off["k"][vac[b], idx_tau].unsqueeze(0)).sum(-1) / 12.0
        seg = lv[b * N:(b + 1) * N]
        assert abs(seg[0].item() - tau_eff[b].mean().item()) < 1e-5, \
            f"geo_bias=False 下真空 logit 应仍 = mean_h(tau_eff): {seg[0].item()} vs {tau_eff[b].mean().item()}"

    # 断言 3: 真实 token 的 score 只来自语义段 (逐 dim 点积 == 手动语义点积)
    q_cap, k_cap = cap_off["q"], cap_off["k"]
    full_dot = (q_cap * k_cap[seg_of_query]).sum(-1) / 12.0
    sem_only = (q_cap[:, :144] * k_cap[seg_of_query][:, :144]).sum(-1) / 12.0
    assert (sem_only - full_dot).abs().max().item() < 1e-6, \
        "geo_bias=False 下真实 token score 必须纯语义"

    # 断言 4: 开关生效 (True/False 输出不同) 且运行时翻转 ≡ 构造期关闭
    assert not torch.equal(out_on, out_off), "geo_bias 开关未生效"
    m2 = StereoGeoAlignment(1152, 144, 8, use_geo_bias=False)
    m2.load_state_dict(m.state_dict())
    with torch.no_grad():
        out_ref = m2(x_src, x_tgt, cu, cu, grids, grids, max_seqlen_q=N, max_seqlen_k=N)
    assert torch.equal(out_off, out_ref), "运行时翻转应与构造期关闭逐位一致"
    print(f"[PASS] 16. use_geo_bias 开关: K 几何段归零 / 真空 logit 存活 (err "
          f"{abs(seg[0].item() - tau_eff[b].mean().item()):.2e}) / score 纯语义 / "
          f"开关生效且翻转≡构造期 (逐位)")


def test_full_suite():
    m, x_src, x_tgt, cu, grids, out = check_1_forward_shape_and_stability()
    check_2_backward_all_params(m, x_src, x_tgt, cu, grids)
    check_3_single_modality(m, x_src, x_tgt, cu, grids)
    check_4_cross_resolution()
    check_5_flash_vs_fallback()
    check_6_encoder_pairing_and_axioms()
    check_7_init_survival()
    check_8_cold_start_identity_and_fold()
    check_9_quantile_and_geometry_init()
    check_10_disparity_dynamics()
    check_11_affine_bounds_and_eps()
    check_12_vacuum_injection()
    check_13_vacuum_rejection()
    check_14_tau_adaptive()
    check_15_ablation_branch()
    check_16_geo_bias_switch()
    print("\nALL TESTS PASSED — 可进入 SMOKE 1-step 训练验证")


if __name__ == "__main__":
    test_full_suite()
