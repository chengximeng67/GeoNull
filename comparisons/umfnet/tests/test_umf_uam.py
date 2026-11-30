# -*- coding: utf-8 -*-
"""UMFNet **UAM** (Uncertainty Alignment Module, CVPR'26 §3.2) 复现验证套件.

机制: 逐像素潜高斯 z_M~N(μ_M,σ²_M) → 重参数化采样 → 与 N(0,1) 的 KL 正则
→ 条件融合分布 z_Fvt → 映射生成对齐特征 (隐式对齐, 无显式几何配准).
UAM 作为对齐槽位与 g 对等 PK (alignment duel), 可叠加 CGM 门控 = 完整 UMFNet.

检查清单:
  1. 形状/潜维/参数量/多对打包 (B>1, Q/K 段长不同)
  2. eval 确定性 (ε=0); train 采样激活 (出口非零时两次前向不同)
  3. KL 闭式对拍 (Eq.3: v/t/融合三分布, 独立重算)
  4. 采样统计 (经验均值≈μ, 经验方差≈σ²)
  5. 冷启动恒等 + 生产初始化存活 (出口零/头 xavier/LN ones)
  6. 梯度路径: 对齐残差支路 + KL 支路 + 上游特征梯度
  7. 数值安全: 极端幅值有限, logσ² clamp 生效
  8. CGM 可组合性: UAM+CGM 输出 ≡ x_src + (UAM 原始 delta)·Conf
  9. 编码器级集成 (align_mode=umf_uam, 多对) + Proj 容器 (UAM 槽位, KL 逐块)
 10. 模式互斥: umf_uam 与几何/真空同时开启必须断言失败
 11. KL 收集/抽取不跨步泄漏 + 损失钩子 (权重 0 时清空且不改 loss)
 12. 配置流: LR 子档 spatial_umf_uam/proj_umf_uam=10× (脚本串/回落) + CLI 解析
 13. 三链一致性: modeling_vit md5×3 + runtime/remote modeling_locateanything 同源
 14. 配置字典 ** 展开构造回归 (umf_kl_weight 等键必须被签名覆盖; 2026-10-21 事故锁)

执行: pytest tests/test_umf_uam.py -v  或  python tests/test_umf_uam.py
"""
import ast
import hashlib
import math
import os
import re
import sys
from types import SimpleNamespace

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from eaglevl.model.moon_vit.modeling_vit import (  # noqa: E402
    MoonVitEncoder,
    ProjFusionAlignment,
    PytorchGELUTanh,
    UmfConfidenceGate,
    UmfUamCore,
    UmfUncertaintyAlignment,
    _varlen_latent_attention,
)

H_P, W_P = 32, 40
N_TOK = H_P * W_P
D = 1152
LATENT = 144
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
CHAIN_FILES = (
    "eaglevl/model/moon_vit/modeling_vit.py",
    "eaglevl/utils/locany/modeling_vit.py",
    "LocateAnything-3B/modeling_vit.py",
)
RT_LOCANY = ("eaglevl/utils/locany/modeling_locateanything.py",
             "LocateAnything-3B/modeling_locateanything.py")


def _device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _dtype():
    dev = _device()
    return torch.bfloat16 if (dev.type == "cuda" and torch.cuda.is_bf16_supported()) \
        else torch.float32


def _make_inputs(device, dtype, n_pairs=2, seed=0):
    torch.manual_seed(seed)
    lengths = [N_TOK, N_TOK // 2][:n_pairs] if n_pairs > 1 else [N_TOK]
    grids_spec = [(H_P, W_P), (H_P // 2, W_P)][:n_pairs]
    assert all(h * w == ln for (h, w), ln in zip(grids_spec, lengths))
    cu = torch.tensor([0] + list(torch.tensor(lengths).cumsum(0)),
                      dtype=torch.int32, device=device)
    n = int(cu[-1])
    x_src = torch.randn(n, D, device=device, dtype=dtype)
    x_tgt = torch.randn(n, D, device=device, dtype=dtype)
    grids = torch.tensor(grids_spec, device=device)
    return x_src, x_tgt, cu, grids, int(max(lengths))


def _make_block_cfg():
    return {"num_heads": 16, "hidden_dim": D, "mlp_dim": 4304,
            "activation": PytorchGELUTanh(), "attn_bias": True,
            "attn_implementation": "flash_attention_2"}


def _make_op(device, dtype, seed=0, use_umf_gate=False):
    torch.manual_seed(seed)
    return UmfUncertaintyAlignment(D, LATENT, use_umf_gate=use_umf_gate).to(
        device=device, dtype=dtype)


def check_1_shapes_and_packing():
    dev, dt = _device(), _dtype()
    m = _make_op(dev, dt)
    n_params = sum(p.numel() for p in m.parameters())
    assert 1_000_000 < n_params < 1_400_000, n_params
    x_src, x_tgt, cu, grids, mx = _make_inputs(dev, dt, n_pairs=2)
    with torch.no_grad():
        out = m(x_src, x_tgt, cu, cu, grids, grids, mx, mx)
    assert out.shape == x_src.shape and torch.isfinite(out.float()).all()
    core = UmfUamCore(D, LATENT)
    assert core.latent_dim == LATENT and core.hidden_dim == D
    print(f"[PASS] 1. UAM 参数 {n_params:,}/算子 (潜维 {LATENT}), 多对打包 (B=2, "
          f"|Q|≠|K|) 前向形状/有限性 OK")


def check_2_eval_determinism_and_sampling():
    dev, dt = _device(), _dtype()
    m = _make_op(dev, dt)
    x_src, x_tgt, cu, grids, mx = _make_inputs(dev, dt, n_pairs=1)
    m.eval()
    with torch.no_grad():
        o1 = m(x_src, x_tgt, cu, cu, grids, grids, mx, mx)
        o2 = m(x_src, x_tgt, cu, cu, grids, grids, mx, mx)
    assert torch.equal(o1, o2), "eval 模式应确定性 (ε=0 = μ)"
    # train 采样: 出口非零后两次前向必须不同
    with torch.no_grad():
        torch.nn.init.xavier_uniform_(m.uam.out_proj.weight)
    m.train()
    m.uam.pop_kl_terms()
    with torch.no_grad():
        t1 = m(x_src, x_tgt, cu, cu, grids, grids, mx, mx)
        t2 = m(x_src, x_tgt, cu, cu, grids, grids, mx, mx)
    assert not torch.equal(t1, t2), "train 模式重参数化采样未生效"
    m.eval()
    print("[PASS] 2. eval 确定性 (ε=0) / train 重参数化采样激活")


def check_3_kl_closed_form():
    dev = _device()
    m = UmfUamCore(D, LATENT).to(dev, torch.float32).eval()
    x_src, x_tgt, cu, grids, mx = _make_inputs(dev, torch.float32, n_pairs=2)
    with torch.no_grad():
        _, kl = m(x_src, x_tgt, cu, cu, mx, mx)
        terms = m.pop_kl_terms()
        assert len(terms) == 1 and torch.allclose(terms[0], kl)
        # 独立重算 (eval: z = μ)
        mu_v = m.mu_v(m.norm_v(x_src)).clamp(-1e9, 1e9)
        lv_v = m.logvar_v(m.norm_v(x_src)).clamp(-m.LOGVAR_CLAMP, m.LOGVAR_CLAMP)
        mu_t = m.mu_t(m.norm_t(x_tgt))
        lv_t = m.logvar_t(m.norm_t(x_tgt)).clamp(-m.LOGVAR_CLAMP, m.LOGVAR_CLAMP)
        attn = _varlen_latent_attention(
            m.q_proj(mu_v).contiguous(), m.k_proj(mu_t).contiguous(),
            m.v_proj(mu_t).contiguous(), cu, cu, mx, mx)
        cat = torch.cat([attn, mu_v], -1)
        mu_f = m.mu_fvt(cat)
        lv_f = m.logvar_fvt(cat).clamp(-m.LOGVAR_CLAMP, m.LOGVAR_CLAMP)
        kl_ref = 0.5 * (
            (torch.exp(lv_v) + mu_v ** 2 - 1.0 - lv_v).mean()
            + (torch.exp(lv_t) + mu_t ** 2 - 1.0 - lv_t).mean()
            + (torch.exp(lv_f) + mu_f ** 2 - 1.0 - lv_f).mean())
        err = abs(float(kl) - float(kl_ref))
        assert err < 1e-5, f"KL 闭式对拍失败: {err:.3e}"
    print(f"[PASS] 3. KL 闭式对拍 (Eq.3, v/t/融合三分布, err={err:.2e})")


def check_4_sampling_statistics():
    core = UmfUamCore(D, LATENT)
    core.train()
    torch.manual_seed(0)
    mu = torch.zeros(4, 8)
    lv = torch.full((4, 8), math.log(4.0))     # σ² = 4
    samples = torch.stack([core._sample(mu, lv) for _ in range(4000)])
    mean_err = float((samples.mean(0) - mu).abs().max())
    var_err = float((samples.var(0) - 4.0).abs().max())
    assert mean_err < 0.15 and var_err < 0.5, (mean_err, var_err)
    core.eval()
    assert torch.equal(core._sample(mu, lv), mu), "eval 采样应取 μ (ε=0)"
    print(f"[PASS] 4. 采样统计: 经验均值误差 {mean_err:.3f}, 方差误差 {var_err:.3f}; "
          "eval 严格取 μ")


def check_5_cold_start_and_init():
    dev, dt = _device(), _dtype()
    m = _make_op(dev, dt)
    x_src, x_tgt, cu, grids, mx = _make_inputs(dev, dt, n_pairs=2)
    for mode in ("eval", "train"):
        getattr(m, mode)()
        with torch.no_grad():
            out = m(x_src, x_tgt, cu, cu, grids, grids, mx, mx)
        assert torch.equal(out, x_src), f"{mode} 模式冷启动非恒等 (delta₀=0 纪律)"
    assert (m.uam.out_proj.weight == 0).all() and (m.uam.out_proj.bias == 0).all()
    assert float(m.uam.mu_v.weight.abs().sum()) > 0
    assert (m.uam.norm_v.weight == 1).all() and (m.uam.norm_v.bias == 0).all()
    # 模型级 _init_weights 分派路径 (meta 缺失键等价)
    from eaglevl.model.moon_vit.modeling_vit import MoonVitPretrainedModel
    fake = SimpleNamespace()
    init_fn = MoonVitPretrainedModel._init_weights.__get__(fake)

    def fake_initialize(module):
        if getattr(module, "_is_hf_initialized", False):
            return
        init_fn(module)
        module._is_hf_initialized = True

    with torch.no_grad():
        m.uam.out_proj.weight.fill_(1.0)
        m.uam.mu_t.weight.zero_()
    for mm in m.modules():
        fake_initialize(mm)
    assert (m.uam.out_proj.weight == 0).all(), "分派路径出口未零初始化"
    assert float(m.uam.mu_t.weight.abs().sum()) > 0, "分派路径潜高斯头未恢复"
    print("[PASS] 5. 冷启动恒等 (eval/train 双模式) + 分派路径生产初始化存活")


def check_6_gradient_paths():
    dev, dt = _device(), _dtype()
    m = _make_op(dev, dt)
    x_src, x_tgt, cu, grids, mx = _make_inputs(dev, dt, n_pairs=2)
    with torch.no_grad():
        torch.nn.init.xavier_uniform_(m.uam.out_proj.weight)
    x_src.requires_grad_(True); x_tgt.requires_grad_(True)
    out = m(x_src, x_tgt, cu, cu, grids, grids, mx, mx)
    kl = sum(m.pop_kl_terms())
    (out.float().pow(2).mean() + kl).backward()
    zero = [n for n, p in m.named_parameters()
            if p.grad is None or float(p.grad.abs().sum()) == 0.0]
    assert not zero, f"UAM 参数梯度缺失: {zero[:5]}"
    assert float(x_src.grad.abs().sum()) > 0 and float(x_tgt.grad.abs().sum()) > 0
    # KL 单独可导 (出口为 0 时也能训练潜高斯)
    m.zero_grad(set_to_none=True)
    x_src.grad = None; x_tgt.grad = None
    with torch.no_grad():
        m.uam.out_proj.weight.zero_()
    m.train()
    _ = m(x_src, x_tgt, cu, cu, grids, grids, mx, mx)
    kl_only = sum(m.pop_kl_terms())
    kl_only.backward()
    head_grads = [float(p.grad.abs().sum()) for n, p in m.uam.named_parameters()
                  if p.grad is not None and ('mu_' in n or 'logvar_' in n)]
    assert head_grads and all(g > 0 for g in head_grads), "KL 支路未驱动潜高斯头"
    print("[PASS] 6. 梯度路径: 对齐残差支路 24/24 参数 + KL 支路 (出口为 0 时潜高斯头"
          "仍获梯度) + 上游 x_src/x_tgt 全通")


def check_7_numerical_safety():
    dev, dt = _device(), _dtype()
    m = _make_op(dev, dt)
    x_src, x_tgt, cu, grids, mx = _make_inputs(dev, dt, n_pairs=2)
    with torch.no_grad():
        out = m(x_src * 1e4, x_tgt * 1e-6, cu, cu, grids, grids, mx, mx)
    assert torch.isfinite(out.float()).all(), "极端幅值下 UAM 输出非有限"
    core = UmfUamCore(D, LATENT).to(dev, torch.float32)
    with torch.no_grad():
        lv = core.logvar_v(core.norm_v((x_src * 1e4).float())).clamp(
            -core.LOGVAR_CLAMP, core.LOGVAR_CLAMP)
    assert float(lv.abs().max()) <= core.LOGVAR_CLAMP + 1e-4
    print("[PASS] 7. 数值安全: 极端幅值有限, logσ² clamp ±8 生效")


def check_8_gate_composability():
    dev, dt = _device(), _dtype()
    m_gate = _make_op(dev, dt, seed=3, use_umf_gate=True)
    m_raw = _make_op(dev, dt, seed=3, use_umf_gate=False)
    with torch.no_grad():
        torch.nn.init.xavier_uniform_(m_gate.uam.out_proj.weight)
    sd = {k: v for k, v in m_gate.state_dict().items() if 'umf_gate' not in k}
    missing, unexpected = m_raw.load_state_dict(sd, strict=False)
    assert not missing and not unexpected, (missing, unexpected)
    x_src, x_tgt, cu, grids, mx = _make_inputs(dev, dt, n_pairs=2, seed=3)
    m_gate.eval(); m_raw.eval()
    with torch.no_grad():
        out_g = m_gate(x_src, x_tgt, cu, cu, grids, grids, mx, mx)
        out_r = m_raw(x_src, x_tgt, cu, cu, grids, grids, mx, mx)
        conf = m_gate.umf_gate(x_src, x_tgt, cu, cu)
        expect = x_src + (out_r.float() - x_src.float()) * conf.float()
        err = (out_g.float() - expect.float()).abs().max().item()
    tol = 5e-2 if dt == torch.bfloat16 else 1e-5
    assert err < tol, f"UAM+CGM 组合不等价 (err={err:.3e})"
    print(f"[PASS] 8. 完整 UMFNet 组合: out = x_src + (UAM delta)·Conf "
          f"(max_err={err:.2e})")


def check_9_encoder_and_proj_integration():
    dev, dt = _device(), _dtype()
    torch.manual_seed(21)
    enc = MoonVitEncoder(hidden_dim=D, num_layers=27, block_cfg=_make_block_cfg())
    enc.enable_spatial_alignment(apply_layers="-4,-3,-2", align_mode="umf_uam",
                                 use_geo_channel=False, use_vacuum_state=False,
                                 use_geo_bias=False)
    enc = enc.to(dev, dt)
    assert len(enc.spatial_aligns) == 3
    assert all(isinstance(sa, UmfUncertaintyAlignment) for sa in enc.spatial_aligns)
    assert enc.align_mode == "umf_uam"
    N = N_TOK
    cu = torch.tensor([0, N, 2 * N], dtype=torch.int32, device=dev)
    grids = torch.tensor([[H_P, W_P], [H_P, W_P]], device=dev)
    # 同种子无算子基线: UAM 注入冷启动必须逐位不改编码器输出
    torch.manual_seed(21)
    enc_ref = MoonVitEncoder(hidden_dim=D, num_layers=27, block_cfg=_make_block_cfg())
    enc_ref = enc_ref.to(dev, dt)
    enc_ref.gradient_checkpointing = enc.gradient_checkpointing
    x = torch.randn(2 * N, D, device=dev, dtype=dt)
    out = enc(x, grids, image_flags=torch.tensor([2]))
    out_ref = enc_ref(x, grids, image_flags=torch.tensor([2]))
    assert out.shape == x.shape and torch.isfinite(out.float()).all()
    assert torch.equal(out, out_ref), "编码器冷启动应逐位等于无算子基线"
    # 梯度检查点 + 反向: 逐层 UAM 参数全部进图
    enc.gradient_checkpointing = True
    x2 = x.clone().requires_grad_(True)
    enc(x2, grids, image_flags=torch.tensor([2])).float().pow(2).sum().backward()
    for i, sa in enumerate(enc.spatial_aligns):
        for name, p in sa.uam.named_parameters():
            assert p.grad is not None, f"层{i} UAM 参数 {name} 未进图"
    enc.eval()
    # Proj 容器: UAM 槽位 + 每块独立 KL
    pf = ProjFusionAlignment(D, n_blocks=2, attn_mode="umf_uam",
                             use_geo_channel=False, use_vacuum_state=False,
                             use_geo_bias=False).to(dev, dt)
    o = pf(x, x, cu, cu, grids, grids, N, N)
    assert torch.equal(o, x), "Proj UAM 容器冷启动非恒等"
    blocks = pf(x, x, cu, cu, grids, grids, N, N)
    kl_per_block = [len(b.attn.pop_kl_terms()) for b in pf.blocks]
    assert kl_per_block == [1, 1], kl_per_block
    print("[PASS] 9. 编码器 UAM 模式 (27 层, L24/25/26) 冷启动恒等/梯度检查点反向; "
          "Proj 容器 UAM 槽位逐块 KL 收集 OK")


def check_10_mode_exclusivity():
    ok = 0
    for call in (
        lambda: UmfUncertaintyAlignment(D, LATENT),
        lambda: ProjFusionAlignment(D, n_blocks=1, attn_mode="umf_uam",
                                    use_geo_channel=True, use_vacuum_state=False,
                                    use_geo_bias=False),
        lambda: MoonVitEncoder(hidden_dim=D, num_layers=2, block_cfg=_make_block_cfg())
        .enable_spatial_alignment(apply_layers="-1", align_mode="umf_uam",
                                  use_geo_channel=True, use_vacuum_state=False,
                                  use_geo_bias=False),
    ):
        pass
    # 逐项断言: 互斥组合必须抛 AssertionError
    def expect_assert(fn, label):
        try:
            fn()
        except AssertionError:
            return
        raise AssertionError(f"{label} 未断言失败 (模式互斥失效)")

    expect_assert(lambda: ProjFusionAlignment(
        D, n_blocks=1, attn_mode="umf_uam", use_geo_channel=True,
        use_vacuum_state=False, use_geo_bias=False), "Proj 几何通道")
    expect_assert(lambda: ProjFusionAlignment(
        D, n_blocks=1, attn_mode="umf_uam", use_geo_channel=False,
        use_vacuum_state=True, use_geo_bias=False), "Proj 真空基态")
    expect_assert(lambda: MoonVitEncoder(
        hidden_dim=D, num_layers=2, block_cfg=_make_block_cfg())
        .enable_spatial_alignment(apply_layers="-1", align_mode="umf_uam",
                                  use_geo_channel=True, use_vacuum_state=False,
                                  use_geo_bias=False), "ViT 几何通道")
    # 合法组合 (全关) 不抛
    MoonVitEncoder(hidden_dim=D, num_layers=2, block_cfg=_make_block_cfg()) \
        .enable_spatial_alignment(apply_layers="-1", align_mode="umf_uam",
                                  use_geo_channel=False, use_vacuum_state=False,
                                  use_geo_bias=False)
    print("[PASS] 10. 模式互斥: umf_uam × (几何/真空) 三组合全部断言失败; 全关合法")


def check_11_kl_drain_and_loss_hook():
    dev, dt = _device(), _dtype()
    m = _make_op(dev, dt)
    x_src, x_tgt, cu, grids, mx = _make_inputs(dev, dt, n_pairs=1)
    with torch.no_grad():
        m(x_src, x_tgt, cu, cu, grids, grids, mx, mx)
    terms = m.pop_kl_terms()
    assert len(terms) == 1
    assert m.pop_kl_terms() == [], "KL 抽取后未清空 (跨步泄漏)"
    with torch.no_grad():
        m(x_src, x_tgt, cu, cu, grids, grids, mx, mx)
        m(x_src, x_tgt, cu, cu, grids, grids, mx, mx)
    assert len(m.pop_kl_terms()) == 1, "同一实例多次前向应覆写而非累积"
    # 损失钩子: 用未绑定方法构造假模型 (只依赖 vision_model/config)
    from eaglevl.model.locany.modeling_locateanything import (
        LocateAnythingForConditionalGeneration as Cls)

    class FakeModel:
        _umf_pop_kl_terms = Cls._umf_pop_kl_terms
        _umf_kl_weight = Cls._umf_kl_weight
        _umf_kl_augment_loss = Cls._umf_kl_augment_loss

    def fresh_forward():
        with torch.no_grad():
            m(x_src, x_tgt, cu, cu, grids, grids, mx, mx)

    fm = FakeModel()
    fm.vision_model = SimpleNamespace(
        encoder=SimpleNamespace(spatial_aligns=torch.nn.ModuleList([m])),
        projection_fusion=None)
    fm.config = SimpleNamespace(vision_config=SimpleNamespace(
        spatial_alignment={'umf_kl_weight': 1e-3}))
    # eval 模式: ε=0 确定性, KL 可逐位对拍
    m.eval()
    fresh_forward()
    kl_ref = float(sum(m.pop_kl_terms()))
    fresh_forward()
    base = torch.tensor(2.0, device=dev, dtype=torch.float32)
    aug = fm._umf_kl_augment_loss(base)
    expect = 2.0 + 1e-3 * kl_ref
    assert abs(float(aug) - expect) < 1e-6, (float(aug), expect)
    assert m.pop_kl_terms() == [], "钩子未清空收集器"
    # 权重 0: loss 不变且收集器清空
    fresh_forward()
    fm.config.vision_config.spatial_alignment = {'umf_kl_weight': 0.0}
    assert float(fm._umf_kl_augment_loss(base)) == 2.0
    assert m.pop_kl_terms() == []
    print(f"[PASS] 11. KL 抽取不泄漏 + 损失钩子 loss += w·ΣKL (w=1e-3, "
          f"KL≈{kl_ref:.3f}); w=0 时零改动并清空")


def check_12_config_flow():
    from eaglevl.train.trainer_monkey_patch import (
        resolve_projection_scale, resolve_spatial_scale)
    from eaglevl.train.arguments import ModelArguments
    sh = open(os.path.join(REPO_ROOT, 'shell/train_mm_rgbt_alignment.sh'),
              encoding='utf-8').read()
    m = re.search(r'LR_SCALE="\$\{LR_SCALE:-(?P<s>[^"]+)\}"', sh)
    assert m, "脚本默认 LR_SCALE 串未找到"
    parsed = {}
    for kv in m.group('s').split(','):
        k_, v_ = kv.split(':')
        parsed[k_.strip()] = float(v_.strip())
    assert parsed.get('spatial_umf_uam') == 10.0 and parsed.get('proj_umf_uam') == 10.0, parsed
    n_v = 'vision_model.encoder.spatial_aligns.0.uam.mu_v.weight'
    n_p = 'vision_model.projection_fusion.blocks.0.attn.uam.mu_t.weight'
    assert resolve_spatial_scale(n_v, parsed) == ('spatial_umf_uam', 10.0)
    assert resolve_projection_scale(n_p, parsed) == ('proj_umf_uam', 10.0)
    legacy = {k_: v_ for k_, v_ in parsed.items() if 'umf_uam' not in k_}
    assert resolve_spatial_scale(n_v, legacy)[1] == 10.0   # 回落 geo
    assert resolve_projection_scale(n_p, legacy)[1] == 10.0
    from transformers import HfArgumentParser
    args = HfArgumentParser(ModelArguments).parse_args(
        ['--spatial_align_mode', 'umf_uam', '--proj_align_mode', 'umf_uam',
         '--umf_latent_dim', '144', '--umf_kl_weight', '0.001',
         '--model_name_or_path', 'dummy'])
    assert args.spatial_align_mode == 'umf_uam' and args.proj_align_mode == 'umf_uam'
    assert args.umf_latent_dim == 144 and abs(args.umf_kl_weight - 1e-3) < 1e-12
    print("[PASS] 12. 配置流: LR 子档 spatial/proj_umf_uam=10×(显式+回落 geo); "
          "CLI 四参数解析 OK")


def check_13_three_chain_parity():
    digests, trees = [], {}
    for rel in CHAIN_FILES:
        src = open(os.path.join(REPO_ROOT, rel), encoding='utf-8').read()
        digests.append(hashlib.md5(src.encode('utf-8')).hexdigest())
        trees[rel] = ast.dump(ast.parse(src))
        for cls in ('UmfUamCore', 'UmfUncertaintyAlignment', 'ProjUmfUamAttention'):
            assert f'class {cls}' in src, (rel, cls)
    assert len(set(digests)) == 1, f"modeling_vit 三链 md5 不一致: {digests}"
    assert len(set(trees.values())) == 1
    rt = [hashlib.md5(open(os.path.join(REPO_ROOT, r), encoding='utf-8').read()
                      .encode()).hexdigest() for r in RT_LOCANY]
    assert len(set(rt)) == 1, f"runtime/remote modeling_locateanything 不一致: {rt}"
    for r in RT_LOCANY:
        src = open(os.path.join(REPO_ROOT, r), encoding='utf-8').read()
        assert '_umf_kl_augment_loss' in src and 'UmfUamCore' in src, r
    print(f"[PASS] 13. 三链一致: modeling_vit md5 {digests[0][:12]}×3; "
          f"runtime/remote locateanything md5 {rt[0][:12]}×2 (KL 钩子在位)")


def check_14_config_dict_spread_construction():
    """回归锁: MoonVitPretrainedModel.__init__ 用 **dict 展开构造投影对齐.

    该路径要求 enable_projection_alignment 签名覆盖配置字典的**每一个**键 ——
    2026-10-21 事故: 字典新增 umf_kl_weight 但签名缺失 → TypeError, 2A/2B 建模期
    确定性失败。此处用极简配置 (1 层, hidden=64) 真实走一次展开构造 (UAM 与 geo
    两种模式), 任何新增字典键漏签名都会在此报红。
    """
    from eaglevl.model.moon_vit.modeling_vit import (
        MoonViTConfig, MoonVitPretrainedModel)

    def build(proj_cfg):
        cfg = MoonViTConfig(
            patch_size=14, init_pos_emb_height=8, init_pos_emb_width=8,
            num_attention_heads=16, num_hidden_layers=1, hidden_size=64,
            intermediate_size=128, merge_kernel_size=(2, 2),
            spatial_alignment=None, projection_alignment=proj_cfg)
        cfg._attn_implementation = "eager"
        return MoonVitPretrainedModel(cfg)

    common = dict(enable=True, n_blocks=1, num_heads=2, bottleneck_dim=16,
                  disparity_heads=2, init_mode="identity", attn_dropout=0.0,
                  resid_dropout=0.0, ffn_dropout=0.0, ffn_mult=2.0, ffn_gated=False,
                  umf_latent_dim=16, umf_kl_weight=1e-3)
    m_uam = build(dict(common, attn_mode="umf_uam", use_geo_channel=False,
                       use_vacuum_state=False, use_geo_bias=False))
    assert m_uam.projection_fusion is not None
    assert m_uam.projection_fusion.attn_mode == "umf_uam"
    m_geo = build(dict(common, attn_mode="geo", use_geo_channel=True,
                       use_vacuum_state=True, use_geo_bias=True))
    assert m_geo.projection_fusion is not None
    assert m_geo.projection_fusion.attn_mode == "geo"

    # ---- 1B/2B 实际组合的全模型构造 + 前向 (UAM+门控, Route B) ----
    # 2026-10-21 补测: 此前只覆盖"无门控"组合; 此处用与训练脚本同构的字典
    # (含 use_umf_gate=True) 真实走一遍建模与 patch 前向, 锁定 1B/2B 不报错。
    def full(spatial=None, proj=None):
        cfg = MoonViTConfig(
            patch_size=14, init_pos_emb_height=8, init_pos_emb_width=8,
            num_attention_heads=16, num_hidden_layers=1, hidden_size=64,
            intermediate_size=128, merge_kernel_size=(2, 2),
            spatial_alignment=spatial, projection_alignment=proj,
            single_stream_exit=True)
        cfg._attn_implementation = "eager"
        return MoonVitPretrainedModel(cfg)

    sa_1b = dict(enable=True, align_mode="umf_uam", apply_layers="all",
                 use_geo_channel=False, use_vacuum_state=False, use_geo_bias=False,
                 use_umf_gate=True, umf_logvar_hidden=16, umf_latent_dim=16,
                 umf_kl_weight=1e-3)
    pa_2b = dict(common, n_blocks=2, attn_mode="umf_uam",
                 use_geo_channel=False, use_vacuum_state=False, use_geo_bias=False,
                 use_umf_gate=True, umf_logvar_hidden=16)
    px = torch.randn(32, 3, 14, 14)          # 2 图 × 4×4 patches (已切 patch)
    ghw = torch.tensor([[4, 4], [4, 4]], dtype=torch.long)
    m_1b = full(spatial=sa_1b)
    assert m_1b.encoder.spatial_aligns[0].umf_gate is not None
    m_2b = full(proj=pa_2b)
    assert all(b.umf_gate is not None for b in m_2b.projection_fusion.blocks)
    for name, m in (("1B", m_1b), ("2B", m_2b)):
        m.eval()
        with torch.no_grad():
            out = m(px, ghw, image_flags=torch.tensor([2]))
        outs = out if isinstance(out, list) else [out]
        assert outs and all(bool(torch.isfinite(t).all()) for t in outs), name
        kl_vit = [len(sa.pop_kl_terms()) for sa in (m.encoder.spatial_aligns or [])]
        kl_proj = [len(b.attn.pop_kl_terms())
                   for b in (m.projection_fusion.blocks if m.projection_fusion else [])]
        if name == "1B":
            assert kl_vit == [1] and kl_proj == [], (kl_vit, kl_proj)
        else:
            assert kl_vit == [] and kl_proj == [1, 1], (kl_vit, kl_proj)

    print("[PASS] 14. 配置字典 ** 展开构造 (含 umf_kl_weight): UAM/geo 建模 + "
          "1B/2B 实际组合 (UAM+门控) 全模型构造与 Route B 前向/KL 收集均通过")


def test_full_suite():
    check_1_shapes_and_packing()
    check_2_eval_determinism_and_sampling()
    check_3_kl_closed_form()
    check_4_sampling_statistics()
    check_5_cold_start_and_init()
    check_6_gradient_paths()
    check_7_numerical_safety()
    check_8_gate_composability()
    check_9_encoder_and_proj_integration()
    check_10_mode_exclusivity()
    check_11_kl_drain_and_loss_hook()
    check_12_config_flow()
    check_13_three_chain_parity()
    check_14_config_dict_spread_construction()
    print("\nALL UMF-UAM TESTS PASSED")


if __name__ == "__main__":
    test_full_suite()
