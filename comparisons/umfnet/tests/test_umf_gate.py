# -*- coding: utf-8 -*-
"""UmfConfidenceGate (UMFNet CVPR'26 CGM 置信度门控本地化, v 真空基态的外挂竞品机制)
自动化验证套件.

机制定位 (对比实验任务书 1-B/2-B): 空间对齐统一锁定极线几何 g, 只替换抗噪机制 ——
本模块 (外挂参数门控) 与内生真空态 v (Softmax 弃权) 机制对机制 PK。

检查清单:
  1. Conf 值域 (0,1) / 形状 [ΣNq,1] / 多对打包 (B>1, Q/K 段长不同) / 数值稳定
  2. Eq.5/Eq.6 数学等价: 测试内独立重算 (fp32, 含 TIR 段级 GAP 聚合) 逐位对拍
  3. 机制方向: 高方差 TIR (logvar=+2) 的 Conf 严格低于低方差 TIR (logvar=−2);
     宿主挂点等价 delta_gated ≡ delta_raw · Conf
  4. 开关语义: 关闭时无 umf_gate 键 + 前向与基线逐位一致; v 关 + 门控开组合;
     逐块独立实例; state_dict 往返
  5. 冷启动恒等: 出口零初始化 → ViT 端输出 ≡ x_src 逐位 (门控乘性不破坏恒等)
  6. 梯度路径: 出口非零后门控参数经数据路径获得非零梯度; 上游 (x_src/x_tgt) 梯度
     经门控支路流动 (冷启动期门控梯度 ∝ |delta| = 0 的固有后置时序如实验证)
  7. 初始化存活: 模型级 _init_weights 分派路径 (meta 缺失键等价) 下标量/Linear
     全部有确定初始化 (s=0.5, T=1.0, xavier 权重, 零 bias)
  8. 编码器级集成: 27 层 encoder + apply_layers "-4,-3,-2" + 门控开/真空关,
     src 行散射语义不变; ProjFusionAlignment (n_blocks=2, v 关门控开) 恒等冷启动
  9. LR 子档路由: spatial_umf / proj_umf 独立键 + 缺省回落 (geo → align)
 10. 三链一致性: 训练/runtime/remote-code 三份 modeling_vit.py md5 逐位一致
     (md5 失配时回退 AST 全树比对给出诊断)

执行: pytest tests/test_umf_gate.py -v  或  python tests/test_umf_gate.py
"""
import ast
import hashlib
import os
import sys
from types import SimpleNamespace

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from eaglevl.model.moon_vit.modeling_vit import (  # noqa: E402
    MoonVitEncoder,
    ProjFusionAlignment,
    StereoGeoAlignment,
    UmfConfidenceGate,
    PytorchGELUTanh,
)

H_P, W_P = 32, 40
N_TOK = H_P * W_P
D = 1152
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
CHAIN_FILES = (
    "eaglevl/model/moon_vit/modeling_vit.py",
    "eaglevl/utils/locany/modeling_vit.py",
    "LocateAnything-3B/modeling_vit.py",
)


def _device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _dtype():
    dev = _device()
    return torch.bfloat16 if (dev.type == "cuda" and torch.cuda.is_bf16_supported()) \
        else torch.float32


def _make_block_cfg():
    return {
        "num_heads": 16,
        "hidden_dim": D,
        "mlp_dim": 4304,
        "activation": PytorchGELUTanh(),
        "attn_bias": True,
        "attn_implementation": "flash_attention_2",
    }


def _make_model(device, dtype, seed=0, use_umf_gate=True, use_vacuum_state=False,
                heads=8):
    torch.manual_seed(seed)
    return StereoGeoAlignment(D, 144, heads, use_geo_channel=True,
                              use_vacuum_state=use_vacuum_state,
                              use_umf_gate=use_umf_gate).to(device=device, dtype=dtype)


def _make_inputs(device, dtype, n_pairs=2, seed=0):
    """多对打包输入: Q/K 段长刻意不同 (RGB/TIR 块独立), 每对 grid 的 H×W = 段长
    (build_pair_coords 的坐标数必须与 cu_seqlens 逐段对齐)."""
    torch.manual_seed(seed)
    lengths = [N_TOK, N_TOK // 2][:n_pairs] if n_pairs > 1 else [N_TOK]
    grids_spec = [(H_P, W_P), (H_P // 2, W_P)][:n_pairs]
    assert all(h * w == ln for (h, w), ln in zip(grids_spec, lengths))
    cu = torch.tensor([0] + list(torch.tensor(lengths).cumsum(0)),
                      dtype=torch.int32, device=device)
    Nq = Nk = int(cu[-1])
    x_src = torch.randn(Nq, D, device=device, dtype=dtype)
    x_tgt = torch.randn(Nk, D, device=device, dtype=dtype)
    grids = torch.tensor(grids_spec, device=device)
    return x_src, x_tgt, cu, grids, int(max(lengths))


def check_1_conf_range_and_shapes():
    dev, dt = _device(), _dtype()
    gate = UmfConfidenceGate(D, 64).to(dev, dt)
    x_src, x_tgt, cu, grids, _ = _make_inputs(dev, dt, n_pairs=2)
    conf = gate(x_src, x_tgt, cu, cu)
    assert conf.shape == (x_src.shape[0], 1), conf.shape
    assert 0.0 < float(conf.min()) and float(conf.max()) <= 1.0 and \
        float(conf.mean()) < 0.999, \
        f"Conf 值域异常: [{float(conf.min())}, {float(conf.max())}]"
    # b=0 (论文原式) 下 arg>0 → Conf 起步于 (0.5, 1); b 学习负值后可完全关断
    assert float(conf.min()) > 0.5 - 1e-3, \
        f"b=0 时 Conf 不应低于 0.5 (论文原式语义): {float(conf.min())}"

    # 数值稳定: 极端幅值特征 (方差头输出将被 clamp ±8 截断) 不产生 NaN/Inf
    x_big = x_src * 1e4
    x_tiny = x_tgt * 1e-6
    conf_ext = gate(x_big, x_tiny, cu, cu)
    assert torch.isfinite(conf_ext.float()).all(), "极端输入下 Conf 出现 NaN/Inf"
    # fp32 代数: 全程有限
    lv = gate.logvar_head_v(x_big.to(x_src.dtype)).float().clamp(
        -gate.LOGVAR_CLAMP, gate.LOGVAR_CLAMP)
    assert float(lv.abs().max()) <= gate.LOGVAR_CLAMP + 1e-4, "logvar clamp 未生效"
    print(f"[PASS] 1. Conf ∈ ({float(conf.min()):.4f}, {float(conf.max()):.4f}), "
          f"shape {tuple(conf.shape)} (B=2, |Q|≠|K| 段长), 极端幅值稳定")


def check_2_math_equivalence_eq5_eq6():
    """测试内独立重算 Eq.6 (InvU) / Eq.5 (Conf, 含 TIR 段级 GAP) 与 forward 对拍."""
    dev = _device()
    gate = UmfConfidenceGate(D, 64).to(dev, torch.float32)
    x_src, x_tgt, cu, grids, _ = _make_inputs(dev, torch.float32, n_pairs=2)
    with torch.no_grad():
        conf = gate(x_src, x_tgt, cu, cu)

        # ---- 独立重算 (不调用 gate.forward) ----
        lv_v = gate.logvar_head_v(x_src).clamp(-gate.LOGVAR_CLAMP, gate.LOGVAR_CLAMP)
        lv_t = gate.logvar_head_t(x_tgt).clamp(-gate.LOGVAR_CLAMP, gate.LOGVAR_CLAMP)
        s_v, s_t = F.softplus(gate.s_v_raw), F.softplus(gate.s_t_raw)
        T = F.softplus(gate.t_raw)
        invu_v = 1.0 / (torch.exp((s_v * lv_v).clamp(-gate.EXP_CLAMP, gate.EXP_CLAMP)) + gate.EPS)
        invu_t = 1.0 / (torch.exp((s_t * lv_t).clamp(-gate.EXP_CLAMP, gate.EXP_CLAMP)) + gate.EPS)
        n_pairs = int(cu.shape[0]) - 1
        seg_q = torch.repeat_interleave(
            torch.arange(n_pairs, device=cu.device), (cu[1:] - cu[:-1]).long())
        seg_k = torch.repeat_interleave(
            torch.arange(n_pairs, device=cu.device), (cu[1:] - cu[:-1]).long())
        seg_sum = torch.zeros(n_pairs, 1, device=cu.device).index_add_(0, seg_k, invu_t)
        seg_cnt = (cu[1:] - cu[:-1]).float().unsqueeze(1)
        invu_t_q = (seg_sum / seg_cnt).index_select(0, seg_q)
        conf_ref = torch.sigmoid(
            torch.sqrt(invu_v ** 2 + invu_t_q ** 2) / T + gate.b_raw)

        err = (conf - conf_ref).abs().max().item()
        assert err < 1e-6, f"Eq.5/6 数学等价失败: max_err={err:.3e}"

        # TIR 段级聚合语义: 同段 Q 位置共享同一 invu_t_q (Conf 的 TIR 贡献段内恒定)
        assert (invu_t_q[seg_q == 0] == invu_t_q[seg_q == 0][0]).all()
        print(f"[PASS] 2. Eq.5/Eq.6 数学等价 (独立重算 max_err={err:.2e}), "
              f"TIR 段级 GAP: 同段 Q 共享段可靠度, Q 侧逐位置判别保留")


def check_3_rejection_direction_and_hook_equivalence():
    """机制方向: 高方差 TIR → Conf 更低; 宿主挂点 delta_gated ≡ delta_raw · Conf."""
    dev, dt = _device(), _dtype()
    gate = UmfConfidenceGate(D, 64).to(dev, dt)
    x_src, x_tgt, cu, grids, _ = _make_inputs(dev, dt, n_pairs=1)
    with torch.no_grad():
        # 固定方差头为常数 logvar: 权重全零 + bias ±2 (RGB 侧归零 → 判别只来自 TIR)
        for head in (gate.logvar_head_v,):
            head[0].weight.zero_(); head[0].bias.zero_()
            head[2].weight.zero_(); head[2].bias.zero_()
        gate.logvar_head_t[0].weight.zero_(); gate.logvar_head_t[0].bias.zero_()
        gate.logvar_head_t[2].weight.zero_()
        gate.logvar_head_t[2].bias.fill_(2.0)     # "高方差" TIR (log σ² = +2)
        conf_noisy = gate(x_src, x_tgt, cu, cu)
        gate.logvar_head_t[2].bias.fill_(-2.0)    # "低方差" TIR (log σ² = −2)
        conf_clean = gate(x_src, x_tgt, cu, cu)
        assert float(conf_noisy.mean()) < float(conf_clean.mean()) - 1e-3, \
            (float(conf_noisy.mean()), float(conf_clean.mean()))
        # s 的单调性: TIR 方差固定为正时, 增大 s → InvU_t 降 → Conf 降 (机制方向)
        gate.logvar_head_t[2].bias.fill_(2.0)
        conf_s0 = gate(x_src, x_tgt, cu, cu)
        gate.s_t_raw.fill_(float(torch.log(torch.expm1(torch.tensor(3.0)))))  # s_t: 0.5→3.0
        conf_s3 = gate(x_src, x_tgt, cu, cu)
        assert float(conf_s3.mean()) < float(conf_s0.mean()) - 1e-3, "s 单调方向错误"

    # 宿主挂点等价: 出口非零后, 门控算子输出 ≡ 无门控算子输出 × Conf
    dtype = _dtype()
    m = _make_model(dev, dtype, seed=3, use_umf_gate=True, use_vacuum_state=False)
    with torch.no_grad():   # 出口离开零点 (模拟冷启动后), 排除 delta≡0 退化
        nn_module = m.out_proj
        torch.nn.init.xavier_uniform_(nn_module.weight)
        m2 = _make_model(dev, dtype, seed=3, use_umf_gate=False, use_vacuum_state=False)
        sd_no_gate = {k: v for k, v in m.state_dict().items() if 'umf_gate' not in k}
        missing, unexpected = m2.load_state_dict(sd_no_gate, strict=False)
        assert not missing and not unexpected, (missing, unexpected)
        x_src, x_tgt, cu, grids, mx = _make_inputs(dev, dtype, n_pairs=2, seed=3)
        out_gated = m(x_src, x_tgt, cu, cu, grids, grids, mx, mx)
        out_raw = m2(x_src, x_tgt, cu, cu, grids, grids, mx, mx)
        conf = m.umf_gate(x_src, x_tgt, cu, cu)
        # 挂点语义: out = x_src + delta·Conf (门控作用于注入残差, 非 whole-output)
        expect = x_src + (out_raw.float() - x_src.float()) * conf.float()
        err = (out_gated.float() - expect.float()).abs().max().item()
        tol = 5e-2 if dtype == torch.bfloat16 else 1e-5   # bf16 ulp ≈ 3.9e-3 (值域 O(4))
        assert err < tol, f"挂点等价失败 (dtype={dtype}): {err:.3e}"
    print(f"[PASS] 3. 机制方向: 高方差 TIR Conf={float(conf_noisy.mean()):.4f} < "
          f"低方差 {float(conf_clean.mean()):.4f}; s↑→Conf↓; "
          f"宿主挂点 delta_gated ≡ delta_raw·Conf (max_err={err:.2e})")


def check_4_switch_semantics():
    dev, dt = _device(), _dtype()
    # (a) 关闭: 零构建零参数, 前向与无门控基线逐位一致
    m_off = _make_model(dev, dt, seed=5, use_umf_gate=False, use_vacuum_state=True)
    m_base = _make_model(dev, dt, seed=5, use_umf_gate=False, use_vacuum_state=True)
    assert m_off.umf_gate is None and m_off.use_umf_gate is False
    off_keys = [k for k in m_off.state_dict() if 'umf_gate' in k]
    assert not off_keys, f"关闭时不应有 umf_gate 键: {off_keys[:3]}"
    x_src, x_tgt, cu, grids, mx = _make_inputs(dev, dt, n_pairs=2, seed=5)
    with torch.no_grad():
        assert torch.equal(m_off(x_src, x_tgt, cu, cu, grids, grids, mx, mx),
                           m_base(x_src, x_tgt, cu, cu, grids, grids, mx, mx))
    # (b) v 关 + 门控开 + g 开 (1-B/2-B PK 配置): 参数在位, 前向可跑
    m_pk = _make_model(dev, dt, seed=5, use_umf_gate=True, use_vacuum_state=False)
    pk_keys = [k for k in m_pk.state_dict() if 'umf_gate' in k]
    assert len(pk_keys) == 12, f"门控参数应为 12 张量 (2头×4 + 4标量): {len(pk_keys)}"
    n_gate = sum(p.numel() for p in m_pk.umf_gate.parameters())
    assert 100_000 < n_gate < 200_000, n_gate
    with torch.no_grad():
        out = m_pk(x_src, x_tgt, cu, cu, grids, grids, mx, mx)
    assert out.shape == x_src.shape and torch.isfinite(out.float()).all()
    # (c) state_dict 往返
    m_pk2 = _make_model(dev, dt, seed=99, use_umf_gate=True, use_vacuum_state=False)
    m_pk2.load_state_dict(m_pk.state_dict())
    with torch.no_grad():
        assert torch.equal(m_pk2(x_src, x_tgt, cu, cu, grids, grids, mx, mx), out)
    print(f"[PASS] 4. 开关语义: 关闭=零键+逐位一致; PK 配置 (g✓ v✗ 门控✓) 12 张量 "
          f"{n_gate:,} 参数; state_dict 往返逐位一致")


def check_5_cold_start_identity():
    dev, dt = _device(), _dtype()
    m = _make_model(dev, dt, seed=7, use_umf_gate=True, use_vacuum_state=False)
    x_src, x_tgt, cu, grids, mx = _make_inputs(dev, dt, n_pairs=2, seed=7)
    with torch.no_grad():
        out = m(x_src, x_tgt, cu, cu, grids, grids, mx, mx)
    assert torch.equal(out, x_src), "冷启动输出非恒等 (门控乘性破坏了出口零初始化恒等)!"
    # Proj 侧容器同规
    pf = ProjFusionAlignment(D, n_blocks=2, use_vacuum_state=False,
                             use_umf_gate=True).to(dev, dt)
    out_p = pf(x_src, x_tgt, cu, cu, grids, grids, mx, mx)
    assert torch.equal(out_p, x_src), "Proj 容器冷启动输出非恒等!"
    # 单模态退化: tgt 缺失 → 恒等透传 (门控不短路公理 2)
    out_single = m(x_src, None, cu, cu, grids, grids, mx, mx)
    assert torch.equal(out_single, x_src)
    print("[PASS] 5. 冷启动恒等: ViT 算子 / Proj 容器输出 ≡ 输入 逐位 "
          "(delta₀=0, 门控乘性不破坏); 单模态透传守恒")


def check_6_gradient_paths():
    dev, dt = _device(), _dtype()
    m = _make_model(dev, dt, seed=9, use_umf_gate=True, use_vacuum_state=False)
    x_src, x_tgt, cu, grids, mx = _make_inputs(dev, dt, n_pairs=2, seed=9)
    x_src.requires_grad_(True); x_tgt.requires_grad_(True)
    # 阶段 A (冷启动): 出口零 → 门控梯度 ∝ |delta| = 0 (固有后置时序), 但上游
    # 主干梯度照常流动
    loss = m(x_src, x_tgt, cu, cu, grids, grids, mx, mx).float().pow(2).sum()
    loss.backward()
    gate_grads_cold = [float(p.grad.abs().sum()) if p.grad is not None else 0.0
                       for p in m.umf_gate.parameters()]
    assert sum(gate_grads_cold) == 0.0, "冷启动期门控梯度应为 0 (delta≡0)"
    assert x_src.grad is not None and float(x_src.grad.abs().sum()) > 0
    # 阶段 B (出口非零): 门控参数经数据路径获得非零梯度
    for p in m.umf_gate.parameters():
        p.grad = None
    x_src.grad = None; x_tgt.grad = None
    with torch.no_grad():
        torch.nn.init.xavier_uniform_(m.out_proj.weight)
    loss = m(x_src, x_tgt, cu, cu, grids, grids, mx, mx).float().pow(2).sum()
    loss.backward()
    zero_names = [n for n, p in m.umf_gate.named_parameters()
                  if p.grad is None or float(p.grad.abs().sum()) == 0.0]
    assert not zero_names, f"出口非零后门控梯度仍死: {zero_names}"
    assert float(x_tgt.grad.abs().sum()) > 0, "TIR 侧经门控支路梯度断裂"
    print("[PASS] 6. 梯度路径: 冷启动门控梯度 ∝|delta|=0 (后置时序如实), "
          "出口非零后 12 参数全通 + TIR 支路 (x_tgt) 梯度流动")


def check_7_init_survival_meta_path():
    """模型级 _init_weights 分派路径 (from_pretrained meta 缺失键的等价复现):
    (a) 视觉子树真实路径 MoonVitPretrainedModel._init_weights;
    (b) 独立分派最坏情形 (容器被跳过, 单模块直达) 顶层 LocateAnything 分支."""
    from eaglevl.model.locany.modeling_locateanything import LocateAnythingPreTrainedModel
    from eaglevl.model.moon_vit.modeling_vit import MoonVitPretrainedModel
    enc = MoonVitEncoder(hidden_dim=D, num_layers=27, block_cfg=_make_block_cfg())
    enc.enable_spatial_alignment(bottleneck_dim=144, apply_layers="-4,-3,-2",
                                 disparity_heads=8, use_vacuum_state=False,
                                 use_umf_gate=True, umf_logvar_hidden=64)
    sa = enc.spatial_aligns[0]
    assert sa.umf_gate is not None

    def make_init(cls, needs_config):
        fake = SimpleNamespace(
            config=SimpleNamespace(
                initializer_range=None,
                text_config=SimpleNamespace(initializer_range=0.02),
            )) if needs_config else SimpleNamespace()
        return cls._init_weights.__get__(fake)

    def fake_initialize(init_fn, module):
        if getattr(module, "_is_hf_initialized", False):
            return
        init_fn(module)
        module._is_hf_initialized = True

    def assert_design_init(g):
        s_expect = float(torch.log(torch.expm1(torch.tensor(UmfConfidenceGate.S_INIT))))
        t_expect = float(torch.log(torch.expm1(torch.tensor(UmfConfidenceGate.T_INIT))))
        assert abs(float(g.s_v_raw) - s_expect) < 1e-6, float(g.s_v_raw)
        assert abs(float(g.s_t_raw) - s_expect) < 1e-6, float(g.s_t_raw)
        assert abs(float(g.t_raw) - t_expect) < 1e-6, float(g.t_raw)
        assert float(g.b_raw) == 0.0, float(g.b_raw)
        for head in (g.logvar_head_v, g.logvar_head_t):
            assert float(head[0].weight.abs().sum()) > 0, "方差头首层 xavier 丢失 (meta 路径)"
            assert (head[0].bias == 0).all()
            assert float(head[2].weight.abs().sum()) > 0, "方差头末层 xavier 丢失 (meta 路径)"
            assert (head[2].bias == 0).all()

    # (a) 视觉子树真实分派路径
    vit_init = make_init(MoonVitPretrainedModel, needs_config=False)
    for mm in sa.modules():
        fake_initialize(vit_init, mm)
    assert_design_init(sa.umf_gate)
    # (b) 独立分派 (顶层 LocateAnything._init_weights 直达门控模块)
    top_init = make_init(LocateAnythingPreTrainedModel, needs_config=True)
    g2 = UmfConfidenceGate(D, 64)
    with torch.no_grad():
        g2.s_v_raw.fill_(123.0); g2.b_raw.fill_(9.0)
        g2.logvar_head_v[0].weight.zero_()
    top_init(g2)
    assert_design_init(g2)
    print("[PASS] 7. 初始化存活: MoonVit 子树分派 + 顶层独立分派双路径下 "
          "s=0.5/T=1.0/b=0 标量 + 方差头 xavier/零 bias 全恢复")


def check_8_encoder_level_integration():
    dev, dt = _device(), _dtype()
    cfg = {
        "num_heads": 16, "hidden_dim": D, "mlp_dim": 4304,
        "activation": PytorchGELUTanh(), "attn_bias": True,
        "attn_implementation": "flash_attention_2",
    }
    torch.manual_seed(21)
    enc = MoonVitEncoder(hidden_dim=D, num_layers=27, block_cfg=cfg)
    enc.enable_spatial_alignment(bottleneck_dim=144, apply_layers="-4,-3,-2",
                                 disparity_heads=8, use_vacuum_state=False,
                                 use_umf_gate=True, umf_logvar_hidden=64)
    enc = enc.to(dev, dt)
    assert len(enc.spatial_aligns) == 3
    assert all(sa.use_umf_gate and sa.umf_gate is not None for sa in enc.spatial_aligns)
    assert all(not sa.use_vacuum_state for sa in enc.spatial_aligns)
    N = N_TOK
    cu = torch.tensor([0, N, 2 * N], dtype=torch.int32, device=dev)
    grids = torch.tensor([[H_P, W_P], [H_P, W_P]], device=dev)
    torch.manual_seed(22)
    x = torch.randn(2 * N, D, device=dev, dtype=dt)
    out = enc(x, grids, image_flags=torch.tensor([2]))
    assert out.shape == x.shape and torch.isfinite(out.float()).all()
    # 逐层门控实例独立 (随机初始化的方差头权重不重合; 标量 s/T/b 按设计恒同值)
    p0 = enc.spatial_aligns[0].umf_gate.logvar_head_v[0].weight
    p1 = enc.spatial_aligns[1].umf_gate.logvar_head_v[0].weight
    assert not torch.equal(p0, p1), "逐层门控实例参数被共享!"
    # 梯度检查点 + 反向: 全部层位门控参数进图
    enc.gradient_checkpointing = True
    x2 = x.clone().requires_grad_(True)
    out2 = enc(x2, grids, image_flags=torch.tensor([2]))
    out2.float().pow(2).sum().backward()
    for i, sa in enumerate(enc.spatial_aligns):
        for name, p in sa.umf_gate.named_parameters():
            assert p.grad is not None, f"层{i} 门控参数 {name} 未进计算图!"
    enc.eval()
    print("[PASS] 8. 编码器级: 27 层 + \"-4,-3,-2\" 注入 + PK 配置 (v✗ 门控✓) 前向/"
          "梯度检查点反向全通, 逐层门控实例独立")


def check_9_lr_group_routing():
    from eaglevl.train.trainer_monkey_patch import (
        build_lr_groups,
        resolve_projection_scale,
        resolve_spatial_scale,
    )
    # 与 shell/train_mm_rgbt_alignment.sh 默认 LR_SCALE 同口径 (不含 umf 新键 → 回落)
    lr_scale = {'vision_model': 1.0, 'llm': 1.0, 'mlp': 1.0,
                'spatial_out_proj': 20.0, 'spatial_mu': 20.0, 'spatial_geo': 10.0,
                'spatial_sem': 5.0, 'spatial_tau_head': 20.0,
                'proj_fusion': 10.0, 'proj_align': 10.0, 'proj_geo': 10.0,
                'proj_vac': 20.0}
    n_v = 'vision_model.encoder.spatial_aligns.0.umf_gate.logvar_head_t.0.weight'
    n_s = 'vision_model.encoder.spatial_aligns.0.umf_gate.s_v_raw'
    key, scale = resolve_spatial_scale(n_v, lr_scale)
    assert key == 'spatial_umf' and scale == 10.0, (key, scale)  # 回落 spatial_geo
    key, scale = resolve_spatial_scale(n_s, dict(lr_scale, spatial_umf=7.0))
    assert key == 'spatial_umf' and scale == 7.0, (key, scale)   # 显式键优先
    p_v = 'vision_model.projection_fusion.blocks.1.umf_gate.logvar_head_v.2.bias'
    key, scale = resolve_projection_scale(p_v, lr_scale)
    assert key == 'proj_umf' and scale == 10.0, (key, scale)     # 回落 proj_geo
    # 旧串回归: 非 umf 参数的路由与改动前一致
    key, scale = resolve_spatial_scale(
        'vision_model.encoder.spatial_aligns.0.out_proj.weight', lr_scale)
    assert (key, scale) == ('spatial_out_proj', 20.0)
    key, scale = resolve_projection_scale(
        'vision_model.projection_fusion.blocks.0.ffn.fc_in.weight', lr_scale)
    assert (key, scale) == ('proj_fusion', 10.0)
    # 端到端: build_lr_groups 把 umf 参数放进独立 (lr, decay) 组
    named = [(n_v, torch.nn.Parameter(torch.randn(4))),
             (p_v, torch.nn.Parameter(torch.randn(4))),
             ('vision_model.encoder.blocks.0.attn.qkv.weight',
              torch.nn.Parameter(torch.randn(4)))]
    groups = build_lr_groups(named, base_lr=1e-5, lr_scale=lr_scale,
                             decay_set=set(), weight_decay=0.0)
    # spatial 侧组键统一为 ('spatial', lr, decay) (子键仅定 lr); proj 侧组键 = 子键
    umf_lrs = set()
    for gk, gd in groups:
        if gk[0] in ('spatial', 'proj_umf'):
            umf_lrs.add((gk[0], gd['lr']))
    assert umf_lrs == {('spatial', 1e-4), ('proj_umf', 1e-4)}, umf_lrs

    # ★ 用户约定锁死: 门控 LR ≡ 10 × base_lr —— 直接解析训练脚本默认 LR_SCALE 串,
    #   显式键 / 旧串两级回落 / bare 兜底 三路都必须是 10× (防止后续改串跑偏)
    import re as _re
    sh = open(os.path.join(REPO_ROOT, 'shell/train_mm_rgbt_alignment.sh'),
              encoding='utf-8').read()
    m = _re.search(r'LR_SCALE="\$\{LR_SCALE:-(?P<s>[^"]+)\}"', sh)
    assert m, "脚本默认 LR_SCALE 串未找到"
    parsed = {}
    for kv in m.group('s').split(','):
        k_, v_ = kv.split(':')
        parsed[k_.strip()] = float(v_.strip())
    assert parsed.get('spatial_umf') == 10.0 and parsed.get('proj_umf') == 10.0, \
        f"脚本默认 LR_SCALE 的 umf 子档必须是 10.0: {parsed.get('spatial_umf')}, {parsed.get('proj_umf')}"
    legacy = {k_: v_ for k_, v_ in parsed.items() if 'umf' not in k_}
    _, s1 = resolve_spatial_scale(n_v, legacy)
    _, s2 = resolve_projection_scale(p_v, legacy)
    assert s1 == 10.0 and s2 == 10.0, (s1, s2)  # 旧串回落 geo 档 → 仍 10×
    print("[PASS] 9. LR 子档: spatial_umf/proj_umf 独立键 + 缺省回落 geo(10×) + "
          "显式键优先; 非 umf 参数路由回归一致; 端到端分组 lr=base×10; "
          "★脚本默认 LR_SCALE 三路核实 ≡ 10×base (显式/旧串回落/兜底)")


def check_10_three_chain_parity():
    digests, trees = [], {}
    for rel in CHAIN_FILES:
        path = os.path.join(REPO_ROOT, rel)
        src = open(path, encoding='utf-8').read()
        digests.append(hashlib.md5(src.encode('utf-8')).hexdigest())
        trees[rel] = ast.dump(ast.parse(src))
        assert 'UmfConfidenceGate' in trees[rel], f"{rel} 缺 UmfConfidenceGate"
    if len(set(digests)) == 1:
        print(f"[PASS] 10. 三链逐位一致: md5 {digests[0][:12]} × 3 "
              f"(训练/runtime/remote-code), AST 全树等价, UmfConfidenceGate 在位")
        return
    assert len(set(trees.values())) == 1, (
        f"三链 AST 不一致! md5={digests}; "
        "请重新同步 modeling_vit.py 三份副本 (FSPATIAL 文档 §三链同步纪律)")
    print(f"[PASS] 10. 三链 AST 等价 (md5 有漂移 {set(digests)}, AST 全树一致)")


def test_full_suite():
    check_1_conf_range_and_shapes()
    check_2_math_equivalence_eq5_eq6()
    check_3_rejection_direction_and_hook_equivalence()
    check_4_switch_semantics()
    check_5_cold_start_identity()
    check_6_gradient_paths()
    check_7_init_survival_meta_path()
    check_8_encoder_level_integration()
    check_9_lr_group_routing()
    check_10_three_chain_parity()
    print("\nALL UMF-GATE TESTS PASSED")


if __name__ == "__main__":
    test_full_suite()
