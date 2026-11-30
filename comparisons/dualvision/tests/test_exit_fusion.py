# -*- coding: utf-8 -*-
"""DualVision 出口融合 (双进单出 v2) 验证套件.

目标: 出口特征 (final_layernorm 之后, patch_merger 之前) 上, 以 RGB patch token
为 Q、TIR patch token 为 K/V 做 n_blocks 级串联局部交叉注意力, TIR 能量被吸收
进 RGB 行后仍由 _drop_tir_streams 统一销毁 —— 下游交付布局与 Route B 完全一致。

验收断言:
  1. 融合模块单元测试: identity 冷启动逐位直通 / xavier 模式非直通 / 梯度可达;
  2. 窗口掩码语义: 中心对齐映射, 半径窗口, Hq≠Hk 支持;
  3. 视觉出口 (GPU): identity 冷启动下融合开关开/关输出逐位一致;
     融合参数扰动后输出变化但交付布局不变; 配对/None 启发式/多对打包全分支;
  4. config 透传: MoonViTConfig / LocateAnythingConfig 的 exit_fusion 键;
  5. 三链 md5 同步: modeling_vit (utils 链 == LocateAnything-3B 远程码链)。

执行: python tests/test_exit_fusion.py
"""
import hashlib
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

_PROJECT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
CKPT = os.path.join(_PROJECT, "LocateAnything-3B")

D = 1152
H_P, W_P = 32, 40  # 560x448 / patch 14
N_TOK = H_P * W_P


def _md5(path):
    with open(path, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()


# ---------------------------------------------------------------------------
# 1. 融合模块单元测试 (纯 CPU)
# ---------------------------------------------------------------------------
def check_1_fusion_module():
    from eaglevl.model.moon_vit.modeling_vit import DualVisionExitFusion

    torch.manual_seed(0)
    Hq, Wq, Hk, Wk = 8, 10, 8, 10
    x_src = torch.randn(Hq * Wq, D)
    x_tgt = torch.randn(Hk * Wk, D)

    # identity 冷启动: 输出逐位等于输入 (残差出口零初始化)
    fusion = DualVisionExitFusion(hidden_dim=D, n_blocks=3, n_heads=4, init_mode="identity")
    out = fusion(x_src, x_tgt, (Hq, Wq), (Hk, Wk))
    assert out.shape == x_src.shape
    assert torch.equal(out, x_src), "identity 冷启动应逐位等于输入"

    # 梯度可达: 残差出口零初始化仍能收到非零梯度
    out = fusion(x_src.requires_grad_(True), x_tgt, (Hq, Wq), (Hk, Wk))
    out.sum().backward()
    g = fusion.blocks[0].attn.to_out.weight.grad
    assert g is not None and g.abs().sum() > 0, "零初始化下 to_out 梯度应为非零"

    # xavier 模式: 非直通
    fusion_x = DualVisionExitFusion(hidden_dim=D, n_blocks=3, n_heads=4, init_mode="xavier")
    assert not torch.equal(fusion_x(x_src, x_tgt, (Hq, Wq), (Hk, Wk)), x_src)

    # _fspatial_owned 标记: 容器直属子 Linear 不被常规 _init_weights 重置
    from eaglevl.model.moon_vit.modeling_vit import MoonVitPretrainedModel
    for m in fusion.modules():
        if isinstance(m, torch.nn.Linear) and not isinstance(m, torch.nn.LayerNorm):
            assert getattr(m, "_fspatial_owned", False), "融合子 Linear 应携带跳过标记"
    print("[PASS] 1. 融合模块: identity 逐位直通, 梯度非零, xavier 非直通, 跳过标记齐全")


# ---------------------------------------------------------------------------
# 2. 窗口掩码语义 (纯 CPU)
# ---------------------------------------------------------------------------
def check_2_mask_semantics():
    from eaglevl.model.moon_vit.modeling_vit import ExitFusionCrossAttention

    attn = ExitFusionCrossAttention(embed_dim=D, num_heads=4, window_radius=1)

    # 等网格: (hq,wq) 中心映射 = 自身, 半径 1 → (2r+1)^2 边界裁剪
    Hq, Wq = 4, 4
    allow = attn._allow_mask(Hq, Wq, Hq, Wq, torch.device("cpu"))[0, 0]
    for qi in range(Hq * Wq):
        hq, wq = divmod(qi, Wq)
        expect = {(min(max(hq + dh, 0), Hq - 1), min(max(wq + dw, 0), Wq - 1))
                  for dh in (-1, 0, 1) for dw in (-1, 0, 1)}
        got = {divmod(ki, Wq) for ki in torch.nonzero(allow[qi]).flatten().tolist()}
        assert got == expect, (qi, got, expect)

    # 异构网格: Hq=4, Hk=2 (中心缩放映射), Q 行 3 → hk_c=int(3.5*2/4)=1
    Hq2, Wq2, Hk2, Wk2 = 4, 4, 2, 2
    allow2 = attn._allow_mask(Hq2, Wq2, Hk2, Wk2, torch.device("cpu"))[0, 0]
    hk_c_last = int((3 + 0.5) * Hk2 / Hq2)
    assert hk_c_last == 1
    got_last = {divmod(ki, Wk2) for ki in torch.nonzero(allow2[15]).flatten().tolist()}
    expect_last = {(0, 0), (0, 1), (1, 0), (1, 1)}  # 半径 1 覆盖 2x2 全部
    assert got_last == expect_last, (got_last, expect_last)

    # 缓存语义: 同键返回同一张量 (SDPA 前的常量掩码复用)
    a1 = attn._allow_mask(2, 2, 2, 2, torch.device("cpu"))
    a2 = attn._allow_mask(2, 2, 2, 2, torch.device("cpu"))
    assert a1 is a2 and a1.dtype == torch.bool
    print("[PASS] 2. 窗口掩码: 中心对齐映射/边界裁剪/异构网格/常量掩码缓存")


# ---------------------------------------------------------------------------
# 3. 视觉出口融合 (GPU)
# ---------------------------------------------------------------------------
def _build_vision_model(exit_fusion, single_stream_exit, device, dtype):
    from eaglevl.model.moon_vit.modeling_vit import MoonViTConfig, MoonVitPretrainedModel

    cfg = MoonViTConfig(hidden_size=D, num_hidden_layers=27, num_attention_heads=16,
                        intermediate_size=4304, patch_size=14, init_pos_emb_height=64,
                        init_pos_emb_width=64, merge_kernel_size=(2, 2),
                        single_stream_exit=single_stream_exit)
    if exit_fusion:
        cfg.exit_fusion = {"enable": True, "n_blocks": 3, "window_radius": 1,
                           "n_heads": 4, "init_mode": "identity"}
    cfg._attn_implementation = "flash_attention_2"
    cfg.dtype = torch.bfloat16
    model = MoonVitPretrainedModel(cfg)

    from safetensors import safe_open
    import glob
    prefix = "vision_model."
    state = {}
    for shard in sorted(glob.glob(os.path.join(CKPT, "model-*.safetensors"))):
        with safe_open(shard, framework="pt") as f:
            for key in f.keys():
                if key.startswith(prefix):
                    state[key[len(prefix):]] = f.get_tensor(key)
    model.load_state_dict(state, strict=False)
    return model.eval().to(device=device, dtype=dtype)


def check_3_vision_exit_fusion(device, dtype):
    from eaglevl.model.moon_vit.modeling_vit import MoonVitPretrainedModel

    torch.manual_seed(0)
    N = N_TOK
    px = torch.randn(2 * N, 3, 14, 14, device=device, dtype=dtype)
    grid = torch.tensor([[H_P, W_P], [H_P, W_P]], device=device)

    model_off = _build_vision_model(False, True, device, dtype)
    model_on = _build_vision_model(True, True, device, dtype)

    assert model_on.exit_fusion is not None and model_off.exit_fusion is None

    with torch.no_grad():
        out_on = model_on(px, grid, image_flags=torch.tensor([2], device=device))
        out_off = model_off(px, grid, image_flags=torch.tensor([2], device=device))
        out_on_none = model_on(px, grid, image_flags=None)

    # identity 冷启动: 融合开关开/关输出逐位一致 (TIR 销毁布局也一致)
    assert len(out_on) == len(out_off) == 1
    assert out_on[0].shape == out_off[0].shape == (N // 4, 4 * D)
    assert torch.equal(out_on[0], out_off[0]), "identity 冷启动下融合前后应逐位一致"
    assert torch.equal(out_on_none[0], out_on[0]), "None 启发式与 flags=[2] 路径应一致"

    # 扰动融合参数: 输出变化但交付布局不变 (TIR 仍销毁, 单块交付)
    for p in model_on.exit_fusion.parameters():
        p.data.normal_(0.0, 0.02)
    with torch.no_grad():
        out_pert = model_on(px, grid, image_flags=torch.tensor([2], device=device))
        dummy = torch.zeros(4, 3, 14, 14, device=device, dtype=dtype)
        px_m = torch.cat([dummy, px], dim=0)
        grid_m = torch.tensor([[2, 2], [H_P, W_P], [H_P, W_P]], device=device)
        out_m = model_on(px_m, grid_m, image_flags=torch.tensor([0, 2], device=device))
        px_mm = torch.cat([px, px], dim=0)
        grid_mm = torch.tensor([[H_P, W_P]] * 4, device=device)
        out_mm = model_on(px_mm, grid_mm, image_flags=torch.tensor([2, 2], device=device))
        out_mm_none = model_on(px_mm, grid_mm, image_flags=None)

    assert not torch.equal(out_pert[0], out_off[0]), "扰动后融合输出应偏离基线"
    assert len(out_m) == 2 and out_m[0].shape[0] == 1, "dummy+配对: dummy 保留, 配对交付 1 块"
    assert len(out_mm) == 2, f"多对 [2,2] 应交付 2 块 (每对融合+销毁): {len(out_mm)}"
    # None 启发式仅在块数恰为 2 时视为单对; 4 块走 Route A 全量交付 (4 块, 不融合不销毁)
    assert len(out_mm_none) == 4, f"None + 4 块应 Route A 全量交付: {len(out_mm_none)}"
    print("[PASS] 3. 视觉出口: identity 逐位一致 / 扰动后布局不变 / [0,2]/[2,2]/None 全分支")

    # 梯度可达 (训练态): 融合参数在反向传播中收到非零梯度
    for p in model_on.exit_fusion.parameters():
        p.requires_grad_(True)
    model_on.train()
    out = model_on(px, grid, image_flags=torch.tensor([2], device=device))
    loss = sum(t.float().sum() for t in out)
    loss.backward()
    g = model_on.exit_fusion.blocks[0].attn.to_out.weight.grad
    assert g is not None and g.abs().sum() > 0, "训练态下融合参数应收到非零梯度"
    model_on.eval()
    print("[PASS] 3b. 训练态: 融合参数反向梯度非零")


# ---------------------------------------------------------------------------
# 4. config 透传 (纯 CPU)
# ---------------------------------------------------------------------------
def check_4_config_passthrough():
    from eaglevl.model.moon_vit.modeling_vit import MoonViTConfig
    from eaglevl.model.locany.configuration_locateanything import LocateAnythingConfig

    cfg = MoonViTConfig(exit_fusion={"enable": True, "n_blocks": 2})
    assert isinstance(cfg.exit_fusion, dict) and cfg.exit_fusion["enable"] is True
    cfg_off = MoonViTConfig()
    assert cfg_off.exit_fusion is None

    cfg_top = LocateAnythingConfig(
        vision_config={"model_type": "moonvit",
                       "exit_fusion": {"enable": True, "n_blocks": 3}},
        text_config={"architectures": ["Qwen2ForCausalLM"]})
    assert cfg_top.vision_config.exit_fusion == {"enable": True, "n_blocks": 3}
    # 序列化往返 (checkpoint config.json 持久化路径)
    rt = LocateAnythingConfig.from_dict(cfg_top.to_dict())
    assert rt.vision_config.exit_fusion == {"enable": True, "n_blocks": 3}
    print("[PASS] 4. config 透传: MoonViTConfig / LocateAnythingConfig / 序列化往返")


# ---------------------------------------------------------------------------
# 5. 三链 md5 同步 (modeling_vit: utils 链 == LocateAnything-3B)
# ---------------------------------------------------------------------------
def check_5_md5_sync():
    def _md5(path):
        with open(path, "rb") as f:
            return hashlib.md5(f.read()).hexdigest()

    a = os.path.join(_PROJECT, "eaglevl/utils/locany/modeling_vit.py")
    b = os.path.join(_PROJECT, "LocateAnything-3B/modeling_vit.py")
    assert _md5(a) == _md5(b), "三链失同步: utils/locany/modeling_vit != LocateAnything-3B/modeling_vit"
    # 训练链应含融合模块 (与 runtime 链逻辑同步, 不要求逐字节一致)
    for path in (a, os.path.join(_PROJECT, "eaglevl/model/moon_vit/modeling_vit.py")):
        src = open(path, encoding="utf-8").read()
        for token in ("class DualVisionExitFusion", "class ExitFusionBlock",
                      "class ExitFusionCrossAttention", "_apply_exit_fusion",
                      "exit_fusion",
                      # 容器初始化覆盖守卫 (bgeo/bgv 首步 NaN 事故回归):
                      "isinstance(module, ExitGeoBias)",
                      "isinstance(module, DualVisionExitFusion)"):
            assert token in src, f"{path} 缺少出口融合实现: {token}"
    print("[PASS] 5. 三链同步: utils==LocateAnything-3B (md5), 训练链含融合实现")


# ---------------------------------------------------------------------------
# 6. 口径开关组合 (纯 CPU): 几何偏置 / 真空列 / 组合
# ---------------------------------------------------------------------------
def check_6_caliber_switches():
    import torch.nn as nn
    from eaglevl.model.moon_vit.modeling_vit import (
        DualVisionExitFusion, ExitGeoBias)

    torch.manual_seed(0)
    Hq, Wq, Hk, Wk = 8, 10, 8, 10
    x_src = torch.randn(Hq * Wq, D)
    x_tgt = torch.randn(Hk * Wk, D)
    grid_q, grid_k = (Hq, Wq), (Hk, Wk)

    # (a) 几何开: 8 头逐头几何偏置, 前向有限, 恒等冷启动仍逐位成立
    f_geo = DualVisionExitFusion(hidden_dim=D, n_blocks=3, n_heads=1,
                                 use_geo_channel=True, init_mode="identity")
    assert f_geo.blocks[0].attn.heads == 8, "几何口径应收口注意力头数 = 8"
    assert isinstance(f_geo.blocks[0].attn.geo_bias, ExitGeoBias)
    out_geo = f_geo(x_src, x_tgt, grid_q, grid_k)
    assert torch.isfinite(out_geo).all() and torch.equal(out_geo, x_src), \
        "几何口径开启 + identity 冷启动仍应逐位等于输入"
    assert f_geo.blocks[0].attn.geo_bias.mlp_A[0].weight.grad is None, \
        "冷启动 (to_out=0) 下几何参数梯度应为零 (前向无 backward)"
    f_geo.train()
    for blk in f_geo.blocks:
        nn.init.normal_(blk.attn.to_out.weight, std=0.02)
    f_geo(x_src, x_tgt, grid_q, grid_k).sum().backward()
    assert f_geo.blocks[0].attn.geo_bias.mlp_A[0].weight.grad is not None, \
        "to_out 扰动后几何参数应收到梯度"

    # (b) 真空列: tau_raw 极负 → 弃权列权重≈0 → 输出 == base; 极正 → 全部质量在
    #     真空列 (V_vac=0) → attn_out=0 → identity 下输出 == 输入 (逐位)
    f_vac = DualVisionExitFusion(hidden_dim=D, n_blocks=3, n_heads=4,
                                 use_vacuum_state=True, init_mode="identity")
    f_base = DualVisionExitFusion(hidden_dim=D, n_blocks=3, n_heads=4,
                                  init_mode="identity")
    f_vac.load_state_dict(f_base.state_dict(), strict=False)
    with torch.no_grad():
        out_base = f_base(x_src, x_tgt, grid_q, grid_k)
        for tau in (-1e4, 1e4):
            for blk in f_vac.blocks:
                nn.init.constant_(blk.attn.tau_raw, tau)
            out_vac = f_vac(x_src, x_tgt, grid_q, grid_k)
            assert torch.isfinite(out_vac).all()
            assert torch.equal(out_vac, out_base), f"tau={tau} 真空极值应退化为基线输出"
    # tau_raw 梯度可达 (to_out 扰动后)
    for p in f_vac.parameters():
        p.requires_grad_(True)
    for blk in f_vac.blocks:
        nn.init.normal_(blk.attn.to_out.weight, std=0.02)
    f_vac.train()
    f_vac(x_src, x_tgt, grid_q, grid_k).sum().backward()
    assert f_vac.blocks[0].attn.tau_raw.grad is not None, "真空列 tau_raw 应有梯度"

    # (c) 几何 + 真空 组合: 前向有限, 恒等冷启动守恒
    f_both = DualVisionExitFusion(hidden_dim=D, n_blocks=3, n_heads=1,
                                  use_geo_channel=True, use_vacuum_state=True,
                                  init_mode="identity")
    out_both = f_both(x_src, x_tgt, grid_q, grid_k)
    assert torch.isfinite(out_both).all() and torch.equal(out_both, x_src)
    print("[PASS] 6. 口径开关: 几何(逐头偏置/冷启动守恒/梯度可达)/真空(极值退化/tau_raw 梯度)/组合 全分支")


def check_7_init_coverage():
    """初始化覆盖回归 (bgeo/bgv 首步 NaN 事故, 2026-09-27):
    把容器全部参数填成垃圾值后调用 _reset_parameters, 必须全部恢复为有限且量级有界
    —— 直接拦截 '漏初始化某层' 类缺陷 (meta-device 加载路径下垃圾值 → bf16 溢出 NaN)。"""
    from eaglevl.model.moon_vit.modeling_vit import DualVisionExitFusion, ExitGeoBias

    torch.manual_seed(0)
    for cls, kwargs in ((DualVisionExitFusion,
                         dict(hidden_dim=D, n_blocks=3, n_heads=1,
                              use_geo_channel=True, use_vacuum_state=True)),
                        (ExitGeoBias, dict(hidden_dim=D, disparity_heads=8))):
        m = cls(**kwargs)
        with torch.no_grad():
            for p in m.parameters():
                p.fill_(3.0e37)  # 模拟 meta-device 垃圾值
        m._reset_parameters()
        for name, p in m.named_parameters():
            x = p.detach().float()
            assert torch.isfinite(x).all(), f"{cls.__name__}.{name} 重置后含非有限值 (漏初始化)"
            assert x.abs().max() < 1e3, \
                f"{cls.__name__}.{name} 重置后量级异常 |max|={x.abs().max().item():.3e} (漏初始化)"
    # 加载路径权重抽查脚本存在性 (生产验收脚本)
    assert os.path.isfile(os.path.join(_PROJECT, "tests", "diagnose_caliber_dynamics.py"))
    print("[PASS] 7. 初始化覆盖: 垃圾值填充后 _reset_parameters 全参恢复 (几何/融合容器)")


def test_full_suite():
    check_1_fusion_module()
    check_2_mask_semantics()
    check_6_caliber_switches()
    check_7_init_coverage()
    check_4_config_passthrough()
    check_5_md5_sync()
    if torch.cuda.is_available():
        device = torch.device("cuda")
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        check_3_vision_exit_fusion(device, dtype)
    else:
        print("[SKIP] 3. 无 CUDA, 跳过视觉出口 GPU 测试")
    print("\nALL TESTS PASSED — DualVision 出口融合 (双进单出 v2) 验证通过")


if __name__ == "__main__":
    test_full_suite()
