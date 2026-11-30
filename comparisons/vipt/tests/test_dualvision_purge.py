# -*- coding: utf-8 -*-
"""TASK-2026-RGB-T-REFAC-004 验收套件: DualVision 剥离纯洁性 + StereoGeoAlignment V3.2 规范.

对应任务书 §五 测试矩阵 (全部通过 = 重构完成):
  1. 结构纯洁性核验 (Zero Residual DualVision / Zero Dead Parameters):
     属性 / 参数名 / 模块名 / 三链源码零残留, 且旧 config.json (带 exit_fusion 键)
     仍可优雅降级加载 (融合模块不构建, 前向照常);
  2. 恒等映射冷启动断言 (Step 1 Identity): 算子全开 (apply_layers="6-26") 的
     首步输出与算子关闭基线**逐位一致** (out_proj 零初始化 ⇒ delta ≡ 0);
  3. 反向传播与梯度流通断言 (Anti-Deadlock Check): 2 步 AdamW 全参数梯度有限,
     且第 2 步几何/真空通道梯度确已打通 (非永久死锁);
  4. V3.2 算子规范: 无 mlp_tau / _geo_analytic 二元返回 / tau_raw[H] 静态逐头
     (无逐样本调制) / 真空 logit 标度闭环 ≡ mean_h(tau_raw);
  5. 三链同步: 三份 modeling_vit.py 的算子树逐位一致, runtime 链与 remote-code
     链整文件 md5 一致。

执行: pytest tests/test_dualvision_purge.py -v  或  python tests/test_dualvision_purge.py
"""
import glob
import hashlib
import math
import os
import re
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
_PROJECT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
CKPT = os.path.join(_PROJECT, "LocateAnything-3B")

D = 1152
H_P, W_P = 32, 40            # 560x448 / patch 14 (与 test_single_stream_exit 同基准)
N_TOK = H_P * W_P
N_LAYERS = 27

# DualVision 出口融合的完整标识族 (源码 / 属性 / 参数名中一经出现即视为残留)
_PURGE_PAT = re.compile(
    r"exit_fusion|ExitFusion|ExitGeoBias|DualVisionExitFusion"
    r"|enable_exit_fusion|_apply_exit_fusion|EXIT_FUSION")
_MIRROR_FILES = (
    "eaglevl/model/moon_vit/modeling_vit.py",
    "eaglevl/utils/locany/modeling_vit.py",
    "LocateAnything-3B/modeling_vit.py",
)
_ASSOC_FILES = (
    "eaglevl/model/locany/modeling_locateanything.py",
    "eaglevl/utils/locany/modeling_locateanything.py",
    "LocateAnything-3B/modeling_locateanything.py",
    "eaglevl/train/arguments.py",
    "eaglevl/train/trainer_monkey_patch.py",
    "eaglevl/train/locany_finetune_magi_stream.py",
)


def _md5(path):
    with open(path, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()


def _vision_cfg(spatial_alignment=None, single_stream_exit=True):
    from eaglevl.model.moon_vit.modeling_vit import MoonViTConfig

    cfg = MoonViTConfig(
        hidden_size=D, num_hidden_layers=N_LAYERS, num_attention_heads=16,
        intermediate_size=4304, patch_size=14, init_pos_emb_height=64,
        init_pos_emb_width=64, merge_kernel_size=(2, 2),
        spatial_alignment=spatial_alignment, single_stream_exit=single_stream_exit,
    )
    cfg._attn_implementation = "flash_attention_2"
    cfg.dtype = torch.bfloat16
    return cfg


def _build_vision_model(device, dtype, seed=0, apply_layers=None, load_base=True):
    """构建视觉塔: 载入真实基座权重 (vision_model.*), 可选动态开算子。

    两个模型用同一 seed + 同一基座权重 → 唯一变量只剩 apply_layers。
    """
    from eaglevl.model.moon_vit.modeling_vit import MoonVitPretrainedModel

    torch.manual_seed(seed)
    model = MoonVitPretrainedModel(_vision_cfg())
    if load_base:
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
    if apply_layers is not None:
        model.enable_spatial_alignment(
            bottleneck_dim=144, apply_layers=apply_layers, disparity_heads=8,
            use_geo_channel=True, use_vacuum_state=True, use_geo_bias=True)
    return model


# ---------------------------------------------------------------------------
# 1. 结构纯洁性 (Zero Residual DualVision)
# ---------------------------------------------------------------------------
def check_1_purge_purity():
    model = _build_vision_model("cpu", torch.float32, apply_layers="6-26")
    cfg = model.config

    # 属性 / 配置
    for attr in ("exit_fusion", "enable_exit_fusion", "_apply_exit_fusion"):
        assert not hasattr(model, attr), f"残留 {attr} 属性未清除"
    assert not hasattr(cfg, "exit_fusion"), "MoonViTConfig 残留 exit_fusion 属性"
    assert "exit_fusion" not in cfg.to_dict(), "config 序列化仍携带 exit_fusion"

    # 参数名 / 模块名: 零 DualVision、零 mlp_tau (Zero Dead Parameters)
    params = [n for n, _ in model.named_parameters()]
    modules = [n for n, _ in model.named_modules()]
    assert not any("exit_fusion" in n for n in params), "参数名残留 exit_fusion"
    assert not any("mlp_tau" in n for n in params), "参数名残留 mlp_tau"
    assert not any(_PURGE_PAT.search(n) for n in modules), "模块树残留出口融合"
    assert not any("mlp_tau" in n for n in modules), "模块树残留 mlp_tau"
    assert any(n.endswith("tau_raw") for n in params), \
        "算子真空基态参数 tau_raw 缺失 (V3.2 应保留逐头静态阈值)"

    # 三链源码零残留 (含"调用桩"清理后的关联文件)
    for rel in _MIRROR_FILES + _ASSOC_FILES:
        text = open(os.path.join(_PROJECT, rel), encoding="utf-8").read()
        assert not _PURGE_PAT.search(text), f"{rel} 源码残留 DualVision 标识"
        assert "self.mlp_tau" not in text, f"{rel} 残留 self.mlp_tau 分支"

    # 旧 config.json (实验期 checkpoint 携带 exit_fusion 键) 优雅降级: 不报错、
    # 不构建融合模块、前向照常 (键落入 PretrainedConfig kwargs, 行为与关闭一致)
    from eaglevl.model.moon_vit.modeling_vit import MoonViTConfig, MoonVitPretrainedModel

    legacy = MoonViTConfig(
        hidden_size=64, num_hidden_layers=2, num_attention_heads=4,
        intermediate_size=128, patch_size=14, init_pos_emb_height=64,
        init_pos_emb_width=64, single_stream_exit=True,
        exit_fusion={"enable": True, "n_blocks": 3, "window_radius": 1},
    )
    legacy._attn_implementation = "flash_attention_2"
    legacy_model = MoonVitPretrainedModel(legacy).eval().to(torch.bfloat16)
    assert not any("fusion" in n.lower() for n, _ in legacy_model.named_modules())
    # CPU 上 multihead_attention 需走 sdpa 兜底 (FA2 kernel 仅 CUDA 可用)
    import eaglevl.model.moon_vit.modeling_vit as mv

    saved_fa2 = mv.flash_attn_varlen_func
    mv.flash_attn_varlen_func = None
    try:
        with torch.no_grad():
            out = legacy_model(torch.randn(2 * 64, 3, 14, 14, dtype=torch.bfloat16),
                               torch.tensor([[8, 8], [8, 8]]),
                               image_flags=torch.tensor([2]))
    finally:
        mv.flash_attn_varlen_func = saved_fa2
    assert len(out) == 1 and not torch.isnan(out[0]).any(), "旧 config 降级路径前向异常"
    print("[PASS] 1. 架构纯洁性: 零 DualVision 残留 / 零 mlp_tau 残留 / 关联调用桩清零; "
          "旧 exit_fusion config 键优雅降级 (模块不建, 前向正常)")


# ---------------------------------------------------------------------------
# 2. 恒等映射冷启动 (Step 1 Identity)
# ---------------------------------------------------------------------------
def check_2_cold_start_identity(device, dtype):
    model_on = _build_vision_model(device, dtype, apply_layers="6-26")
    model_off = _build_vision_model(device, dtype, apply_layers=None)
    assert len(model_on.encoder.spatial_aligns) == 21, \
        f'"6-26" 应注入 21 个算子: {len(model_on.encoder.spatial_aligns)}'
    assert model_off.encoder.spatial_aligns is None, "算子关闭基线不应构建算子"

    torch.manual_seed(1)
    px = torch.randn(2 * N_TOK, 3, 14, 14, device=device, dtype=dtype)
    grid = torch.tensor([[H_P, W_P], [H_P, W_P]], device=device)
    flags = torch.tensor([2], device=device)

    with torch.no_grad():
        out_on = model_on(px, grid, image_flags=flags)
        out_off = model_off(px, grid, image_flags=flags)

    assert len(out_on) == 1 and len(out_off) == 1, "路线 B 应交付单流 (1 块)"
    assert not torch.isnan(out_on[0]).any() and not torch.isinf(out_on[0]).any()
    max_diff = (out_on[0].float() - out_off[0].float()).abs().max().item()
    assert max_diff == 0.0, \
        f"冷启动应逐位恒等 (out_proj 零初始化 ⇒ delta≡0), 实测最大差 {max_diff:.3e}"
    print(f"[PASS] 2. 冷启动态恒等: 21 层算子全开输出与算子关闭基线逐位一致 "
          f"(max_diff=0.0, 特征均值={out_on[0].mean():.3e})")


# ---------------------------------------------------------------------------
# 3. 反向传播与梯度流通 (Anti-Deadlock Check)
# ---------------------------------------------------------------------------
def check_3_backward_gradient_flow(device, dtype):
    model = _build_vision_model(device, dtype, apply_layers="6-26")
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)

    grad_norms = {}
    for step in range(1, 3):
        opt.zero_grad(set_to_none=True)
        torch.manual_seed(step)
        px = torch.randn(2 * N_TOK, 3, 14, 14, device=device, dtype=dtype)
        grid = torch.tensor([[H_P, W_P], [H_P, W_P]], device=device)
        flags = torch.tensor([2], device=device)

        out = model(px, grid, image_flags=flags)
        loss = out[0].float().sum()
        loss.backward()

        for name, param in model.named_parameters():
            if param.grad is None:
                continue
            assert not torch.isnan(param.grad).any(), f"Step {step} 梯度 NaN: {name}"
            assert not torch.isinf(param.grad).any(), f"Step {step} 梯度 Inf: {name}"

        if step == 1:
            assert model.encoder.spatial_aligns[0].out_proj.weight.grad.abs().max() > 0, \
                "ReZero 出口 out_proj 第一步梯度死锁"
        else:
            # 第 2 步: out_proj 已离开零点 → 几何/语义/真空通道梯度必须打通
            for slot in (0, 10, 20):
                sa = model.encoder.spatial_aligns[slot]
                for pname in ("q_sem.weight", "mlp_q_res.2.weight",
                              "mlp_k_res.2.weight", "mlp_L.2.weight"):
                    g = sa.get_parameter(pname).grad
                    assert g is not None and g.abs().max().item() > 0, \
                        f"Step 2 slot{slot}.{pname} 梯度为零 (通道未打通)"
                tau_g = sa.tau_raw.grad
                assert tau_g is not None and tau_g.abs().max().item() > 0, \
                    f"Step 2 slot{slot} 真空阈值 tau_raw 梯度为零"
        grad_norms[step] = loss.item()
        opt.step()
    print(f"[PASS] 3. 反向梯度: 2 步 AdamW 全参数梯度有限; Step 2 几何/语义/真空通道 "
          f"全部打通 (loss {grad_norms[1]:.3e} → {grad_norms[2]:.3e})")


# ---------------------------------------------------------------------------
# 4. V3.2 算子规范 (CPU fp32, 捕获回退输入)
# ---------------------------------------------------------------------------
def _capture_packed(m):
    captured = {}
    original = m._fallback_attention

    def wrapper(q, k, v, cu_q, cu_k, scale_d):
        captured.update(q=q, k=k, v=v, cu_q=cu_q, cu_k=cu_k)
        return original(q, k, v, cu_q, cu_k, scale_d)

    m._fallback_attention = wrapper
    return captured


def check_4_v32_spec():
    from eaglevl.model.moon_vit.modeling_vit import StereoGeoAlignment

    N = 64
    grids = torch.tensor([[8, 8], [8, 8]])
    cu = torch.tensor([0, N, 2 * N], dtype=torch.int32)
    torch.manual_seed(3)
    x_src = torch.randn(2 * N, D)
    x_tgt = torch.randn(2 * N, D)

    m = StereoGeoAlignment(1152, 144, 8)
    # (a) 结构: 无 mlp_tau, tau_raw 为逐头静态 Parameter
    assert not hasattr(m, "mlp_tau"), "mlp_tau 未彻底移除"
    assert not any("mlp_tau" in n for n, _ in m.named_parameters())
    assert isinstance(m.tau_raw, torch.nn.Parameter) and m.tau_raw.shape == (8,)
    assert m.tau_raw.requires_grad

    # (b) _geo_analytic 返回签名: 纯二元 (q_ana, k_ana), 不外传 GAP 上下文
    seen = {}
    original = m.geo._geo_analytic          # 解析对偶实现已下沉到几何核心 GeoVacCore

    def spy(*args, **kwargs):
        res = original(*args, **kwargs)
        seen["n"] = len(res)
        seen["shapes"] = tuple(t.shape for t in res)
        return res

    m.geo._geo_analytic = spy
    cap = _capture_packed(m)
    with torch.no_grad():
        m(x_src, x_tgt, cu, cu, grids, grids, max_seqlen_q=N, max_seqlen_k=N)
    assert seen["n"] == 2, f"_geo_analytic 应返回二元组, 实测 {seen['n']}"
    assert seen["shapes"] == ((2 * N, 32), (2 * N, 32)), seen["shapes"]

    # (c) 真空基态: 静态逐头 (无逐样本调制) + 标度闭环 Logit_vac ≡ mean_h(tau_raw)
    with torch.no_grad():
        m.tau_raw.copy_(torch.linspace(0.1, 0.9, 8))          # 逐头可分辨
    cap = _capture_packed(m)
    with torch.no_grad():
        m(x_src, x_tgt, cu, cu, grids, grids, max_seqlen_q=N, max_seqlen_k=N)
        # 换一组 TIR 内容 (同形状/同坐标) → 真空 logit 不得改变 (静态, 非逐样本)
        m(x_src, torch.randn_like(x_tgt), cu, cu, grids, grids,
          max_seqlen_q=N, max_seqlen_k=N)
    k_p, v_p, cu_ext, q_cap = cap["k"], cap["v"], cap["cu_k"], cap["q"]
    assert torch.equal(cu_ext, torch.tensor([0, N + 1, 2 * N + 2], dtype=torch.int32))
    vac = (cu_ext[1:] - 1).long()
    assert v_p[vac].abs().max().item() == 0.0, "真空 V 必须严格全零"
    idx_tau = 144 + torch.arange(8) * StereoGeoAlignment.ANALYTIC_HEAD_DIM + 2
    logits_vac = (q_cap[:, idx_tau] * k_p[vac][0, idx_tau].unsqueeze(0)).sum(-1) \
        / math.sqrt(144)
    expect = m.tau_raw.detach().mean().item()
    assert (logits_vac - expect).abs().max().item() < 1e-6, \
        f"Logit_vac ≠ mean_h(tau_raw): {logits_vac.unique().tolist()} vs {expect}"
    print(f"[PASS] 4. V3.2 规范: 无 mlp_tau; _geo_analytic 二元返回 {seen['shapes']}; "
          f"tau_raw[8] 静态逐头; 真空 logit 闭环 ≡ mean_h(tau_raw)={expect:.3f} "
          f"(TIR 内容变化不改变真空 logit)")


# ---------------------------------------------------------------------------
# 5. 三链同步 (算子区逐位一致 + runtime/remote md5)
# ---------------------------------------------------------------------------
def _source_block(path, start):
    text = open(path, encoding="utf-8").read()
    i = text.index(start)
    j = text.find("\n\n\n", i)
    return text[i:] if j < 0 else text[i:j]


def _normalized(block):
    """抹平训练链独有的梯度检查点声明 (三链有意差异, 非本次重构引入)."""
    return block.replace("    supports_gradient_checkpointing = True\n", "")


def check_5_three_chain_sync():
    for name in ("class StereoGeoAlignment(nn.Module):",
                 "def migrate_tau_state_dict",
                 "def single_stream_block_plan",
                 "class MoonVitPretrainedModel(PreTrainedModel):"):
        hashes = {_normalized(_source_block(os.path.join(_PROJECT, f), name))
                  for f in _MIRROR_FILES}
        assert len(hashes) == 1, f"三链算子区不一致: {name}"
    for rel in ("eaglevl/utils/locany/modeling_vit.py",
                "eaglevl/utils/locany/modeling_locateanything.py"):
        pairs = {"modeling_vit.py": "LocateAnything-3B/modeling_vit.py",
                 "modeling_locateanything.py":
                     "LocateAnything-3B/modeling_locateanything.py"}[os.path.basename(rel)]
        ha = _md5(os.path.join(_PROJECT, rel))
        hb = _md5(os.path.join(_PROJECT, pairs))
        assert ha == hb, f"runtime 链与 remote-code 链 md5 失同步: {rel}"
    print("[PASS] 5. 三链同步: 算子/迁移/块规划/容器四区逐位一致; "
          "runtime 链 == remote-code 链 (md5)")


def test_full_suite():
    check_1_purge_purity()
    check_4_v32_spec()
    check_5_three_chain_sync()
    if torch.cuda.is_available():
        device = torch.device("cuda")
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        check_2_cold_start_identity(device, dtype)
        check_3_backward_gradient_flow(device, dtype)
    else:
        print("[SKIP] 2/3. 无 CUDA, 跳过 GPU 冷启动与反向梯度测试")
    print("\nALL TESTS PASSED — DualVision 剥离 + StereoGeoAlignment V3.2 验收通过")


if __name__ == "__main__":
    test_full_suite()
