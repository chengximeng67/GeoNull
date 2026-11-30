# -*- coding: utf-8 -*-
"""分组学习率 (lr_scale 子键四档) 单元验证套件.

对应《五配置消融 v2 · 代码落地任务书》§1.3 与《分模块学习率修改指导书 v2·800 步》§1:
  1. 分组正确性: mock 参数名 (覆盖 §0.3 全部 8 类 geo 模块 + out_proj + mu_max_raw
     + tau_raw + mlp_tau (V3.1 独立 tau 双子键) + q/k/v_sem + vision/llm/mlp 各 1),
     断言每个名字落入的组 lr == 预期峰值 (base 1e-5 × 倍率)
  2. 向后兼容: 仅传旧键 `spatial_align: 10.0` 时所有 spatial 参数 lr 相等 (v1 行为);
     子键与旧键都缺省时回落 1.0
  3. 合并不变量: 相同 (模块类, lr, decay) 的参数并入同一 group; 组数 ≤ 12
  4. 无遗漏: 每个 requires_grad 的 spatial 参数恰好落入一个 spatial 组
     (不允许落到 vision/llm/mlp 组)
  5. v2 LR_SCALE 配置串端到端解析 → 全部 mock 名落组峰值正确
  6. 端到端 fake trainer: create_optimizer_various_lr 本体直接执行
     (真实参数名结构 + HF decay 口径 + AdamW), 逐名核对峰值 LR, 且无重复计入

执行: pytest tests/test_lr_scale_subgroups.py -v  或  python tests/test_lr_scale_subgroups.py
"""
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from eaglevl.train.trainer_monkey_patch import (  # noqa: E402
    build_lr_groups,
    resolve_spatial_scale,
)

BASE_LR = 1e-5

# v2 标准倍率 (任务书 §0.2)
V2_SCALE = {
    'vision_model': 1.0, 'llm': 1.0, 'mlp': 1.0,
    'spatial_out_proj': 20.0, 'spatial_mu': 20.0,
    'spatial_geo': 10.0, 'spatial_sem': 5.0,
    'spatial_tau_head': 10.0, 'spatial_tau_sample': 10.0,
}

# §0.3 真实 checkpoint 参数名样本: (参数名, 预期子键, 预期倍率)
SPATIAL_MOCKS = [
    ('vision_model.encoder.spatial_aligns.0.out_proj.weight',
     'spatial_out_proj', 20.0),
    ('vision_model.encoder.spatial_aligns.3.mu_max_raw',
     'spatial_mu', 20.0),
    ('vision_model.encoder.spatial_aligns.7.tau_raw',
     'spatial_tau_head', 10.0),
    ('vision_model.encoder.spatial_aligns.7.mlp_tau.2.weight',
     'spatial_tau_sample', 10.0),
    ('vision_model.encoder.spatial_aligns.11.q_sem.weight',
     'spatial_sem', 5.0),
    ('vision_model.encoder.spatial_aligns.11.k_sem.weight',
     'spatial_sem', 5.0),
    ('vision_model.encoder.spatial_aligns.11.v_sem.weight',
     'spatial_sem', 5.0),
    # 几何群 8 类模块 (mlp_A/L/b/k_res/q_res/mu/v_global/v_local)
    ('vision_model.encoder.spatial_aligns.5.mlp_A.0.weight',
     'spatial_geo', 10.0),
    ('vision_model.encoder.spatial_aligns.5.mlp_A.2.bias',
     'spatial_geo', 10.0),
    ('vision_model.encoder.spatial_aligns.5.mlp_L.0.weight',
     'spatial_geo', 10.0),
    ('vision_model.encoder.spatial_aligns.5.mlp_b.2.weight',
     'spatial_geo', 10.0),
    ('vision_model.encoder.spatial_aligns.5.mlp_k_res.0.weight',
     'spatial_geo', 10.0),
    ('vision_model.encoder.spatial_aligns.5.mlp_q_res.2.weight',
     'spatial_geo', 10.0),
    ('vision_model.encoder.spatial_aligns.5.mlp_mu.0.weight',
     'spatial_geo', 10.0),
    ('vision_model.encoder.spatial_aligns.5.mlp_v_global.2.weight',
     'spatial_geo', 10.0),
    ('vision_model.encoder.spatial_aligns.5.mlp_v_local.0.bias',
     'spatial_geo', 10.0),
]

# 主干各 1 个 (名称取真实结构)
BACKBONE_MOCKS = [
    ('vision_model.encoder.layers.5.self_attn.q_proj.weight', 'vision', 1.0),
    ('language_model.layers.10.mlp.gate_proj.weight', 'llm', 1.0),
    ('mlp1.0.weight', 'mlp', 1.0),
]

ALL_MOCKS = SPATIAL_MOCKS + BACKBONE_MOCKS

# 与 HF decay 规则同构的 mock: 名字含 'bias' 的排除, 其余 (含裸 Parameter
# mu_max_raw) 进 decay 组 —— Trainer.get_decay_parameter_names 的真实口径
def _decay_set(names):
    return {n for n in names if 'bias' not in n}


def _make_params(names):
    return [(n, torch.nn.Parameter(torch.zeros(4))) for n in names]


def _parse_lr_scale(s):
    """与 create_optimizer_various_lr 内一致的解析 (供串级用例)"""
    out = {}
    for pair in s.split(','):
        k, v = pair.split(':')
        out[k.strip()] = float(v.strip())
    return out


def _find_group(grouped, param):
    for gk, g in grouped:
        if any(p is param for p in g["params"]):  # Tensor 禁用 ==, 用对象同一性
            return gk, g
    return None, None


def check_1_group_correctness():
    names = [n for n, _, _ in ALL_MOCKS]
    params = _make_params(names)
    decay = _decay_set(names)
    grouped = build_lr_groups(params, BASE_LR, V2_SCALE, decay, 0.01)

    for (name, expected_key, expected_mult), (_, param) in zip(ALL_MOCKS, params):
        # 子键归属 (仅对 spatial 名有意义; 主干名靠组类标签验证)
        if name.startswith('vision_model.encoder.spatial_aligns.'):
            key, scale = resolve_spatial_scale(name, V2_SCALE)
            assert key == expected_key, f"{name}: 子键 {key} != 预期 {expected_key}"
            assert abs(scale - expected_mult) < 1e-9, f"{name}: 倍率 {scale} != {expected_mult}"
        # 落组 lr == 预期峰值 (base × 倍率)
        gk, g = _find_group(grouped, param)
        assert gk is not None, f"{name} 未落入任何组"
        expected_lr = BASE_LR * expected_mult
        assert abs(g["lr"] - expected_lr) <= expected_lr * 1e-9 + 1e-12, \
            f"{name}: 组 lr {g['lr']} != 预期峰值 {expected_lr}"
    print("[PASS] 1. 分组正确性: out_proj/mu_max=2e-4, geo/tau=1e-4, sem=5e-5, 主干=1e-5")


def check_2_backward_compatible():
    names = [n for n, _, _ in SPATIAL_MOCKS]
    params = _make_params(names)
    decay = _decay_set(names)

    # 仅传旧整组键: 所有 spatial 参数同 lr (v1 行为), 且不随子键分档
    legacy = {'vision_model': 1.0, 'llm': 1.0, 'mlp': 1.0, 'spatial_align': 10.0}
    grouped = build_lr_groups(params, BASE_LR, legacy, decay, 0.01)
    lrs = set()
    for (_, param) in params:
        gk, g = _find_group(grouped, param)
        assert gk is not None
        assert gk[0] == 'spatial'
        lrs.add(g["lr"])
    assert lrs == {BASE_LR * 10.0}, f"旧串回退后 spatial lr 应统一为 1e-4, 实测 {lrs}"

    # 子键与旧键都缺省: 回落 1.0 (无算子 boost 的安全默认)
    _, scale = resolve_spatial_scale(SPATIAL_MOCKS[0][0], {'vision_model': 1.0})
    assert scale == 1.0, f"全缺省应回落 1.0, 实测 {scale}"
    print("[PASS] 2. 向后兼容: 仅传 spatial_align 时与 v1 等价; 全缺省回落 1.0")


def check_3_merge_invariant():
    names = [n for n, _, _ in ALL_MOCKS]
    params = _make_params(names)
    decay = _decay_set(names)
    grouped = build_lr_groups(params, BASE_LR, V2_SCALE, decay, 0.01)

    # 相同 (类, lr, decay) 必须同组: out_proj 与 mu_max_raw 同为 20× decay → 并入一组
    by_name = dict(zip(names, [p for _, p in params]))
    gk_out, _ = _find_group(grouped, by_name['vision_model.encoder.spatial_aligns.0.out_proj.weight'])
    gk_mu, _ = _find_group(grouped, by_name['vision_model.encoder.spatial_aligns.3.mu_max_raw'])
    assert gk_out == gk_mu, f"同 (lr, decay) 应并入同组: {gk_out} != {gk_mu}"
    gk_tau, _ = _find_group(grouped, by_name['vision_model.encoder.spatial_aligns.7.tau_raw'])
    gk_geo, _ = _find_group(grouped, by_name['vision_model.encoder.spatial_aligns.5.mlp_A.0.weight'])
    assert gk_tau == gk_geo, f"tau_raw(10×) 与 geo decay 侧同 (lr, decay) 应并组: {gk_tau} != {gk_geo}"

    # 组数上限: 主干 3 类 (均 decay) + spatial 档数 × decay 归并
    assert len(grouped) <= 12, f"组数 {len(grouped)} 超上限 12: {grouped}"
    # 每个组内 lr / wd 一致
    for gk, g in grouped:
        assert g["params"], f"空组 {gk}"
        assert gk[1] == g["lr"]
    print(f"[PASS] 3. 合并不变量: 同 (类, lr, decay) 并组, 总组数 {len(grouped)} ≤ 12")


def check_4_no_leakage_and_no_miss():
    names = [n for n, _, _ in ALL_MOCKS]
    params = _make_params(names)
    decay = _decay_set(names)
    grouped = build_lr_groups(params, BASE_LR, V2_SCALE, decay, 0.01)

    spatial_names = {n for n, _, _ in SPATIAL_MOCKS}
    seen = {}
    for gk, g in grouped:
        for p in g["params"]:
            assert p not in seen, f"参数被重复分组: {gk} 与 {seen[p]}"
            seen[p] = gk
    # 每个 requires_grad 参数恰好一组 (14+ 个 mock 全部落组)
    assert len(seen) == len(names), f"落组数 {len(seen)} != 参数数 {len(names)}"
    # spatial 参数全部落入 spatial 组 (不得被 vision_model 子串抢先归主干)
    for (name, _, _), (_, param) in zip(SPATIAL_MOCKS, params):
        gk = seen[param]
        assert gk[0] == 'spatial', f"{name} 漏到 {gk[0]} 组"
    # 主干参数未被 spatial 分支吞掉
    for (name, expected_cls, _), (_, param) in zip(BACKBONE_MOCKS, params[len(SPATIAL_MOCKS):]):
        gk = seen[param]
        assert gk[0] == expected_cls, f"{name} 应归 {expected_cls}, 实测 {gk[0]}"
    print("[PASS] 4. 无遗漏无泄漏: spatial 16 个 mock 全部进 spatial 组, 主干归位")


def check_5_v2_config_string():
    """任务书 §0.2 的 LR_SCALE 串端到端解析 → 全部 mock 名落组峰值正确."""
    s = ("vision_model: 1.0, llm: 1.0, mlp: 1.0, "
         "spatial_out_proj: 20.0, spatial_mu: 20.0, "
         "spatial_geo: 10.0, spatial_sem: 5.0, "
         "spatial_tau_head: 10.0, spatial_tau_sample: 10.0")
    names = [n for n, _, _ in ALL_MOCKS]
    params = _make_params(names)
    decay = _decay_set(names)
    grouped = build_lr_groups(params, BASE_LR, _parse_lr_scale(s), decay, 0.01)
    for (name, expected_key, expected_mult), (_, param) in zip(ALL_MOCKS, params):
        if name.startswith('vision_model.encoder.spatial_aligns.'):
            key, _ = resolve_spatial_scale(name, _parse_lr_scale(s))
            assert key == expected_key
        gk, g = _find_group(grouped, param)
        assert abs(g["lr"] - BASE_LR * expected_mult) < 1e-10, f"{name}: lr {g['lr']}"
    print("[PASS] 5. v2 LR_SCALE 配置串端到端: 全部 19 个 mock 名峰值 LR 正确")


def check_6_e2e_fake_trainer():
    """端到端: 真 create_optimizer_various_lr 本体 (fake trainer + 真实参数名结构).

    验证 v1 半成品里的 `lr` 先用后赋 NameError 已修复, 且 DeepSpeed 侧
    optimizer_grouped_parameters 的分组与峰值 LR 全部正确。
    """
    import torch.nn as nn
    from types import SimpleNamespace

    from transformers import Trainer
    from eaglevl.train import trainer_monkey_patch as mp

    class _Spatial(nn.Module):
        def __init__(self):
            super().__init__()
            self.out_proj = nn.Linear(144, 64, bias=False)
            self.mu_max_raw = nn.Parameter(torch.zeros(8))
            self.tau_raw = nn.Parameter(torch.zeros(8))
            self.mlp_tau = nn.Sequential(nn.Linear(64, 8), nn.GELU(), nn.Linear(8, 8))
            self.q_sem = nn.Linear(64, 32, bias=False)
            self.k_sem = nn.Linear(64, 32, bias=False)
            self.v_sem = nn.Linear(64, 32, bias=False)
            self.mlp_A = nn.Sequential(nn.Linear(64, 8), nn.GELU(), nn.Linear(8, 4))
            self.mlp_L = nn.Sequential(nn.Linear(64, 8), nn.GELU(), nn.Linear(8, 6))
            self.mlp_b = nn.Sequential(nn.Linear(64, 8), nn.GELU(), nn.Linear(8, 2))
            self.mlp_k_res = nn.Sequential(nn.Linear(64, 8), nn.GELU(), nn.Linear(8, 2))
            self.mlp_q_res = nn.Sequential(nn.Linear(64, 8), nn.GELU(), nn.Linear(8, 2))
            self.mlp_mu = nn.Sequential(nn.Linear(64, 8), nn.GELU(), nn.Linear(8, 2))
            self.mlp_v_global = nn.Sequential(nn.Linear(64, 8), nn.GELU(), nn.Linear(8, 2))
            self.mlp_v_local = nn.Sequential(nn.Linear(64, 8), nn.GELU(), nn.Linear(8, 2))

    class _Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.vision_model = nn.Module()
            self.vision_model.encoder = nn.Module()
            self.vision_model.encoder.layers = nn.ModuleList([nn.Linear(8, 8)])
            self.vision_model.encoder.spatial_aligns = nn.ModuleList(
                [_Spatial(), _Spatial()])
            self.language_model = nn.Linear(8, 8)
            self.mlp1 = nn.Linear(8, 8)

    class _FakeTrainer:
        def __init__(self, model, lr_scale_str):
            self.model = model
            self.model_wrapped = model
            self.args = SimpleNamespace(learning_rate=BASE_LR, lr_scale=lr_scale_str,
                                        weight_decay=0.01)
        def get_decay_parameter_names(self, model):
            # HF 规则: 名字含 'bias' 排除 (+ LayerNorm 类, mock 中无)
            return [n for n, _ in model.named_parameters() if 'bias' not in n]

    original = Trainer.get_optimizer_cls_and_kwargs
    Trainer.get_optimizer_cls_and_kwargs = staticmethod(lambda args: (torch.optim.AdamW, {}))
    try:
        fake = _FakeTrainer(_Model(), "vision_model: 1.0, llm: 1.0, mlp: 1.0, "
                            "spatial_out_proj: 20.0, spatial_mu: 20.0, spatial_geo: 10.0, "
                            "spatial_sem: 5.0, spatial_tau_head: 10.0, spatial_tau_sample: 10.0")
        opt = mp.create_optimizer_various_lr(fake)
    finally:
        Trainer.get_optimizer_cls_and_kwargs = original

    assert isinstance(opt, torch.optim.AdamW)
    param_to_lr = {}
    for g in opt.param_groups:
        # torch 会把 AdamW 默认超参并入组, 这里只断言自定义三键齐全且无 class 残留
        assert {'params', 'lr', 'weight_decay'} <= set(g.keys()) and 'class' not in g, \
            f"组键异常: {g.keys()}"
        for p in g['params']:
            param_to_lr[p] = g['lr']
    assert len(param_to_lr) == len(list(fake.model.named_parameters())), "有参数漏组"

    # 逐名峰值 LR (A5 要求的 7 类: 1e-5 / 2e-4 / 2e-4 / 1e-4 / 1e-4 / 5e-5 / 主干 1e-5)
    def lr_of(sub):
        return {n: lr for n, lr in
                ((n, param_to_lr[p]) for n, p in fake.model.named_parameters())
                if sub in n}
    expect = {'vision_model.encoder.spatial_aligns.0.out_proj.weight': 2e-4,
              'vision_model.encoder.spatial_aligns.0.mu_max_raw': 2e-4,
              'vision_model.encoder.spatial_aligns.0.tau_raw': 1e-4,
              'vision_model.encoder.spatial_aligns.0.mlp_tau.0.weight': 1e-4,
              'vision_model.encoder.spatial_aligns.0.q_sem.weight': 5e-5,
              'vision_model.encoder.spatial_aligns.0.k_sem.weight': 5e-5,
              'vision_model.encoder.spatial_aligns.0.v_sem.weight': 5e-5,
              'vision_model.encoder.spatial_aligns.0.mlp_A.0.weight': 1e-4,
              'vision_model.encoder.spatial_aligns.0.mlp_v_local.0.bias': 1e-4,
              'vision_model.encoder.layers.0.weight': 1e-5,
              'language_model.weight': 1e-5,
              'mlp1.weight': 1e-5}
    for name, want in expect.items():
        hits = lr_of(name)
        assert len(hits) >= 1, f"{name} 不在优化器中"
        for n, lr in hits.items():
            assert abs(lr - want) <= want * 1e-9, f"{n}: lr {lr} != {want}"
    n_groups = len(opt.param_groups)
    assert n_groups <= 12, f"组数 {n_groups} 超 12"
    print(f"[PASS] 6. 端到端 fake trainer: create_optimizer 生成 {n_groups} 组 "
          f"(≤12), 全参数落组, 峰值 LR 逐名核对正确 (NameError 已修复)")


def check_7_exit_fusion_subgroups():
    """DualVision 出口融合子键分档 (2026-09-27): 几何/真空独立成档 + 缺省回退."""
    from eaglevl.train.trainer_monkey_patch import resolve_exit_fusion_scale

    scale = {'vision_model': 1.0, 'llm': 1.0, 'mlp': 1.0,
             'exit_fusion': 10.0, 'exit_fusion_geo': 10.0, 'exit_fusion_tau': 20.0}
    mocks = [
        ("vision_model.exit_fusion.blocks.0.attn.tau_raw", 'exit_fusion_tau', 20.0),
        ("vision_model.exit_fusion.blocks.2.attn.geo_bias.mlp_A.0.weight", 'exit_fusion_geo', 10.0),
        ("vision_model.exit_fusion.blocks.1.attn.geo_bias.mlp_q_res.2.bias", 'exit_fusion_geo', 10.0),
        ("vision_model.exit_fusion.blocks.0.attn.to_q.weight", 'exit_fusion', 10.0),
        ("vision_model.exit_fusion.blocks.2.ffn.fc_out.weight", 'exit_fusion', 10.0),
    ]
    names = [n for n, _, _ in mocks]
    params = _make_params(names)
    decay = _decay_set(names)
    grouped = build_lr_groups(params, BASE_LR, scale, decay, 0.01)
    for (name, ek, em), (_, param) in zip(mocks, params):
        key, mult = resolve_exit_fusion_scale(name, scale)
        assert (key, mult) == (ek, em), (name, key, mult)
        gk, g = _find_group(grouped, param)
        assert gk is not None and abs(g["lr"] - BASE_LR * em) < 1e-15, \
            f"{name}: 组 lr {g['lr']} != {BASE_LR * em}"
    # 缺省回退: 旧串只含 exit_fusion 键 → 子键参数回落融合主档, 行为不变
    legacy = {'vision_model': 1.0, 'llm': 1.0, 'mlp': 1.0, 'exit_fusion': 10.0}
    grouped2 = build_lr_groups(params, BASE_LR, legacy, decay, 0.01)
    for (name, _, _), (_, param) in zip(mocks, params):
        gk, g = _find_group(grouped2, param)
        assert abs(g["lr"] - BASE_LR * 10.0) < 1e-15, f"{name}: 回退后应为 1e-4"
    # 算子线 spatial tau_raw 不受出口子键影响 (走 resolve_spatial_scale)
    k_s, _ = resolve_spatial_scale(
        "vision_model.encoder.spatial_aligns.7.tau_raw", scale)
    assert k_s == 'spatial_tau_head', k_s
    print("[PASS] 7. 出口融合子键: geo=1e-4 / tau=2e-4 / 主档=1e-4 / 旧串回退不变 / 两线 tau 键互不干扰")


def test_full_suite():
    check_1_group_correctness()
    check_2_backward_compatible()
    check_3_merge_invariant()
    check_4_no_leakage_and_no_miss()
    check_5_v2_config_string()
    check_6_e2e_fake_trainer()
    check_7_exit_fusion_subgroups()
    print("\nALL LR-SCALE TESTS PASSED")


if __name__ == "__main__":
    test_full_suite()
