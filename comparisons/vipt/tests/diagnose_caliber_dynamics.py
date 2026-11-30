#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""双通道让位动力学诊断 (组件幅值代理, 支持 2×4 矩阵任意格子).

用途: 监控叠加态下两组件 (ViT 侧算子 / dualvision 出口融合) 相对各自单独跑的
幅值比 (叠加/单独), 量化"顶替/让位"动力学。判读:
  比值 ↓ 且不收敛   → 单调顶替 (弱通道被强通道吞并);
  比值 稳定在 plateau → 部分让位后达到新均衡 (分工变化, 非摆烂);
  比值 → 1         → 两通道独立分工 (互补)。

幅值代理: 算子 = spatial_aligns[*].out_proj |w|max 逐层均值 (27 层);
          出口 = exit_fusion.blocks[*].attn.to_out |w|max 逐块均值 (6 张量)。
两者初始均为 0 且同 lr 分组, 幅值可直接跨 run 比较。

用法 (env, 全部可选; 缺省 = 当前 dualout_stack vs zerotau 算子线 + bbase 出口对照):
  RUN_MAP="名字:权重根" RUN_MAP_B="名字:权重根" OP_REF="名字:算子单独权重根" \
  CKPTS="100,200,300,400" python3 tests/diagnose_caliber_dynamics.py
"""
import glob
import os
import re

from safetensors import safe_open

P = os.environ.get("CKPT_ROOT", "outputs")


def parse_run(spec):
    name, root = spec.split(":", 1)
    return name, root


def available_steps(root, wanted):
    out = []
    for c in wanted:
        d = os.path.join(root, f"checkpoint-{c}")
        if os.path.isdir(d) and glob.glob(os.path.join(d, "model-*.safetensors")):
            out.append(c)
    return out


def load_mean(ckpt_dir, pred):
    vals = []
    for shard in sorted(glob.glob(os.path.join(ckpt_dir, "model-*.safetensors"))):
        with safe_open(shard, framework="pt") as f:
            for k in f.keys():
                if pred(k):
                    vals.append(f.get_tensor(k).abs().max().item())
    return sum(vals) / len(vals) if vals else None


def collect(root, steps):
    rows = {}
    for c in available_steps(root, steps):
        d = os.path.join(root, f"checkpoint-{c}")
        rows[c] = {
            "op": load_mean(d, lambda k: "spatial_aligns" in k and "out_proj" in k),
            "tf": load_mean(d, lambda k: "exit_fusion" in k and "to_out" in k),
        }
    return rows


def fmt(v):
    return f"{v:.3e}" if v else "-"


def fmt_ratio(a, b):
    return f"{a / b:.2f}" if (a and b) else "-"


def main():
    stack_name, stack_root = parse_run(os.environ.get(
        "RUN_MAP", f"full+dualvision:{P}/train_mm_rgbt_dualout_stack"))
    bb_name, bb_root = parse_run(os.environ.get(
        "RUN_MAP_B", f"base+dualvision:{P}/ablation_caliber_bbase"))
    ref_name, ref_root = parse_run(os.environ.get(
        "OP_REF", f"zerotau:{P}/ablation_v31_zerotau"))
    steps = [int(c) for c in os.environ.get("CKPTS", "100,200,300").split(",")]

    stack = collect(stack_root, steps)
    bbase = collect(bb_root, steps)
    ref = collect(ref_root, steps)

    print(f"叠加 run: {stack_name} ({stack_root})")
    print(f"算子单独基准: {ref_name} ({ref_root}) | 出口单独对照: {bb_name} ({bb_root})")
    print(f"\n{'step':>6} {'算子(叠加)':>12} {'算子(单独)':>12} {'比值':>7} "
          f"{'出口(叠加)':>12} {'出口(单独)':>12} {'比值':>7}")
    for c in sorted(set(stack) | set(bbase) | set(ref)):
        s = stack.get(c, {})
        b = bbase.get(c, {})
        r = ref.get(c, {})
        print(f"{c:>6} {fmt(s.get('op')):>12} {fmt(r.get('op')):>12} "
              f"{fmt_ratio(s.get('op'), r.get('op')):>7} "
              f"{fmt(s.get('tf')):>12} {fmt(b.get('tf')):>12} "
              f"{fmt_ratio(s.get('tf'), b.get('tf')):>7}")
    print("\n判读: 比值↓不收敛=单调顶替 | plateau=部分让位达新均衡 | →1=独立分工(互补)")


if __name__ == "__main__":
    main()
