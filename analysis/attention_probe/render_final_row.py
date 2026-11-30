#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# 数据: RGBTREC_ROOT=<含 Visible/ Thermal/ 的数据根> (DET_JSONL 可覆盖测试标注)
# 权重: 捕获脚本均需 --ckpt <checkpoint 目录>
"""最终图：1×4 一行，RGB 底 + 青色交叉注意力，子标题置于每幅图正下方。

用法:
  python render_final_row.py --out results/geo_attention_full
  python render_final_row.py --pad 60 --out results/geo_attention_crop
"""
import argparse
import json
import os

import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
PROBE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
# 数据根: RGBTREC_ROOT 指向含 Visible/ Thermal/ 的目录; 测试标注默认取本仓发布件
DATA = os.environ.get("RGBTREC_ROOT", os.path.join(REPO, "data", "RGB-T-REC", "All"))
_DET_DEFAULT = os.path.join(REPO, "locany_recipe", "det_test.jsonl")
DET = os.environ.get("DET_JSONL", _DET_DEFAULT)
DET_JSONL = DET
VIS = VISIBLE_DIR = os.path.join(DATA, "Visible")
TIR = THERMAL_DIR = os.path.join(DATA, "Thermal")
RES = os.path.join(PROBE, "results")
CYAN = np.array([0.0, 0.85, 1.0], np.float32)
SPECS = [
    ("(a) Intra-encoder + Geo", "vattn_cross_geo_{sid}.npz"),
    ("(b) Intra-encoder", "vattn_cross_plain_{sid}.npz"),
    ("(c) Encoder-exit + Geo", "attn_proj_g_{sid}.npz"),
    ("(d) Encoder-exit", "attn_proj_plain_{sid}.npz"),
]


def meta(sid):
    for line in open(DET):
        d = json.loads(line)
        fn = d.get("filename", "")
        if os.path.splitext(fn)[0] == sid:
            return fn, d["width"], d["height"], [o["bbox"] for o in d.get("objects", []) if o.get("bbox")]
    raise SystemExit(sid)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--id", default="LLVIP_000323")
    ap.add_argument("--pad", type=int, default=0)
    ap.add_argument("--boxes", default="", help="裁切所用的框下标，逗号分隔")
    ap.add_argument("--alpha-pow", type=float, default=0.8)
    ap.add_argument("--out", default=os.path.join(RES, "geo_attention_full"))
    args = ap.parse_args()
    out_base = args.out if os.path.isabs(args.out) else os.path.join(REPO, args.out)
    os.makedirs(os.path.dirname(out_base), exist_ok=True)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    from PIL import Image

    matplotlib.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Liberation Serif", "Nimbus Roman", "DejaVu Serif"],
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.unicode_minus": False,
    })

    sid = args.id
    specs = [(c, f.format(sid=sid)) for c, f in SPECS]
    fn, W, H, boxes = meta(sid)
    rgb = np.clip(np.asarray(Image.open(os.path.join(VIS, fn)).convert("RGB"), np.float32) / 255.0, 0, 1) ** 0.85

    maps = []
    for _, f in specs:
        d = np.load(os.path.join(RES, f))
        g = d["grid"]
        h, w = int(g[0]), int(g[1])
        P = d["p"].astype(np.float32)
        xs = (np.arange(w) + 0.5) / w * W
        ys = (np.arange(h) + 0.5) / h * H
        fg = np.zeros((h, w), bool)
        for x1, y1, x2, y2 in boxes:
            fg |= ((ys[:, None] >= y1) & (ys[:, None] < y2)) & \
                  ((xs[None, :] >= x1) & (xs[None, :] < x2))
        acc = P[fg.reshape(-1)]
        acc = acc.mean(-1) if acc.ndim == 3 else acc
        v = acc.sum(0) / max(1, acc.shape[0])
        m = np.asarray(Image.fromarray(v.reshape(h, w).astype(np.float32))
                       .resize((W, H), Image.BICUBIC), np.float32)
        maps.append(np.clip(m, 0, None))
    vmax = max(x.max() for x in maps) or 1.0

    sel = boxes
    if args.boxes:
        sel = [boxes[int(i)] for i in args.boxes.split(",")]
    if args.pad > 0:
        x0 = max(0, min(b[0] for b in sel) - args.pad)
        y0 = max(0, min(b[1] for b in sel) - args.pad)
        x1 = min(W, max(b[2] for b in sel) + args.pad)
        y1 = min(H, max(b[3] for b in sel) + args.pad)
    else:
        x0, y0, x1, y1 = 0, 0, W, H
    aspect = (x1 - x0) / max(1, (y1 - y0))

    pw = 1.72
    ph = pw / aspect
    fig, axes = plt.subplots(1, 4, figsize=(4 * pw + 0.12, ph + 0.42), dpi=300)
    for ax, (cap, _), m in zip(axes, specs, maps):
        ax.imshow(rgb)
        n = np.clip(m / vmax, 0, 1)
        rgba = np.zeros((H, W, 4), np.float32)
        rgba[..., :3] = CYAN
        rgba[..., 3] = np.clip(n, 0, 1) ** args.alpha_pow * 0.9
        ax.imshow(rgba)
        for x1b, y1b, x2b, y2b in boxes:
            ax.add_patch(Rectangle((x1b, y1b), x2b - x1b, y2b - y1b, fill=False,
                                   ec="#ffffff", lw=0.6, ls="--"))
        ax.set_xlim(x0, x1)
        ax.set_ylim(y1, y0)
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_xlabel(cap, fontsize=8.0, labelpad=2.5)

    fig.subplots_adjust(left=0.004, right=0.996, top=0.995, bottom=0.115, wspace=0.03)
    fig.savefig(out_base + ".pdf", bbox_inches="tight", pad_inches=0.01)
    fig.savefig(out_base + ".png", dpi=600, bbox_inches="tight", pad_inches=0.01)
    print("saved", out_base + ".pdf")


if __name__ == "__main__":
    main()
