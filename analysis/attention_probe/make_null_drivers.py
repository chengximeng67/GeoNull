#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# 数据: RGBTREC_ROOT=<含 Visible/ Thermal/ 的数据根> (DET_JSONL 可覆盖测试标注)
# 权重: 捕获脚本均需 --ckpt <checkpoint 目录>
"""Null 门控的两个驱动因素：层内随可见光强度、出口随检索置信度（180 样本）。

hexbin 密度 + 分箱均值；右图纵轴按数据自动缩放，不标 ρ。
"""
import glob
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
FULL = os.path.join(PROBE, "screen/full")
TOP1 = os.path.join(PROBE, "screen/top1")
OUT = os.path.join(PROBE, "results/figs/null_stats")
def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    matplotlib.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Liberation Serif", "Nimbus Roman", "DejaVu Serif"],
        "pdf.fonttype": 42, "ps.fonttype": 42, "axes.unicode_minus": False,
        "font.size": 8.5, "axes.titlesize": 9.5, "axes.labelsize": 8.5,
        "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    })
    meta = {}
    for line in open(DET):
        d = json.loads(line)
        meta[os.path.splitext(d.get("filename", ""))[0]] = d

    def lum(sid, wh):
        W, H = int(wh[0]), int(wh[1])
        h, w = H // 14, W // 14
        im = Image.open(os.path.join(VIS, meta[sid]["filename"])).convert("L").resize((w, h), Image.BILINEAR)
        return np.asarray(im, np.float32).reshape(-1)

    G1, X1 = [], []
    for p in glob.glob(os.path.join(FULL, "v31full_*.npz")):
        d = np.load(p, allow_pickle=True)
        sid = str(d["id"])
        if sid not in meta or "L16|G" not in d.files:
            continue
        g = d["L16|G"].astype("float32")
        l = lum(sid, d["wh"])
        if len(l) == len(g):
            G1.append(g); X1.append(l)
    G1 = np.concatenate(G1); X1 = np.concatenate(X1)

    G2, X2 = [], []
    for p in glob.glob(os.path.join(TOP1, "*.npz")):
        d = np.load(p, allow_pickle=True)
        G2.append(d["G"].astype("float32")); X2.append(d["top1m"].astype("float32"))
    G2 = np.concatenate(G2); X2 = np.concatenate(X2)

    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.8), dpi=300)
    specs = [(axes[0], X1, G1, "RGB luminance", "(a) Intra-encoder L16", (0, 255), (0, 1)),
             (axes[1], X2, G2, "top-1 attention mass", "(b) Encoder-exit B2",
              (0, float(np.percentile(X2, 99.5))), (max(0.0, float(G2.min()) - 0.04), 1.02))]
    for ax, X, G, xl, title, xr, yr in specs:
        hb = ax.hexbin(X, G, gridsize=50, bins="log", cmap="viridis", mincnt=1,
                       extent=(xr[0], xr[1], yr[0], yr[1]))
        bins = np.linspace(xr[0], xr[1], 21)
        idx = np.digitize(X, bins) - 1
        mx, my = [], []
        for b in range(20):
            sel = idx == b
            if sel.sum() > 100:
                mx.append(X[sel].mean()); my.append(G[sel].mean())
        ax.plot(mx, my, "o-", color="#e8590c", ms=3, lw=1.2)
        ax.set_xlim(*xr); ax.set_ylim(*yr)
        ax.set_xlabel(xl); ax.set_ylabel("injection weight $G$"); ax.set_title(title)
        cb = fig.colorbar(hb, ax=ax, pad=0.02)
        cb.set_label("patches", fontsize=7.5)
        cb.ax.tick_params(labelsize=7)
    fig.tight_layout()
    out = os.path.join(OUT, "null_stat5_drivers")
    fig.savefig(out + ".pdf"); fig.savefig(out + ".png", dpi=600)
    print("saved", out + ".pdf")


if __name__ == "__main__":
    main()
