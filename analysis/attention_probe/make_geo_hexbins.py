#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# 数据: RGBTREC_ROOT=<含 Visible/ Thermal/ 的数据根> (DET_JSONL 可覆盖测试标注)
# 权重: 捕获脚本均需 --ckpt <checkpoint 目录>
"""Geo 两张 hexbin 图（去掉 (patches) 单位；两轴统一一位小数）。

geo_offset : 匹配落点在（沿极线, 垂直极线）坐标下的密度
geo_spread : 注意力展布在（法向, 切向）坐标下的密度
"""
import glob
import math
import os

import numpy as np
import torch

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
PROBE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
# 数据根: RGBTREC_ROOT 指向含 Visible/ Thermal/ 的目录; 测试标注默认取本仓发布件
DATA = os.environ.get("RGBTREC_ROOT", os.path.join(REPO, "data", "RGB-T-REC", "All"))
_DET_DEFAULT = os.path.join(REPO, "locany_recipe", "det_test.jsonl")
DET = os.environ.get("DET_JSONL", _DET_DEFAULT)
DET_JSONL = DET
VIS = VISIBLE_DIR = os.path.join(DATA, "Visible")
TIR = THERMAL_DIR = os.path.join(DATA, "Thermal")
ALIGN = os.path.join(PROBE, "screen/align")
MOM = os.path.join(PROBE, "screen/moments")
OUT = os.path.join(PROBE, "results/figs/geo_stats")


def grid_of(wh, nq):
    W, H = int(wh[0]), int(wh[1])
    h, w = H // 14, W // 14
    if h * w != nq:
        for hh in range(1, nq + 1):
            if nq % hh == 0 and abs((nq // hh) / hh - W / H) < 0.15:
                return hh, nq // hh
    return h, w


def fg_mask(h, w, W, H, boxes):
    xs = np.arange(w) / w * W
    ys = np.arange(h) / h * H
    m = np.zeros((h, w), bool)
    for x1, y1, x2, y2 in boxes:
        m |= ((ys + H / h > y1) & (ys < y2))[:, None] & ((xs + W / w > x1) & (xs < x2))[None, :]
    return m.reshape(-1)


def load_vg(tag):
    out = {}
    for p in glob.glob(os.path.join(ALIGN, f"vg_{tag}_*.pt")):
        d = torch.load(p, map_location="cpu", weights_only=False)
        out[str(d["id"])] = d
    return out


def offsets(tag, key):
    vg = load_vg(tag)
    T, N = [], []
    for p in glob.glob(os.path.join(ALIGN, f"{tag}_*.npz")):
        d = np.load(p, allow_pickle=True)
        sid = str(d["id"])
        if key not in d.files or sid not in vg:
            continue
        k = "vg" + key.split("|")[0][1:]
        if k not in vg[sid]:
            continue
        nq = int(d["nq"])
        h, w = grid_of(d["wh"], nq)
        W, H = int(d["wh"][0]), int(d["wh"][1])
        fg = fg_mask(h, w, W, H, d["gt"])
        t = np.asarray(d[key])
        if t.ndim == 1:
            t = t[:, None]
        qr, qc = np.divmod(np.arange(nq), w)
        rr, cc = np.divmod(t, w)
        dx = (cc - qc[:, None]).astype("float32")
        dy = (rr - qr[:, None]).astype("float32")
        th = float(vg[sid][k])
        vx, vy = math.cos(th), math.sin(th)
        dt = dx * vx + dy * vy
        dn = -dx * vy + dy * vx
        if dt.ndim == 2:
            dt = dt.mean(1); dn = dn.mean(1)
        T.append(dt[fg]); N.append(dn[fg])
    return np.concatenate(T), np.concatenate(N)


def spread(tag):
    SN, ST = [], []
    for p in glob.glob(os.path.join(MOM, f"{tag}_*.npz")):
        d = np.load(p, allow_pickle=True)
        nq = int(d["nq"])
        h, w = grid_of(d["wh"], nq)
        W, H = int(d["wh"][0]), int(d["wh"][1])
        fg = fg_mask(h, w, W, H, d["gt"])
        SN.append(d["sn"].astype("float32")[fg])
        ST.append(d["st"].astype("float32")[fg])
    return np.concatenate(SN), np.concatenate(ST)


SPECS = [("cross_geo", "cross_plain", 13, "Intra-encoder L13"),
         ("proj_g", "proj_plain", 1, "Encoder-exit B1")]


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FormatStrFormatter

    matplotlib.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Liberation Serif", "Nimbus Roman", "DejaVu Serif"],
        "pdf.fonttype": 42, "ps.fonttype": 42, "axes.unicode_minus": False,
        "font.size": 8.5, "axes.titlesize": 9.5, "axes.labelsize": 8.5,
        "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    })

    # ---------- Geo 落点：offset 空间 ----------
    fig, axes = plt.subplots(2, 2, figsize=(6.8, 5.4), dpi=300)
    for r, (tg, tp, idx, title) in enumerate(SPECS):
        key = f"L{idx}|top1" if tg.startswith("cross") else f"B{idx}|top1"
        for c, (tag, lab) in enumerate([(tg, "+ Geo"), (tp, "no Geo")]):
            ax = axes[r, c]
            T, N = offsets(tag, key)
            hb = ax.hexbin(T, N, gridsize=45, bins="log", cmap="viridis", mincnt=1,
                           extent=(-15, 15, -15, 15))
            ax.axhline(0, color="#e8590c", ls="--", lw=1.0)
            ax.axvline(0, color="0.6", lw=0.6)
            ax.set_xlim(-15, 15); ax.set_ylim(-15, 15); ax.set_aspect("equal")
            ax.set_title(f"{title} · {lab}", fontsize=9)
            ax.set_xlabel("offset along epipolar")
            ax.set_ylabel("normal offset")
            ax.xaxis.set_major_formatter(FormatStrFormatter("%.1f"))
            ax.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
            cb = fig.colorbar(hb, ax=ax, pad=0.02)
            cb.ax.tick_params(labelsize=6)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "geo_offset_band.pdf"))
    fig.savefig(os.path.join(OUT, "geo_offset_band.png"), dpi=600)
    plt.close(fig)

    # ---------- 注意力展布：sigma_n vs sigma_t ----------
    fig, axes = plt.subplots(2, 2, figsize=(6.6, 5.4), dpi=300)
    for r, (tg, tp, idx, title) in enumerate(SPECS):
        for c, (tag, lab) in enumerate([(tg, "+ Geo"), (tp, "no Geo")]):
            ax = axes[r, c]
            sn, st = spread(tag)
            hb = ax.hexbin(sn, st, gridsize=45, bins="log", cmap="viridis", mincnt=1,
                           extent=(0, 13, 0, 13))
            ax.plot([0, 13], [0, 13], ls="--", color="0.35", lw=1)
            ax.set_xlim(0, 13); ax.set_ylim(0, 13); ax.set_aspect("equal")
            ax.set_title(f"{title} · {lab}", fontsize=9)
            ax.set_xlabel("normal spread")
            ax.set_ylabel("tangential spread")
            ax.xaxis.set_major_formatter(FormatStrFormatter("%.1f"))
            ax.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
            cb = fig.colorbar(hb, ax=ax, pad=0.02)
            cb.ax.tick_params(labelsize=6)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "geo_B_hexbin.pdf"))
    fig.savefig(os.path.join(OUT, "geo_B_hexbin.png"), dpi=600)
    plt.close(fig)
    print("saved geo_offset_band / geo_B_hexbin")


if __name__ == "__main__":
    main()
