#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# 数据: RGBTREC_ROOT=<含 Visible/ Thermal/ 的数据根> (DET_JSONL 可覆盖测试标注)
# 权重: 捕获脚本均需 --ckpt <checkpoint 目录>
"""Null 算子的五个统计图（180 样本）。

1 注入预算拆分  2 注入强度 ECDF  3 G-增量关系  4 层×样本热图  5 G-亮度关系
输出到 results/figs/null_stats/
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
OUT = os.path.join(PROBE, "results/figs/null_stats")
INTRA_L = 16
EXIT_B = 2


def setup():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    matplotlib.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Liberation Serif", "Nimbus Roman", "DejaVu Serif"],
        "pdf.fonttype": 42, "ps.fonttype": 42, "axes.unicode_minus": False,
        "font.size": 8.5, "axes.titlesize": 9.5, "axes.labelsize": 8.5,
        "legend.fontsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    })
    return plt


def load():
    meta = {}
    for line in open(DET):
        d = json.loads(line)
        meta[os.path.splitext(d.get("filename", ""))[0]] = d
    intra, exit_ = [], []
    for p in sorted(glob.glob(os.path.join(FULL, "v31full_*.npz"))):
        d = np.load(p, allow_pickle=True)
        sid = str(d["id"])
        row = {"id": sid, "src": sid.split("_")[0], "wh": d["wh"], "gt": d["gt"],
               "G": {L: d[f"L{L}|G"].astype("float32") for L in range(27) if f"L{L}|G" in d.files},
               "D": {L: d[f"L{L}|delta"].astype("float32") for L in range(27) if f"L{L}|delta" in d.files}}
        intra.append(row)
    for p in sorted(glob.glob(os.path.join(FULL, "projgv_*.npz"))):
        d = np.load(p, allow_pickle=True)
        sid = str(d["id"])
        row = {"id": sid, "src": sid.split("_")[0], "wh": d["wh"], "gt": d["gt"],
               "G": {b: d[f"B{b}|G"].astype("float32").mean(1) for b in range(3) if f"B{b}|G" in d.files},
               "D": {b: d[f"B{b}|delta"].astype("float32") for b in range(3) if f"B{b}|delta" in d.files}}
        exit_.append(row)
    return meta, intra, exit_


def luminance(meta, sid, wh):
    from PIL import Image
    W, H = int(wh[0]), int(wh[1])
    h, w = H // 14, W // 14
    im = Image.open(os.path.join(VIS, meta[sid]["filename"])).convert("L").resize((w, h), Image.BILINEAR)
    return np.asarray(im, np.float32).reshape(-1)


def f1_budget(plt, intra, exit_):
    gv = np.concatenate([r["G"][INTRA_L] for r in intra if INTRA_L in r["G"]])
    ge = np.concatenate([r["G"][EXIT_B] for r in exit_ if EXIT_B in r["G"]])
    vals = [(1.0, "no Null\n(intra)"), (1.0, "no Null\n(exit)"),
            (float(gv.mean()), "Null\n(intra)"), (float(ge.mean()), "Null\n(exit)")]
    fig, ax = plt.subplots(figsize=(3.4, 2.4), dpi=300)
    xs = np.arange(4)
    real = [v[0] for v in vals]
    null = [1 - v[0] for v in vals]
    ax.bar(xs, real, color="#e8590c", width=0.62, label="thermal keys")
    ax.bar(xs, null, bottom=real, color="#4c6ef5", width=0.62, label="null token")
    for x, v in zip(xs, real):
        ax.text(x, v + 0.02, f"{v*100:.0f}%", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(xs)
    ax.set_xticklabels([v[1] for v in vals], fontsize=7.5)
    ax.set_ylim(0, 1.12); ax.set_ylabel("attention budget")
    ax.legend(frameon=False, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.14))
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "null_stat1_budget.pdf")); fig.savefig(os.path.join(OUT, "null_stat1_budget.png"), dpi=600)
    plt.close(fig)


def f2_ecdf(plt, intra, exit_):
    gv = np.concatenate([r["G"][INTRA_L] for r in intra if INTRA_L in r["G"]])
    ge = np.concatenate([r["G"][EXIT_B] for r in exit_ if EXIT_B in r["G"]])
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.5), dpi=300, sharey=True)
    for ax, g, t in [(axes[0], gv, "Intra-encoder"), (axes[1], ge, "Encoder-exit")]:
        x = np.sort(g); y = np.arange(1, len(x) + 1) / len(x)
        ax.step(x, y, where="post", color="#e8590c", lw=1.8, label="+ Null")
        ax.axvline(1.0, color="#1971c2", lw=1.8, label="no Null ($G\\equiv1$)")
        ax.set_xlim(0, 1.02); ax.set_ylim(0, 1.02)
        ax.set_xlabel("injection weight $G$"); ax.set_title(t)
        frac = float((g < 0.9).mean())
        ax.text(0.03, 0.92, f"$G<0.9$: {frac*100:.0f}%", fontsize=8, transform=ax.transAxes)
    axes[0].set_ylabel("fraction of patches")
    axes[0].legend(frameon=False, loc="upper left", bbox_to_anchor=(0.02, 0.80))
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "null_stat2_ecdf.pdf")); fig.savefig(os.path.join(OUT, "null_stat2_ecdf.png"), dpi=600)
    plt.close(fig)


def f3_gdelta(plt, intra, exit_):
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.7), dpi=300, sharey=False)
    for ax, rows, key, t in [(axes[0], intra, INTRA_L, "Intra-encoder L16"),
                             (axes[1], exit_, EXIT_B, "Encoder-exit B2")]:
        G = np.concatenate([r["G"][key] for r in rows if key in r["G"]])
        D = np.concatenate([r["D"][key] for r in rows if key in r["D"]])
        n = min(len(G), len(D))
        hb = ax.hexbin(G[:n], D[:n], gridsize=45, bins="log", cmap="viridis", mincnt=1)
        # 分箱均值
        bins = np.linspace(0, 1, 21); idx = np.digitize(G[:n], bins) - 1
        mx, my = [], []
        for b in range(20):
            sel = idx == b
            if sel.sum() > 50:
                mx.append(G[:n][sel].mean()); my.append(D[:n][sel].mean())
        ax.plot(mx, my, "o-", color="#e8590c", ms=3, lw=1.2)
        ax.set_xlabel("injection weight $G$"); ax.set_ylabel("block output $\\|\\Delta x\\|$")
        ax.set_title(t)
        fig.colorbar(hb, ax=ax, pad=0.02, label="patches")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "null_stat3_gdelta.pdf")); fig.savefig(os.path.join(OUT, "null_stat3_gdelta.png"), dpi=600)
    plt.close(fig)


def f4_layer_sample(plt, intra, exit_):
    rows = [r for r in intra if all(L in r["G"] for L in range(27))]
    M = 1.0 - np.array([r["G"][L].mean() for r in rows for L in range(27)]).reshape(len(rows), 27)
    order = np.argsort(M.mean(1))
    M = M[order]
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.9), dpi=300,
                             gridspec_kw={"width_ratios": [6, 1.2]})
    im = axes[0].imshow(M, aspect="auto", cmap="viridis", vmin=0.0, vmax=1.0,
                        interpolation="nearest")
    axes[0].set_xlabel("layer index (0-based)"); axes[0].set_ylabel("sample (sorted)")
    axes[0].set_title("Intra-encoder: mean null-token weight")
    fig.colorbar(im, ax=axes[0], pad=0.015, label="$\\alpha_{\\mathrm{null}}$")
    rowe = [r for r in exit_ if all(b in r["G"] for b in range(3))]
    Me = 1.0 - np.array([r["G"][b].mean() for r in rowe for b in range(3)]).reshape(len(rowe), 3)
    Me = Me[np.argsort(Me.mean(1))]
    im2 = axes[1].imshow(Me, aspect="auto", cmap="viridis", vmin=0.0, vmax=1.0, interpolation="nearest")
    axes[1].set_xticks([0, 1, 2]); axes[1].set_xticklabels(["B0", "B1", "B2"])
    axes[1].set_yticks([]); axes[1].set_title("Exit blocks")
    fig.colorbar(im2, ax=axes[1], pad=0.05, label="$\\alpha_{\\mathrm{null}}$")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "null_stat4_layer_sample.pdf")); fig.savefig(os.path.join(OUT, "null_stat4_layer_sample.png"), dpi=600)
    plt.close(fig)


def f5_glum(plt, meta, intra, exit_):
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.7), dpi=300)
    for ax, rows, key, t in [(axes[0], intra, INTRA_L, "Intra-encoder L16"),
                             (axes[1], exit_, EXIT_B, "Encoder-exit B2")]:
        G, Lm = [], []
        for r in rows:
            if key not in r["G"] or r["id"] not in meta:
                continue
            lum = luminance(meta, r["id"], r["wh"])
            if len(lum) != len(r["G"][key]):
                continue
            G.append(r["G"][key]); Lm.append(lum)
        G = np.concatenate(G); Lm = np.concatenate(Lm)
        hb = ax.hexbin(Lm, G, gridsize=45, bins="log", cmap="viridis", mincnt=1)
        bins = np.linspace(0, 255, 21); idx = np.digitize(Lm, bins) - 1
        mx, my = [], []
        for b in range(20):
            sel = idx == b
            if sel.sum() > 50:
                mx.append(Lm[sel].mean()); my.append(G[sel].mean())
        ax.plot(mx, my, "o-", color="#e8590c", ms=3, lw=1.2)
        ax.set_xlabel("RGB luminance"); ax.set_ylabel("injection weight $G$"); ax.set_title(t)
        fig.colorbar(hb, ax=ax, pad=0.02, label="patches")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "null_stat5_glum.pdf")); fig.savefig(os.path.join(OUT, "null_stat5_glum.png"), dpi=600)
    plt.close(fig)


def main():
    os.makedirs(OUT, exist_ok=True)
    plt = setup()
    meta, intra, exit_ = load()
    print("intra samples", len(intra), "exit samples", len(exit_))
    f1_budget(plt, intra, exit_)
    f2_ecdf(plt, intra, exit_)
    f3_gdelta(plt, intra, exit_)
    f4_layer_sample(plt, intra, exit_)
    f5_glum(plt, meta, intra, exit_)
    print("done →", OUT)


if __name__ == "__main__":
    main()
