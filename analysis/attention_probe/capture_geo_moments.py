#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# 数据: RGBTREC_ROOT=<含 Visible/ Thermal/ 的数据根> (DET_JSONL 可覆盖测试标注)
# 权重: 捕获脚本均需 --ckpt <checkpoint 目录>
"""逐 query 注意力二阶矩：沿极线切向/法向的标准差（指定层/块，180 样本）。"""
import argparse
import json
import math
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
PROBE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
# 数据根: RGBTREC_ROOT 指向含 Visible/ Thermal/ 的目录; 测试标注默认取本仓发布件
DATA = os.environ.get("RGBTREC_ROOT", os.path.join(REPO, "data", "RGB-T-REC", "All"))
_DET_DEFAULT = os.path.join(REPO, "locany_recipe", "det_test.jsonl")
DET = os.environ.get("DET_JSONL", _DET_DEFAULT)
DET_JSONL = DET
VIS = VISIBLE_DIR = os.path.join(DATA, "Visible")
TIR = THERMAL_DIR = os.path.join(DATA, "Thermal")
sys.path.insert(0, os.path.join(REPO, "evaluation"))
SOURCES = ["LLVIP", "VTUAV", "KAIST", "FLIR", "M3FD", "MFAD"]

ST = {"kind": None, "idx": None, "ang": None, "grid": None}
CAP = {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--layer", type=int, default=13)
    ap.add_argument("--block", type=int, default=1)
    ap.add_argument("--per-source", type=int, default=30)
    ap.add_argument("--out-dir",
                    default=os.path.join(PROBE, "screen/moments"))
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)

    from PIL import Image
    from locany_eval_worker_rgbt import LocateAnythingRGBTWorker

    per = {s: [] for s in SOURCES}
    for line in open(DET):
        d = json.loads(line)
        fn = d.get("filename")
        if not fn:
            continue
        s = fn.split("_")[0]
        if s in per and len(per[s]) < a.per_source:
            per[s].append({"fn": fn, "W": d["width"], "H": d["height"],
                           "boxes": [o["bbox"] for o in d.get("objects", []) if o.get("bbox")]})
    meta = [it for s in SOURCES for it in per[s]]

    w_ = LocateAnythingRGBTWorker(a.ckpt, device="cuda", generation_mode="hybrid")
    m = w_.model
    sa = pf = None
    for n, mm in m.named_modules():
        if n.endswith(".spatial_aligns"):
            sa = mm
        if n.endswith("projection_fusion"):
            pf = mm
    if sa is not None:
        mods = list(sa)
        for i, mm in enumerate(mods):
            def pre(mod, args_, kw, _i=i):
                ST["kind"], ST["idx"] = "vit", _i
                src = kw.get("x_src", args_[0] if args_ else None)
                tgt = kw.get("x_tgt", args_[1] if len(args_) > 1 else None)
                ST["grid"] = kw.get("grid_hws_q")
                try:
                    ctx = torch.cat([src.float().mean(0, keepdim=True),
                                     tgt.float().mean(0, keepdim=True)], -1)
                    ctx = ctx.to(mod.mlp_v_global[0].weight.dtype)
                    vg = F.normalize(mod.mlp_v_global(ctx).float(), dim=-1)[0]
                    ST["ang"] = float(math.atan2(float(vg[1]), float(vg[0])))
                except Exception:
                    ST["ang"] = None
            mm.register_forward_pre_hook(pre, with_kwargs=True)
        win = 192
    else:
        mods = [b.attn for b in pf.blocks]
        for i, mm in enumerate(mods):
            def pre(mod, args_, kw, _i=i):
                ST["kind"], ST["idx"] = "proj", _i
                src, tgt = kw.get("geo_src"), kw.get("geo_tgt")
                if src is None and len(args_) > 8:
                    src = args_[8]
                if tgt is None and len(args_) > 9:
                    tgt = args_[9]
                g = kw.get("grid_hws_q")
                if g is None and len(args_) > 4:
                    g = args_[4]
                ST["grid"] = g
                try:
                    ctx = torch.cat([src.float().mean(0, keepdim=True),
                                     tgt.float().mean(0, keepdim=True)], -1)
                    ctx = ctx.to(mod.geo.mlp_v_global[0].weight.dtype)
                    vg = F.normalize(mod.geo.mlp_v_global(ctx).float(), dim=-1)[0]
                    ST["ang"] = float(math.atan2(float(vg[1]), float(vg[0])))
                except Exception:
                    ST["ang"] = None
            mm.register_forward_pre_hook(pre, with_kwargs=True)
        win = 160

    mod = sys.modules[type(mods[0]).__module__]
    orig = mod.flash_attn_varlen_func

    def wrapped(q, k, v, cu_seqlens_q=None, cu_seqlens_k=None, max_seqlen_q=None,
                max_seqlen_k=None, dropout_p=0.0, softmax_scale=None, causal=False, **kw):
        try:
            i = ST["idx"]
            want = (win == 192 and i == a.layer) or (win == 160 and i == a.block)
            if want and q.dim() == 3 and q.shape[-1] == win and ST["ang"] is not None:
                g = ST["grid"]
                if g is not None:
                    gg = g.detach().cpu().numpy().reshape(-1) if torch.is_tensor(g) else np.asarray(g).reshape(-1)
                    h, ww = int(gg[0]), int(gg[1])
                    if h * ww == (k.shape[0] - (1 if k.shape[0] == q.shape[0] + 1 else 0)):
                        scale = softmax_scale or (1.0 / math.sqrt(144))
                        with torch.no_grad():
                            if win == 192:
                                lg = torch.einsum("nd,md->nm", q[:, 0].float(), k[:, 0].float()) * scale
                            else:
                                lg = torch.einsum("nhd,mhd->nmh", q.float(), k.float()) * scale
                            p = torch.softmax(lg, dim=1)
                            if p.ndim == 3:
                                p = p.mean(-1)
                            if k.shape[0] == q.shape[0] + 1:
                                p = p[:, :-1]
                            X = (torch.arange(ww, device=p.device, dtype=torch.float32)
                                 .repeat(h))
                            Y = (torch.arange(h, device=p.device, dtype=torch.float32)
                                 .repeat_interleave(ww))
                            mx = (p * X).sum(1); my = (p * Y).sum(1)
                            cxx = (p * X * X).sum(1) - mx * mx
                            cyy = (p * Y * Y).sum(1) - my * my
                            cxy = (p * X * Y).sum(1) - mx * my
                            th = ST["ang"]; vx, vy = math.cos(th), math.sin(th)
                            var_t = vx * vx * cxx + 2 * vx * vy * cxy + vy * vy * cyy
                            var_n = vy * vy * cxx - 2 * vx * vy * cxy + vx * vx * cyy
                            CAP["st"] = torch.sqrt(var_t.clamp_min(0)).half().cpu().numpy()
                            CAP["sn"] = torch.sqrt(var_n.clamp_min(0)).half().cpu().numpy()
                            CAP["nq"] = q.shape[0]
                            CAP["ang"] = ST["ang"]
        except Exception as exc:  # noqa: BLE001
            CAP["err"] = f"{type(exc).__name__}: {exc}"
        return orig(q=q, k=k, v=v, cu_seqlens_q=cu_seqlens_q, cu_seqlens_k=cu_seqlens_k,
                    max_seqlen_q=max_seqlen_q, max_seqlen_k=max_seqlen_k,
                    dropout_p=dropout_p, softmax_scale=softmax_scale, causal=causal, **kw)

    mod.flash_attn_varlen_func = wrapped
    try:
        for it in meta:
            sid = os.path.splitext(it["fn"])[0]
            CAP.clear()
            try:
                w_.generate(Image.open(os.path.join(VIS, it["fn"])).convert("RGB"),
                            Image.open(os.path.join(TIR, it["fn"])).convert("RGB"),
                            ["person"], max_new_tokens=1)
            except Exception as exc:  # noqa: BLE001
                print(f"[warn] {sid}: {exc}", flush=True)
                continue
            if "st" not in CAP:
                print(f"[miss] {sid} {CAP.get('err','')}", flush=True)
                continue
            out = dict(CAP)
            out["gt"] = np.asarray(it["boxes"], dtype="float32")
            out["wh"] = np.asarray([it["W"], it["H"]], dtype="int32")
            out["id"] = np.asarray(sid)
            np.savez_compressed(os.path.join(a.out_dir, f"{a.tag}_{sid}.npz"), **out)
            print(f"[ok] {a.tag} {sid}", flush=True)
    finally:
        mod.flash_attn_varlen_func = orig


if __name__ == "__main__":
    main()
