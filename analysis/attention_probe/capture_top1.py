#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# 数据: RGBTREC_ROOT=<含 Visible/ Thermal/ 的数据根> (DET_JSONL 可覆盖测试标注)
# 权重: 捕获脚本均需 --ckpt <checkpoint 目录>
"""出口 block 2：逐 query 记录 G、top-1 键位置、top-1 质量、归一化熵（180 样本）。"""
import argparse
import json
import math
import os
import sys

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
sys.path.insert(0, os.path.join(REPO, "evaluation"))
SOURCES = ["LLVIP", "VTUAV", "KAIST", "FLIR", "M3FD", "MFAD"]
BLK = {"i": None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--block", type=int, default=2)
    ap.add_argument("--per-source", type=int, default=30)
    ap.add_argument("--out-dir",
                    default=os.path.join(PROBE, "screen/top1"))
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    from PIL import Image
    from locany_eval_worker_rgbt import LocateAnythingRGBTWorker

    per = {s: [] for s in SOURCES}
    for line in open(DET):
        d = json.loads(line)
        fn = d.get("filename")
        if not fn:
            continue
        src = fn.split("_")[0]
        if src in per and len(per[src]) < args.per_source:
            per[src].append({"fn": fn, "W": d["width"], "H": d["height"],
                             "boxes": [o["bbox"] for o in d.get("objects", []) if o.get("bbox")]})
    meta = [it for s in SOURCES for it in per[s]]

    worker = LocateAnythingRGBTWorker(args.ckpt, device="cuda", generation_mode="hybrid")
    model = worker.model
    pf = None
    for name, m in model.named_modules():
        if name.endswith("projection_fusion"):
            pf = m
    if pf is None:
        raise SystemExit("无 projection_fusion")
    for i, b in enumerate(pf.blocks):
        def pre(mod, a, kw, _i=i):
            BLK["i"] = _i
        b.attn.register_forward_pre_hook(pre, with_kwargs=True)

    mod = sys.modules[type(pf.blocks[0].attn).__module__]
    orig = mod.flash_attn_varlen_func
    CAP = {}

    def wrapped(q, k, v, cu_seqlens_q=None, cu_seqlens_k=None, max_seqlen_q=None,
                max_seqlen_k=None, dropout_p=0.0, softmax_scale=None, causal=False, **kw):
        try:
            i = BLK["i"]
            if i == args.block and q.dim() == 3 and q.shape[-1] == 160 and q.shape[1] == 8:
                scale = softmax_scale or (1.0 / math.sqrt(144))
                with torch.no_grad():
                    lg = torch.einsum("nhd,mhd->nmh", q.float(), k.float()) * scale
                    p = torch.softmax(lg, dim=1)
                    vac = bool(k.shape[0] == q.shape[0] + 1)
                    pr = p[:, :-1, :] if vac else p
                    CAP["G"] = (1.0 - p[:, -1, :]).mean(1).half().cpu().numpy() if vac else \
                        torch.ones(pr.shape[0], device=pr.device).half().cpu().numpy()
                    CAP["top1"] = pr.argmax(1).to(torch.int32).cpu().numpy()      # [Nq, H]
                    CAP["top1m"] = pr.max(1).values.mean(1).half().cpu().numpy()
                    ent = -(pr * torch.log(pr.clamp_min(1e-9))).sum(1) / math.log(pr.shape[1])
                    CAP["ent"] = ent.mean(1).half().cpu().numpy()
                    CAP["nq"] = q.shape[0]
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
                worker.generate(Image.open(os.path.join(VIS, it["fn"])).convert("RGB"),
                                Image.open(os.path.join(TIR, it["fn"])).convert("RGB"),
                                ["person"], max_new_tokens=1)
            except Exception as exc:  # noqa: BLE001
                print(f"[warn] {sid}: {exc}", flush=True)
                continue
            if "nq" not in CAP:
                print(f"[miss] {sid} {CAP.get('err','')}", flush=True)
                continue
            out = dict(CAP)
            out["gt"] = np.asarray(it["boxes"], dtype="float32")
            out["wh"] = np.asarray([it["W"], it["H"]], dtype="int32")
            out["id"] = np.asarray(sid)
            np.savez_compressed(os.path.join(args.out_dir, f"{args.tag}_{sid}.npz"), **out)
            print(f"[ok] {args.tag} {sid}", flush=True)
    finally:
        mod.flash_attn_varlen_func = orig


if __name__ == "__main__":
    main()
