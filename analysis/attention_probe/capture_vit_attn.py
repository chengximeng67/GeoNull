#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# 数据: RGBTREC_ROOT=<含 Visible/ Thermal/ 的数据根> (DET_JSONL 可覆盖测试标注)
# 权重: 捕获脚本均需 --ckpt <checkpoint 目录>
"""捕获 ViT 层内算子在指定层的完整交叉注意力（单头 tile=192）。"""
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
STATE = {"idx": None}
CAP = {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--layer", type=int, required=True)
    ap.add_argument("--ids", required=True)
    ap.add_argument("--out-dir",
                    default=os.path.join(PROBE, "results"))
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    want = [s.strip() for s in args.ids.split(",") if s.strip()]

    from PIL import Image
    from locany_eval_worker_rgbt import LocateAnythingRGBTWorker

    meta = {}
    for line in open(DET):
        d = json.loads(line)
        fn = d.get("filename", "")
        sid = os.path.splitext(fn)[0]
        if sid in want and sid not in meta:
            meta[sid] = {"fn": fn, "W": d["width"], "H": d["height"],
                         "boxes": [o["bbox"] for o in d.get("objects", []) if o.get("bbox")]}

    worker = LocateAnythingRGBTWorker(args.ckpt, device="cuda", generation_mode="hybrid")
    model = worker.model
    sa = None
    for name, m in model.named_modules():
        if name.endswith(".spatial_aligns"):
            sa = m
    if sa is None:
        raise SystemExit("该权重无 spatial_aligns")
    for i, m in enumerate(sa):
        def pre(mod, a, kw, _i=i):
            STATE["idx"] = _i
        m.register_forward_pre_hook(pre, with_kwargs=True)

    mod = sys.modules[type(sa[0]).__module__]
    orig = mod.flash_attn_varlen_func

    def wrapped(q, k, v, cu_seqlens_q=None, cu_seqlens_k=None, max_seqlen_q=None,
                max_seqlen_k=None, dropout_p=0.0, softmax_scale=None, causal=False, **kw):
        try:
            if (STATE["idx"] == args.layer and q.dim() == 3 and q.shape[-1] == 192
                    and q.shape[1] == 1):
                scale = softmax_scale or (1.0 / math.sqrt(144))
                with torch.no_grad():
                    lg = torch.einsum("nd,md->nm", q[:, 0].float(), k[:, 0].float()) * scale
                    CAP["p"] = torch.softmax(lg, dim=1).half().cpu().numpy()
                    CAP["nq"] = q.shape[0]
        except Exception as exc:  # noqa: BLE001
            CAP["err"] = f"{type(exc).__name__}: {exc}"
        return orig(q=q, k=k, v=v, cu_seqlens_q=cu_seqlens_q, cu_seqlens_k=cu_seqlens_k,
                    max_seqlen_q=max_seqlen_q, max_seqlen_k=max_seqlen_k,
                    dropout_p=dropout_p, softmax_scale=softmax_scale, causal=causal, **kw)

    mod.flash_attn_varlen_func = wrapped
    try:
        for sid in want:
            it = meta.get(sid)
            if it is None:
                print(f"[skip] {sid}", flush=True)
                continue
            CAP.clear()
            try:
                worker.generate(Image.open(os.path.join(VIS, it["fn"])).convert("RGB"),
                                Image.open(os.path.join(TIR, it["fn"])).convert("RGB"),
                                ["person"], max_new_tokens=1)
            except Exception as exc:  # noqa: BLE001
                print(f"[warn] {sid}: {exc}", flush=True)
                continue
            if "p" not in CAP:
                print(f"[warn] {sid}: 未捕获 {CAP.get('err','')}", flush=True)
                continue
            np.savez_compressed(
                os.path.join(args.out_dir, f"vattn_{args.tag}_{sid}.npz"),
                p=CAP["p"],
                grid=np.asarray([int(it["H"]) // 14, int(it["W"]) // 14]),
                gt=np.asarray(it["boxes"], dtype="float32"),
                wh=np.asarray([it["W"], it["H"]], dtype="int32"),
                layer=np.asarray([args.layer], dtype="int8"),
            )
            print(f"[ok] {sid} p={CAP['p'].shape}", flush=True)
    finally:
        mod.flash_attn_varlen_func = orig


if __name__ == "__main__":
    main()
