#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# 数据: RGBTREC_ROOT=<含 Visible/ Thermal/ 的数据根> (DET_JSONL 可覆盖测试标注)
# 权重: 捕获脚本均需 --ckpt <checkpoint 目录>
"""捕获出口块 1 的完整注意力行，供注意力热图使用。

对每个样本做一次真实前向（max_new_tokens=1），在 flash_attn_varlen_func 里
重算 softmax 概率并保存 [Nq, Nk, H]（最后一条键为空态），float16。
只读，不改权重与仓库代码。
"""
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

STATE = {"blk": None, "grid": None}
CAP = {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--ids", required=True,
                    help="逗号分隔的样本 id，如 LLVIP_000030,M3FD_000005")
    ap.add_argument("--block", type=int, default=1)
    ap.add_argument("--tag", default="", help="权重标签，用于区分文件名，如 proj_gv / proj_v")
    ap.add_argument("--out-dir",
                    default=os.path.join(PROBE, "results"))
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    from PIL import Image
    from locany_eval_worker_rgbt import LocateAnythingRGBTWorker

    want = [s.strip() for s in args.ids.split(",") if s.strip()]

    meta = {}
    for line in open(DET_JSONL):
        d = json.loads(line)
        fn = d.get("filename")
        if not fn:
            continue
        sid = os.path.splitext(fn)[0]
        if sid in want and sid not in meta:
            boxes = [o["bbox"] for o in d.get("objects", []) if o.get("bbox")]
            meta[sid] = {"fn": fn, "W": d["width"], "H": d["height"], "boxes": boxes}

    worker = LocateAnythingRGBTWorker(args.ckpt, device="cuda", generation_mode="hybrid")
    model = worker.model
    pf = None
    for name, m in model.named_modules():
        if name.endswith("projection_fusion"):
            pf = m
            break
    if pf is None:
        raise RuntimeError("未找到 projection_fusion")
    print(f"blocks={len(pf.blocks)} target={args.block}", flush=True)

    mod = sys.modules[type(pf.blocks[0].attn).__module__]
    orig = getattr(mod, "flash_attn_varlen_func")

    for i, b in enumerate(pf.blocks):
        def pre(module, args_, kwargs, _i=i):
            STATE["blk"] = _i
            g = kwargs.get("grid_hws_q")
            if g is None:
                for a in args_:
                    if torch.is_tensor(a) and a.dim() == 2 and a.shape[-1] == 2 \
                            and a.shape[0] <= 8:
                        g = a
                        break
            STATE["grid"] = g
        b.attn.register_forward_pre_hook(pre, with_kwargs=True)

    def wrapped(q, k, v, cu_seqlens_q=None, cu_seqlens_k=None, max_seqlen_q=None,
                max_seqlen_k=None, dropout_p=0.0, softmax_scale=None, causal=False, **kw):
        try:
            if (STATE["blk"] == args.block and q.dim() == 3 and q.shape[-1] == 160
                    and q.shape[1] == 8 and k.shape[0] in (q.shape[0], q.shape[0] + 1)):
                scale = softmax_scale if softmax_scale is not None else 1.0 / math.sqrt(144)
                with torch.no_grad():
                    lg = torch.einsum("nhd,mhd->nmh", q.float(), k.float()) * scale
                    CAP["p"] = torch.softmax(lg, dim=1).half().cpu().numpy()
                    CAP["null"] = bool(k.shape[0] == q.shape[0] + 1)
                    CAP["grid"] = (STATE["grid"].detach().cpu().numpy().reshape(-1)
                                   if torch.is_tensor(STATE["grid"]) else None)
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
                print(f"[skip] {sid}: jsonl 中无记录", flush=True)
                continue
            vp = os.path.join(VISIBLE_DIR, it["fn"])
            tp = os.path.join(THERMAL_DIR, it["fn"])
            CAP.clear()
            try:
                worker.generate(Image.open(vp).convert("RGB"),
                                Image.open(tp).convert("RGB"), ["person"], max_new_tokens=1)
            except Exception as exc:  # noqa: BLE001
                print(f"[warn] {sid}: {exc}", flush=True)
                continue
            if "p" not in CAP:
                print(f"[warn] {sid}: 未捕获到注意力 {CAP.get('err', '')}", flush=True)
                continue
            pre = f"attn_{args.tag}_" if args.tag else "attn_"
            p_all = CAP["p"]
            has_null = CAP.get("null", True)
            p_real = p_all[:, :-1, :] if has_null else p_all
            p_null = p_all[:, -1, :] if has_null else np.zeros(p_all.shape[:1] + p_all.shape[2:],
                                                               dtype="float16")
            np.savez_compressed(
                os.path.join(args.out_dir, f"{pre}{sid}.npz"),
                p=p_real,                        # 真实键注意力
                p_null=p_null,                   # 逐查询 × 头的空态权重
                grid=CAP["grid"],
                gt=np.asarray(it["boxes"], dtype="float32"),
                wh=np.asarray([it["W"], it["H"]], dtype="int32"),
                block=np.asarray([args.block], dtype="int8"),
            )
            print(f"[ok] {sid}: p={CAP['p'].shape}", flush=True)
    finally:
        mod.flash_attn_varlen_func = orig


if __name__ == "__main__":
    main()
