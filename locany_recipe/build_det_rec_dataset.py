#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""构建 RGB-T person-only det / rec 双任务 LocateAnything 标准训练集 (默认 1x + seed42 洗牌).

输入 (原始数据, 只读不改) —— person-only 版本 (去除 vehicle 标注与 RGBTDP 来源):
  det: $RGBTREC_ROOT/Jsonl_person_only/det_train.jsonl
       逐图检测标注: {"filename", "width", "height",
                      "objects": [{"category_name", "bbox"(像素 xyxy)}, ...]}
       仅含 person 单类别
  rec: $RGBTREC_ROOT/Jsonl_person_only/rec_train.jsonl
       逐实例 REC 记录: {"filename", "bbox"(像素 xyxy), "expression"}
       仅 person (LLVIP), 框与 det 逐值对齐

输出格式:
  det (每图一行):
    human: "<image-1>\\n<image-2>\\nLocate all the instances that matches the
            following description: [CATEGORIES]."
           [CATEGORIES] = 该图有效目标类别按全局固定序 (person-only 版本为
           单类 "person") 以 "</c>" 连接, 末尾加 "."
    gpt:   按标注文件顺序逐目标 "<ref>{类别}</ref><box><x1><y1><x2><y2></box>"
  rec (每实例一行):
    human: "<image-1>\\n<image-2>\\nLocate a single instance that matches the
            following description: [PHRASE]."
    gpt:   "<ref>[PHRASE]</ref><box><x1><y1><x2><y2></box>"

坐标约定 —— 0~1000 归一化 token 坐标 (与仓库既有约定一致):
  * 源标注 (det/rec 源 jsonl) 为各图自身宽高下的绝对像素:
      - det 在 672x364 图上 y 最大值恰为 364.0、x 恰为 672.0 (46832 框 0 越界);
      - rec 全部 8754 图为 560x448, bbox 最大 (559,447), 0 行越界;
    转换时按 to_token_coord = round(clamp(pixel,0,size)/size*1000) 映射为
    0~1000 token 坐标 (词汇表 <0>~<1000> 共 1001 个);
  * 与旧课程数据 rgbt_curriculum_dual_train.jsonl 同约定, 且与评测端
    evaluation/ 各 worker 的 x*w/1000 反解码严格互逆 —— 训练/评测闭环;
    * 亚像素小框 round 后 token 塌并 (tx2<=tx1) 直接丢弃, 防无效监督;
    * 像素级细条退化框 (w<2 或 h<2, 或 w<=2 且 h<=2) 同样丢弃, 与数据集
      clean 版 (removed_abnormal_boxes.jsonl) 判定口径一致。

图像与根目录:
  两任务图像均位于 RGB-T-REC/All (Visible/{name}, Thermal/{name});
  det 尺寸取源内 width/height 字段 (抽验与 PIL 一致), rec 用 PIL 读取。

输出 (repeat 倍 + seed 洗牌, 固化进文件; recipe 的 repeat_time 保持 1.0):
  locany_recipe/rgbt_det_train_1x_ss.jsonl          det 单独 (1x 洗牌, --single-stream 后缀 _ss)
  locany_recipe/rgbt_rec_train_1x_ss.jsonl          rec 单独
  locany_recipe/rgbt_det_rec_train_1x_ss.jsonl      det+rec 直接混合的完整训练集 (再洗牌)
  locany_recipe/rgbt_det_rec_1x_ss_recipe.json      单条目, 直接指向混合训练集

用法:
    python3 locany_recipe/build_det_rec_dataset.py               # 默认 1x / seed 42
    python3 locany_recipe/build_det_rec_dataset.py --repeat 2    # 2x 版本 (如需)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import time
from typing import Dict, List, Tuple

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# 数据根: 环境变量 RGBTREC_ROOT 优先, 默认 <repo>/data/RGB-T-REC/All
REC_ROOT = os.environ.get(
    "RGBTREC_ROOT",
    os.path.join(os.path.dirname(_SCRIPT_DIR), "data", "RGB-T-REC", "All"),
)
DET_SRC = os.path.join(REC_ROOT, "Jsonl_person_only", "det_train.jsonl")
REC_SRC = os.path.join(REC_ROOT, "Jsonl_person_only", "rec_train.jsonl")

# det 源全局类别 (category_id 升序), 决定描述词序
# person-only 版本: 数据集已不含 vehicle, 词表收敛为单类
CATEGORIES = ["person"]

DET_PROMPT_RE = re.compile(
    r"^<image-1>\n(?:<image-2>\n)?Locate all the instances that matches the "
    r"following description: .+\.$"
)
REC_PROMPT_RE = re.compile(
    r"^<image-1>\n(?:<image-2>\n)?Locate a single instance that matches the "
    r"following description: .+\.$"
)


def to_token_coord(value: float, size: int) -> int:
    """绝对像素 -> 0~1000 归一化 token 坐标 (与旧管线 to_token_coord 及评测端
    x·w/1000 反解码严格互逆; 词汇表 <0>~<1000> 共 1001 个)。"""
    value = max(0.0, min(float(size), value))
    return round(value / size * 1000)


def clamp_xyxy(x1, y1, x2, y2, w, h):
    """像素空间越界保护 + 退化判定; 返回归一化 token 坐标 (round 后可能塌并, 需复检)。"""
    x1 = max(0.0, min(float(w), x1)); y1 = max(0.0, min(float(h), y1))
    x2 = max(0.0, min(float(w), x2)); y2 = max(0.0, min(float(h), y2))
    if x2 <= x1 or y2 <= y1:
        return None
    pw, ph = x2 - x1, y2 - y1
    if pw < 2 or ph < 2 or (pw <= 2 and ph <= 2):   # 像素级细条/退化框, 与 clean 版同口径
        return None
    tx1, ty1 = to_token_coord(x1, w), to_token_coord(y1, h)
    tx2, ty2 = to_token_coord(x2, w), to_token_coord(y2, h)
    if tx2 <= tx1 or ty2 <= ty1:   # 亚像素小框 round 后塌并 → 丢弃, 防无效监督
        return None
    return tx1, ty1, tx2, ty2


def expand_shuffle(lines: List[str], repeat: int, seed: int) -> List[str]:
    order = list(range(len(lines))) * repeat
    random.Random(seed).shuffle(order)
    return [lines[i] for i in order]


def is_single_image_sample(filename: str, frac: float) -> bool:
    """单图混入的确定性选样: 按文件名 md5 哈希 (同文件在 det/rec 两路径中判定一致,
    且跨 run 跨洗牌稳定)。frac ∈ (0,1]。"""
    if frac <= 0:
        return False
    return (int(hashlib.md5(filename.encode("utf-8")).hexdigest(), 16) % 10000) \
        < int(frac * 10000)


def convert_det(src: str, single_stream: bool = False,
                single_image_frac: float = 0.0
                ) -> Tuple[List[str], Dict[str, Tuple[int, int]], Dict[str, int]]:
    stats = {"rows": 0, "skipped_empty": 0, "dropped_boxes": 0, "single_image": 0}
    sizes: Dict[str, Tuple[int, int]] = {}
    out: List[str] = []
    with open(src, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            stats["rows"] += 1
            w, h = int(r["width"]), int(r["height"])
            sizes[r["filename"]] = (w, h)
            parts, cats = [], []
            for o in r.get("objects", []):
                phrase = str(o["category_name"]).strip()
                bbox = o.get("bbox")   # 统一后 bbox 即像素 xyxy (clean 版无 xywh 键)
                if phrase not in CATEGORIES or not bbox or len(bbox) != 4:
                    stats["dropped_boxes"] += 1
                    continue
                tok = clamp_xyxy(*bbox, w, h)
                if tok is None:
                    stats["dropped_boxes"] += 1
                    continue
                x1, y1, x2, y2 = tok
                parts.append(f"<ref>{phrase}</ref><box><{x1}><{y1}><{x2}><{y2}></box>")
                if phrase not in cats:
                    cats.append(phrase)
            if not parts:
                stats["skipped_empty"] += 1
                continue
            cats = [c for c in CATEGORIES if c in cats]  # 全局固定词序
            desc = "</c>".join(cats) + "."
            prompt_prefix = ("<image-1>\n" if single_stream
                             else "<image-1>\n<image-2>\n")
            # 单图混入: 命中比例的样本只保留可见光图 (Thermal 不进 image 列表),
            # 训练时该样本走 flags=1 的 base 数据流 (公理 2 逐位退化) —— 流形锚定
            fn_is_single = is_single_image_sample(r["filename"], single_image_frac)
            images = ([f"Visible/{r['filename']}"] if fn_is_single
                      else [f"Visible/{r['filename']}", f"Thermal/{r['filename']}"])
            if fn_is_single:
                stats["single_image"] += 1
            item = {
                "conversations": [
                    {"from": "human",
                     "value": (f"{prompt_prefix}"
                               "Locate all the instances that matches the "
                               f"following description: {desc}")},
                    {"from": "gpt", "value": "".join(parts)},
                ],
                "image": images,
            }
            out.append(json.dumps(item, ensure_ascii=False))
    return out, sizes, stats


def convert_rec(src: str, single_stream: bool = False,
                single_image_frac: float = 0.0
                ) -> Tuple[List[str], Dict[str, Tuple[int, int]], Dict[str, int]]:
    from PIL import Image

    stats = {"rows": 0, "skipped_empty": 0, "dropped_boxes": 0, "single_image": 0}
    sizes: Dict[str, Tuple[int, int]] = {}
    out: List[str] = []
    with open(src, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            stats["rows"] += 1
            phrase = str(r["expression"]).strip()
            if not phrase:
                stats["skipped_empty"] += 1
                continue
            fn = r["filename"]
            if fn not in sizes:
                with Image.open(os.path.join(REC_ROOT, "Visible", fn)) as img:
                    sizes[fn] = img.size
            w, h = sizes[fn]
            tok = clamp_xyxy(*r["bbox"], w, h)
            if tok is None:
                stats["dropped_boxes"] += 1
                continue
            x1, y1, x2, y2 = tok
            prompt_prefix = ("<image-1>\n" if single_stream
                             else "<image-1>\n<image-2>\n")
            fn_is_single = is_single_image_sample(fn, single_image_frac)
            images = ([f"Visible/{fn}"] if fn_is_single
                      else [f"Visible/{fn}", f"Thermal/{fn}"])
            if fn_is_single:
                stats["single_image"] += 1
            item = {
                "conversations": [
                    {"from": "human",
                     "value": (f"{prompt_prefix}"
                               "Locate a single instance that matches the "
                               f"following description: {phrase}.")},
                    {"from": "gpt",
                     "value": f"<ref>{phrase}</ref>"
                              f"<box><{x1}><{y1}><{x2}><{y2}></box>"},
                ],
                "image": images,
            }
            out.append(json.dumps(item, ensure_ascii=False))
    return out, sizes, stats


def validate(path: str, kind: str, root: str, sizes: Dict[str, Tuple[int, int]],
             expect_lines: int, single_stream: bool = False) -> None:
    n = fmt_bad = box_bad = ref_bad = coord_bad = 0
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            d = json.loads(line)
            n += 1
            human = d["conversations"][0]["value"]
            gpt = d["conversations"][1]["value"]
            is_rec = "Locate a single instance" in human
            if kind == "rec":
                ok = REC_PROMPT_RE.match(human) is not None
            elif kind == "det":
                ok = DET_PROMPT_RE.match(human) is not None
                if "rgb: " in human or "tir: " in human:
                    ok = False
            else:  # mixed: 逐行识别 det / rec
                ok = (REC_PROMPT_RE.match(human) is not None) if is_rec else \
                     (DET_PROMPT_RE.match(human) is not None)
                if "rgb: " in human or "tir: " in human:
                    ok = False
            # 路线 B: 单槽位校验 (文本恰 1 个 <image-1>, 无 <image-2>)
            if single_stream:
                ok = ok and "<image-1>" in human and "<image-2>" not in human
            if not ok:
                fmt_bad += 1
            # 图像名 -> 源尺寸 (Visible/xxx.jpg -> xxx.jpg), 用于抽样反解核对
            vis_name = os.path.basename(d["image"][0])
            w, h = sizes[vis_name]
            for m in re.finditer(
                    r"<ref>(.+?)</ref><box><(-?\d+)><(-?\d+)><(-?\d+)><(-?\d+)></box>", gpt):
                phrase, x1, y1, x2, y2 = m.groups()
                xi, yi, xo, yo = int(x1), int(y1), int(x2), int(y2)
                if xo <= xi or yo <= yi:
                    box_bad += 1
                # 0~1000 归一化 token 坐标 (词汇表上限 1000)
                if not (0 <= xi <= 1000 and 0 <= xo <= 1000
                        and 0 <= yi <= 1000 and 0 <= yo <= 1000):
                    coord_bad += 1
                if kind == "rec" and not human.rstrip(".").endswith(phrase):
                    ref_bad += 1
    print(f"[校验] {os.path.basename(path)}: 行数 {n} (期望 {expect_lines}), "
          f"提示词错误 {fmt_bad}, box 退化 {box_bad}, token 坐标越界(>1000) {coord_bad}, "
          f"ref-短语不一致 {ref_bad}")
    assert n == expect_lines and fmt_bad == 0 and box_bad == 0 \
        and coord_bad == 0 and ref_bad == 0, f"{path} 校验失败"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", default=_SCRIPT_DIR)
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--single-stream", action="store_true",
                    help="路线 B (双进单出): human 前缀 '<image-1>\\n<image-2>\\n' -> "
                         "'<image-1>\\n', image 列表保持双文件 (Thermal 无占位符, "
                         "仅供 ViT 内部物理融合)")
    ap.add_argument("--single-image-frac", type=float, default=0.0,
                    help="单图混入比例 (0.0~1.0, 需配合 --single-stream): 按文件名 md5 "
                         "确定性哈希选取该比例的样本降级为单可见光图 (Thermal 不进 image "
                         "列表), 训练时走 flags=1 的 base 数据流 (modality-dropout "
                         "流形锚定)。同文件在 det/rec 两路径中判定一致。")
    args = ap.parse_args()
    if args.single_image_frac > 0:
        if not (0.0 < args.single_image_frac <= 1.0):
            ap.error(f"--single-image-frac 需在 (0, 1], 收到 {args.single_image_frac}")
        if not args.single_stream:
            ap.error("--single-image-frac 需配合 --single-stream 使用 "
                     "(Route A 双槽位语义下单图会留下无媒体的 <image-2> 占位符)")
    t0 = time.time()

    os.makedirs(args.out_dir, exist_ok=True)
    suffix = "_ss" if args.single_stream else ""
    if args.single_image_frac > 0:
        suffix += f"_si{round(args.single_image_frac * 100)}"
    tag = f"{args.repeat}x{suffix}"
    det_out = os.path.join(args.out_dir, f"rgbt_det_train_{tag}.jsonl")
    rec_out = os.path.join(args.out_dir, f"rgbt_rec_train_{tag}.jsonl")

    det_lines, det_sizes, det_stats = convert_det(DET_SRC, args.single_stream,
                                                  args.single_image_frac)
    det_final = expand_shuffle(det_lines, args.repeat, args.seed)
    with open(det_out, "w", encoding="utf-8") as f:
        f.write("\n".join(det_final) + "\n")
    print(f"[det] 源 {det_stats['rows']} 图 (空 {det_stats['skipped_empty']}, "
          f"弃框 {det_stats['dropped_boxes']}, 单图 {det_stats['single_image']}) "
          f"-> 有效 {len(det_lines)} 行 -> {args.repeat}x = {len(det_final)} 行 -> {det_out}")

    rec_lines, rec_sizes, rec_stats = convert_rec(REC_SRC, args.single_stream,
                                                  args.single_image_frac)
    rec_final = expand_shuffle(rec_lines, args.repeat, args.seed)
    with open(rec_out, "w", encoding="utf-8") as f:
        f.write("\n".join(rec_final) + "\n")
    print(f"[rec] 源 {rec_stats['rows']} 条 (空 {rec_stats['skipped_empty']}, "
          f"弃框 {rec_stats['dropped_boxes']}, 单图 {rec_stats['single_image']}) "
          f"-> 有效 {len(rec_lines)} 行 -> {args.repeat}x = {len(rec_final)} 行 -> {rec_out}")

    validate(det_out, "det", REC_ROOT, det_sizes, len(det_lines) * args.repeat,
             args.single_stream)
    validate(rec_out, "rec", REC_ROOT, rec_sizes, len(rec_lines) * args.repeat,
             args.single_stream)

    # ---- det + rec 直接混合为一个完整训练集 (二次 seed 洗牌) ----
    merged_out = os.path.join(args.out_dir, f"rgbt_det_rec_train_{tag}.jsonl")
    merged = det_final + rec_final
    random.Random(args.seed).shuffle(merged)
    with open(merged_out, "w", encoding="utf-8") as f:
        f.write("\n".join(merged) + "\n")
    n_det = sum(1 for l in merged if "Locate all the instances" in l)
    n_rec = len(merged) - n_det
    print(f"[合并] det {n_det} + rec {n_rec} = {len(merged)} 行 -> {merged_out} "
          f"(seed {args.seed} 全局洗牌)")

    all_sizes = {**det_sizes, **rec_sizes}
    validate(merged_out, "mixed", REC_ROOT, all_sizes, len(merged), args.single_stream)

    # ---- 单条目 recipe: 直接指向混合训练集 ----
    recipe = {
        f"rgbt_det_rec_{tag}": {
            "annotation": os.path.abspath(merged_out),
            "root": REC_ROOT,
            "repeat_time": 1.0,
            "data_augment": False,
            # 路线 B: 数据侧单槽位开关, 训练 Dataset/Processor 据此收敛占位符
            **({"single_stream": True} if args.single_stream else {}),
        },
    }
    recipe_path = os.path.join(args.out_dir, f"rgbt_det_rec_{tag}_recipe.json")
    with open(recipe_path, "w", encoding="utf-8") as f:
        json.dump(recipe, f, ensure_ascii=False, indent=2)
    print(f"[recipe] {recipe_path}")

    for tag_name, path in (("det", det_out), ("rec", rec_out)):
        with open(path, "r", encoding="utf-8") as f:
            d = json.loads(f.readline())
        print(f"\n[{tag_name} 首行样例]")
        print(json.dumps(d, ensure_ascii=False, indent=2)[:700])

    print(f"\n[耗时] {time.time() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
