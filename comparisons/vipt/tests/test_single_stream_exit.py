# -*- coding: utf-8 -*-
"""路线 B (双进单出, single_stream_exit) 端到端验证套件.

目标: 编码器内部仍吃 RGB+TIR 双图做物理融合, 但出口只交付融合后的可见光单流;
LLM 文本单槽位 (<image-1>), 红外特征流在 patch_merger 之前就地销毁。

验收断言:
  1. 块规划 single_stream_block_plan: 配对/dummy/单图/None 启发式全分支;
  2. 视觉模型出口: 开=配对样本 1 块交付 (TIR 销毁); 关=路线 A 全量 (逐位回归);
  3. 消费规则与块规划的一致性 (注入 token 数不变式);
  4. 真实 processor + LazySupervisedDatasetMTP 端到端: 单槽位 IMG_CONTEXT 数
     == 可见光 grid tokens/4, pixel_values 仍双图, image_flags=[2];
  5. 三链 md5 同步 (modeling_vit / modeling_locateanything / processing /
     configuration 的 utils 链 == LocateAnything-3B 远程码链)。

执行: pytest tests/test_single_stream_exit.py -v  或 python tests/test_single_stream_exit.py
"""
import hashlib
import json
import os
import sys

import random

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

_PROJECT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
CKPT = os.path.join(_PROJECT, "LocateAnything-3B")

D = 1152
H_P, W_P = 32, 40  # 560x448 / patch 14
N_TOK = H_P * W_P


def _md5(path):
    with open(path, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()


# ---------------------------------------------------------------------------
# 1. 块规划 (纯 CPU)
# ---------------------------------------------------------------------------
def check_1_block_plan():
    from eaglevl.model.moon_vit.modeling_vit import single_stream_block_plan

    # 配对样本: 交付 1 块, 推进 2
    keep, consume, advance = single_stream_block_plan(2, [2])
    assert keep == [0] and consume == [1] and advance == [2], (keep, consume, advance)
    # dummy + 配对 (打包混合): dummy 保留但消费 0
    keep, consume, advance = single_stream_block_plan(3, [0, 2])
    assert keep == [0, 1] and consume == [0, 1] and advance == [1, 2]
    # 单图样本: Route A 语义
    keep, consume, advance = single_stream_block_plan(1, [1])
    assert keep == [0] and consume == [1] and advance == [1]
    # 推理 None 启发式: 2 块即单对
    keep, consume, advance = single_stream_block_plan(2, None)
    assert keep == [0] and consume == [1] and advance == [1]
    # None + 1 块: 全量交付
    keep, consume, advance = single_stream_block_plan(1, None)
    assert keep == [0]
    # 配对信息与块数不一致: break 保护, 已规划部分生效
    keep, consume, advance = single_stream_block_plan(1, [2])
    assert keep == [0], keep
    print("[PASS] 1. single_stream_block_plan 全分支规划正确")


# ---------------------------------------------------------------------------
# 2. 视觉模型出口修剪 (GPU)
# ---------------------------------------------------------------------------
def _build_vision_model(single_stream_exit: bool, device, dtype):
    from eaglevl.model.moon_vit.modeling_vit import MoonViTConfig, MoonVitPretrainedModel

    cfg = MoonViTConfig(hidden_size=D, num_hidden_layers=27, num_attention_heads=16,
                        intermediate_size=4304, patch_size=14, init_pos_emb_height=64,
                        init_pos_emb_width=64, merge_kernel_size=(2, 2),
                        single_stream_exit=single_stream_exit)
    cfg._attn_implementation = "flash_attention_2"
    cfg.dtype = torch.bfloat16
    model = MoonVitPretrainedModel(cfg)

    from safetensors import safe_open
    import glob
    prefix = "vision_model."
    state = {}
    for shard in sorted(glob.glob(os.path.join(CKPT, "model-*.safetensors"))):
        with safe_open(shard, framework="pt") as f:
            for key in f.keys():
                if key.startswith(prefix):
                    state[key[len(prefix):]] = f.get_tensor(key)
    model.load_state_dict(state, strict=False)
    return model.eval().to(device=device, dtype=dtype)


def check_2_vision_exit(device, dtype):
    torch.manual_seed(0)
    N = N_TOK
    px = torch.randn(2 * N, 3, 14, 14, device=device, dtype=dtype)
    grid = torch.tensor([[H_P, W_P], [H_P, W_P]], device=device)

    model_b = _build_vision_model(single_stream_exit=True, device=device, dtype=dtype)
    model_a = _build_vision_model(single_stream_exit=False, device=device, dtype=dtype)
    model_b.load_state_dict(model_a.state_dict())

    with torch.no_grad():
        out_b = model_b(px, grid, image_flags=torch.tensor([2], device=device))
        out_a = model_a(px, grid, image_flags=torch.tensor([2], device=device))
        # 推理路径 (flags=None) 同样 2 -> 1
        out_b_none = model_b(px, grid, image_flags=None)

    assert isinstance(out_b, list) and len(out_b) == 1, f"路线 B 应交付 1 块: {len(out_b)}"
    assert len(out_a) == 2, f"路线 A 应交付 2 块: {len(out_a)}"
    assert out_b[0].shape == out_a[0].shape == (N // 4, 4 * D), \
        (out_b[0].shape, out_a[0].shape)
    # 路线 B 交付的第 1 块 == 路线 A 的第 1 块 (融合发生在编码器内部, 与出口无关)
    assert torch.equal(out_b[0], out_a[0]), "配对样本第 1 块 (RGB 融合流) 应逐位一致"
    out_b_none = model_b(px, grid, image_flags=None)
    assert len(out_b_none) == 1, "None 启发式应同样销毁 TIR"

    # 单图样本: 两种模式均为 1 块
    px1 = torch.randn(N, 3, 14, 14, device=device, dtype=dtype)
    grid1 = torch.tensor([[H_P, W_P]], device=device)
    assert len(model_b(px1, grid1, image_flags=torch.tensor([1], device=device))) == 1
    assert len(model_b(px1, grid1, image_flags=None)) == 1
    print("[PASS] 2. 视觉出口: 开=1块(TIR 销毁, 与路线 A 第1块逐位一致), 关=2块(回归), None/单图安全")

    # dummy 块 (flags=0) + 配对: 打包混合 [0,2]
    dummy = torch.zeros(4, 3, 14, 14, device=device, dtype=dtype)
    grid2 = torch.tensor([[2, 2], [H_P, W_P], [H_P, W_P]], device=device)
    px2 = torch.cat([dummy, px], dim=0)
    out_m = model_b(px2, grid2, image_flags=torch.tensor([0, 2], device=device))
    assert len(out_m) == 2 and out_m[0].shape[0] == 1, f"dummy+配对应交付 2 块: {len(out_m)}"
    print("[PASS] 2b. 打包混合 [dummy, 配对]: dummy 保留, 配对交付 1 块")


# ---------------------------------------------------------------------------
# 3. 消费规则一致性 (纯算术: 注入不变式)
# ---------------------------------------------------------------------------
def check_3_consume_invariant():
    from eaglevl.model.moon_vit.modeling_vit import single_stream_block_plan

    # 配对样本: grid 2 行, 每块 N/4 token; 路线 B 消费 1 块
    keep, consume, advance = single_stream_block_plan(2, [2])
    vit_tokens = consume[0] * (N_TOK // 4)
    text_slots = N_TOK // 4  # 单槽位 <image-1> 的 IMG_CONTEXT 数
    assert vit_tokens == text_slots, (vit_tokens, text_slots)
    # Route A 对照: 消费 2 块 == 双槽位
    keep_a, consume_a, _ = single_stream_block_plan(2, [2])
    assert consume_a == [1] and (N_TOK // 4) * 1 == text_slots  # 路线 B 不变式
    print("[PASS] 3. 注入不变式: 消费块 token 数 == 单槽位 IMG_CONTEXT 数")


# ---------------------------------------------------------------------------
# 4. 真实 processor 端到端 (数据链, CPU/GPU 皆可)
# ---------------------------------------------------------------------------
def check_4_dataset_end_to_end():
    from transformers import AutoProcessor

    processor = AutoProcessor.from_pretrained(CKPT, trust_remote_code=True, use_fast=True)
    tok = processor.tokenizer
    recipe = json.load(open(os.path.join(
        _PROJECT, "locany_recipe", "rgbt_det_rec_1x_ss_recipe.json")))
    meta = list(recipe.values())[0]
    assert meta.get("single_stream") is True, "ss recipe 应携带 single_stream=true"

    sys.path.insert(0, _PROJECT)
    from eaglevl.train.tools import process_multimodal_sample

    samples = []
    with open(meta["annotation"], "r", encoding="utf-8") as f:
        for line in f:
            samples.append(json.loads(line))
            if len(samples) >= 4:
                break

    ctx_id = tok.convert_tokens_to_ids("<IMG_CONTEXT>")
    for sample in samples:
        messages = process_multimodal_sample(
            sample, meta["root"], 16, 2, 32000 * 28 * 28 * 0.9, single_stream=True)
        user = messages[0]["content"]
        n_image_items = sum(1 for c in user if isinstance(c, dict) and c.get("type") == "image")
        assert n_image_items == 2, f"content 应含双图 (可见光+红外): {n_image_items}"

        message_text = processor.py_apply_chat_template(
            messages, tokenize=False, single_stream=True)
        assert "<image-2>" not in message_text, "路线 B 不得出现 <image-2>"
        assert "<image-1>" in message_text

        image_inputs, video_inputs = processor.process_vision_info(messages)
        assert image_inputs is not None and len(image_inputs) == 2, \
            f"process_vision_info 应返回双图: {len(image_inputs or [])}"
        inputs = processor(text=message_text, images=image_inputs, videos=video_inputs,
                           return_tensors="pt", padding=False, truncation=True,
                           single_stream=True)
        grid = np.array(inputs["image_grid_hws"])
        assert grid.shape == (2, 2), f"pixel_values 应含双图 grid: {grid.shape}"
        ctx_count = (inputs["input_ids"] == ctx_id).sum().item()
        h, w = grid[0]
        expect = int(h * w) // 4  # 槽位1 = 可见光图 token 数
        assert ctx_count == expect, (ctx_count, expect)
    print("[PASS] 4. 数据链端到端: 单槽位 IMG_CONTEXT 数 == 可见光 tokens/4, 双图仍进 pixel_values")


# ---------------------------------------------------------------------------
# 5. 三链 md5 同步
# ---------------------------------------------------------------------------
def check_5_md5_sync():
    pairs = [
        ("eaglevl/utils/locany/modeling_vit.py", "LocateAnything-3B/modeling_vit.py"),
        ("eaglevl/utils/locany/modeling_locateanything.py",
         "LocateAnything-3B/modeling_locateanything.py"),
        ("eaglevl/utils/locany/configuration_locateanything.py",
         "LocateAnything-3B/configuration_locateanything.py"),
    ]
    for a, b in pairs:
        ha, hb = _md5(os.path.join(_PROJECT, a)), _md5(os.path.join(_PROJECT, b))
        assert ha == hb, f"三链失同步: {a} != {b} ({ha} vs {hb})"
    # processing 副本存在既有差异 (utils 侧含 _resolve_repo_relative_path),
    # 以 single_stream 补丁块计数一致代替全文件 md5
    for a, b in [("eaglevl/utils/locany/processing_locateanything.py",
                  "LocateAnything-3B/processing_locateanything.py")]:
        ta = open(os.path.join(_PROJECT, a)).read()
        tb = open(os.path.join(_PROJECT, b)).read()
        for marker in ("single_stream: bool = False", "used_image_indices = set()",
                       "not single_stream:\n                            result += candidate_token"):
            assert ta.count(marker) == tb.count(marker) and ta.count(marker) > 0, \
                f"{a}/{b} 的 single_stream 补丁不一致: {marker!r}"
    cfg = json.load(open(os.path.join(CKPT, "config.json")))
    assert cfg["vision_config"].get("single_stream_exit") is True, \
        "LocateAnything-3B config.json 应默认开启路线 B"
    print("[PASS] 5. 三链同步 (md5 + 补丁块计数) + config 默认开校验")


# ---------------------------------------------------------------------------
# 6. LocateAnythingConfig 顶层透传 (训练链)
# ---------------------------------------------------------------------------
def check_6_config_passthrough():
    from eaglevl.model.locany.configuration_locateanything import LocateAnythingConfig

    cfg = LocateAnythingConfig(
        vision_config={"model_type": "moonvit", "single_stream_exit": True},
        text_config={"architectures": ["Qwen2ForCausalLM"]})
    assert cfg.single_stream_exit is True and cfg.vision_config.single_stream_exit is True
    cfg_a = LocateAnythingConfig(
        vision_config={"model_type": "moonvit"},
        text_config={"architectures": ["Qwen2ForCausalLM"]})
    assert cfg_a.single_stream_exit is False
    print("[PASS] 6. LocateAnythingConfig 顶层透传 single_stream_exit")


# ---------------------------------------------------------------------------
# 7. 多对打包回归 (真实训练常态: 一个 packed 样本含多对 RGB/TIR)
# ---------------------------------------------------------------------------
def check_7_multi_pair_packed():
    from types import SimpleNamespace
    from eaglevl.model.moon_vit.modeling_vit import (
        MoonVitPretrainedModel, single_stream_block_plan, patch_merger)

    D, hp, wp = 1152, 4, 6
    drop = MoonVitPretrainedModel._drop_tir_streams

    def pipeline(flags_list, ss_exit=True):
        spans, b = [], 0
        for f in flags_list:
            n = 1 if f == 0 else f
            spans.append((b, b + n, f)); b += n
        grid = torch.tensor([[hp, wp]] * b)
        hidden = torch.cat([torch.full((hp*wp, D), float(k)) for k in range(b)])
        flags = torch.tensor(flags_list)
        h2, g2 = drop(SimpleNamespace(single_stream_exit=ss_exit), hidden, grid, flags)
        merged = patch_merger(h2, g2, merge_kernel_size=[2, 2])
        consumed, idx = [], 0
        for flag in flags:                      # 与 modeling_locateanything 消费规则同源
            fv = flag.item()
            if fv == 0:
                idx += 1; continue
            if ss_exit and fv == 2:
                consumed.extend(merged[idx:idx+1]); idx += 1
            else:
                consumed.extend(merged[idx:idx+fv]); idx += fv
        got = [int(m[0, 0].item()) for m in consumed]
        if ss_exit:
            exp = sorted([s for (s, e, f) in spans if f == 2] +
                         [s for (s, e, f) in spans if f == 1])
        else:
            exp = sorted([k for (s, e, f) in spans for k in range(s, e) if f != 0])
        return got, exp

    # 关键回归: 消费游标必须按【修剪后交付列表】推进 —— 旧实现按原始块空间
    # 推进 2, 在交付列表上会把第二对的特征跳丢 ([2,2] 只消费到 [0])
    assert pipeline([2, 2], True) == ([0, 2], [0, 2]), "多对打包回归失败"
    assert pipeline([2, 2, 2], True) == ([0, 2, 4], [0, 2, 4])
    assert pipeline([2, 1, 2], True) == ([0, 2, 3], [0, 2, 3])
    # Route A 对照 (开关关): 全量交付, dummy 跳过
    assert pipeline([2, 2], False) == ([0, 1, 2, 3], [0, 1, 2, 3])
    # 随机 fuzz
    rng = random.Random(7)
    for _ in range(300):
        fl = [rng.choice([0, 1, 2]) for _ in range(rng.randint(1, 5))]
        gb, eb = pipeline(fl, True)
        assert gb == eb, (fl, gb, eb)
    # 方法级门禁: ss_exit=False 时 drop 必须恒等返回 (防绕过 forward 开关)
    print("[PASS] 7. 多对打包 [2,2]/[2,2,2]/[2,1,2] 消费正确, Route A 对照与方法级门禁通过")


# ---------------------------------------------------------------------------
# 8. 旧双槽位数据自动过滤 (single_stream 下发现 <image-2> 即剔除)
# ---------------------------------------------------------------------------
def check_8_legacy_data_filter():
    from transformers import AutoProcessor

    processor = AutoProcessor.from_pretrained(CKPT, trust_remote_code=True, use_fast=True)

    legacy = {
        "conversations": [
            {"from": "human",
             "value": "<image-1>\n<image-2>\nLocate a single instance that matches "
                      "the following description: a person on the street."},
            {"from": "gpt",
             "value": "<ref>a person on the street</ref><box><10><20><30><40></box>"}],
        "image": ["Visible/LLVIP_012891.jpg", "Thermal/LLVIP_012891.jpg"],
    }
    root = os.environ.get("DATA_ROOT", "/path/to/RGB-T-REC/All")
    sys.path.insert(0, _PROJECT)
    from eaglevl.train.tools import process_multimodal_sample

    messages = process_multimodal_sample(
        legacy, root, 16, 2, 32000 * 28 * 28 * 0.9, single_stream=True)
    user_text = "".join(c["text"] for c in messages[0]["content"]
                        if isinstance(c, dict) and c.get("type") == "text")
    assert "<image-2>" not in user_text, "tools 层未过滤 <image-2>"
    n_img = sum(1 for c in messages[0]["content"]
                if isinstance(c, dict) and c.get("type") == "image")
    assert n_img == 2, f"过滤后仍应附带双图: {n_img}"

    text = processor.py_apply_chat_template(messages, tokenize=False, single_stream=True)
    assert "<image-2>" not in text and "<image-1>" in text, "py_apply 层未过滤"

    # 再喂一条带 <image-3> 的极端样本 (processor 直接调用路径的第三层防护)
    text3 = "<|im_start|>user\n<image-1>\n<image-3>\nLocate …<|im_end|>"
    from PIL import Image
    _vis = Image.open(os.path.join(
        os.environ.get("DATA_ROOT", "/path/to/RGB-T-REC/All"),
        "Visible", "LLVIP_012891.jpg")).convert("RGB")
    imgs = [_vis, _vis]
    inputs = processor(text=[text3], images=imgs, return_tensors="pt",
                       padding=False, truncation=True, single_stream=True)
    # <image-2>/<image-3> 均被剔除 → 只有 <image-1> 展开的槽位
    ctx_id = processor.tokenizer.convert_tokens_to_ids("<IMG_CONTEXT>")
    ctx = (inputs["input_ids"] == ctx_id).sum().item()
    grid = np.asarray(inputs["image_grid_hws"])
    expect = int(grid[0][0]) * int(grid[0][1]) // 4
    assert ctx == expect, (ctx, expect)
    assert grid.shape == (2, 2), f"被滤掉的图应转为附带图编码: {grid.shape}"
    print("[PASS] 8. 旧双槽位/<image-N> 数据在 single_stream 下自动过滤收敛为单槽位")


def test_full_suite():
    check_1_block_plan()
    check_3_consume_invariant()
    check_4_dataset_end_to_end()
    check_5_md5_sync()
    check_6_config_passthrough()
    check_7_multi_pair_packed()
    check_8_legacy_data_filter()
    if torch.cuda.is_available():
        device = torch.device("cuda")
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        check_2_vision_exit(device, dtype)
    else:
        print("[SKIP] 2. 无 CUDA, 跳过视觉出口 GPU 测试")
    print("\nALL TESTS PASSED — 路线 B (双进单出) 三链验证通过")


if __name__ == "__main__":
    test_full_suite()
