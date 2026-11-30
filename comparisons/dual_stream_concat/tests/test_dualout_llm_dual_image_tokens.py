# -*- coding: utf-8 -*-
"""双进双出 (Route A, single_stream_exit=False) 端到端验收套件 —— 纯 CPU.

实验定义:
  唯一改动 = 出口不销毁 TIR token, RGB (已吸收 proj 侧交叉注意力融合能量) 与
  TIR 两路 token 全量交付 LLM, 文本双槽位 <image-1>\\n<image-2>。
  对照实验 = 10 格 #1 proj_gv (双进单出, single_stream_exit=True)。

核心验收: LLM 确实拿到【两张图】的 token ——
  1. config 开关语义: single_stream_exit False/缺省=False, True=路线 B;
  2. 真实 processor 双槽位展开: 两个独立 IMG_CONTEXT 串, 槽位 token 数分别
     等于两张图各自的 grid tokens/4, image_grid_hws 2 行 (双图都进 pixel_values);
  3. 真实训练数据 (双槽位 recipe) 走数据链 (process_multimodal_sample +
     py_apply_chat_template + processor) 同样产出双槽位;
  4. tiny 视觉模型出口: 开关=False 时 flags=[2]/None 均交付 2 块 (TIR 不销毁,
     proj 融合开启不改变交付块数); 开关=True 时交付 1 块 (路线 B 对照);
  5. tiny 全模型 (训练链) forward: 两个 IMG_CONTEXT 槽位被逐位填入
     mlp1(RGB块⊕TIR块) 的投影特征 (槽位1=图1, 槽位2=图2, 次序一致),
     注入总数 == 两图 token 总和 (无失配兜底), loss 有限;
     反向约束: 双槽位文本 + single_stream_exit=True 必然注入失配报错;
  6. tiny 全模型 (runtime 链) forward 同上 + 三链同步
     (utils 链 == LocateAnything-3B remote-code 链, md5);
  7. 训练入口真实加载序列回归: from_pretrained(基座) → 原地改写 vision_config 后,
     顶层镜像必须同步 (否则消费游标/视觉出口失配, 双出训练首 batch 崩溃)。

执行 (不占 GPU, 显存零依赖):
  CUDA_VISIBLE_DEVICES="" python tests/test_dualout_llm_dual_image_tokens.py
  或 pytest tests/test_dualout_llm_dual_image_tokens.py -v
"""
import hashlib
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

_PROJECT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
CKPT = os.path.join(_PROJECT, "LocateAnything-3B")
PUBLIC_ROOT = os.environ.get("DATA_ROOT", "/path/to/RGB-T-REC/All")

# 合成双图: 不同长宽比 → grid tokens/4 不同 (320 vs 250), 可区分两个槽位
IMG1_SIZE = (560, 448)   # (W, H) → grid (32, 40) → 1280 patch → 320 merge token
IMG2_SIZE = (700, 280)   # (W, H) → grid (20, 50) → 1000 patch → 250 merge token
DUAL_INSTRUCTION = ("Locate a single instance that matches the "
                    "following description: a person.")


def _md5(path):
    with open(path, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()


def _synthetic_image(size, color):
    w, h = size
    img = Image.new("RGB", (w, h), color)
    for x in range(0, w, 28):   # 简单纹理, 避免纯色极端值
        for y in range(0, h, 28):
            img.putpixel((x, y), (255 - color[0], 255 - color[1], 255 - color[2]))
    return img


def _dual_messages():
    img1 = _synthetic_image(IMG1_SIZE, (200, 60, 60))
    img2 = _synthetic_image(IMG2_SIZE, (60, 60, 200))
    messages = [{
        "role": "user",
        "content": [
            {"type": "image", "image": img1},
            {"type": "image", "image": img2},
            {"type": "text", "text": f"<image-1>\n<image-2>\n{DUAL_INSTRUCTION}"},
        ],
    }]
    return messages, img1, img2


_PROC = None


def _load_processor():
    global _PROC
    if _PROC is None:
        from transformers import AutoProcessor
        _PROC = AutoProcessor.from_pretrained(CKPT, trust_remote_code=True, use_fast=True)
    return _PROC


def _span_counts(input_ids, ctx_id, start_id, end_id):
    """返回 (每段 IMG_CONTEXT 数列表, 段数)。段以 <img>...</img> 划分。"""
    ids = input_ids.reshape(-1).tolist()
    spans, cur, inside = [], 0, False
    for t in ids:
        if t == start_id:
            inside, cur = True, 0
        elif t == end_id:
            if inside:
                spans.append(cur)
            inside = False
        elif inside and t == ctx_id:
            cur += 1
    return spans, len(spans)


# ---------------------------------------------------------------------------
# 1. config 开关语义 (纯 CPU)
# ---------------------------------------------------------------------------
def check_1_config_switch():
    from eaglevl.model.locany.configuration_locateanything import LocateAnythingConfig

    cfg_a = LocateAnythingConfig(
        vision_config={"model_type": "moonvit", "single_stream_exit": False},
        text_config={"architectures": ["Qwen2ForCausalLM"]})
    assert cfg_a.single_stream_exit is False and \
        cfg_a.vision_config.single_stream_exit is False
    # 缺省 (无键) = Route A, 与 LocateAnythingConfig 透传逻辑一致
    cfg_def = LocateAnythingConfig(
        vision_config={"model_type": "moonvit"},
        text_config={"architectures": ["Qwen2ForCausalLM"]})
    assert cfg_def.single_stream_exit is False
    cfg_b = LocateAnythingConfig(
        vision_config={"model_type": "moonvit", "single_stream_exit": True},
        text_config={"architectures": ["Qwen2ForCausalLM"]})
    assert cfg_b.single_stream_exit is True
    print("[PASS] 1. config 开关: False/缺省=双出, True=路线 B (顶层透传正确)")


# ---------------------------------------------------------------------------
# 2. 真实 processor 双槽位展开 (CPU, 合成双图)
# ---------------------------------------------------------------------------
def check_2_processor_dual_slot():
    processor = _load_processor()
    tok = processor.tokenizer
    ctx_id = tok.convert_tokens_to_ids("<IMG_CONTEXT>")
    start_id = tok.convert_tokens_to_ids("<img>")
    end_id = tok.convert_tokens_to_ids("</img>")

    messages, img1, img2 = _dual_messages()
    text = processor.py_apply_chat_template(messages, tokenize=False, single_stream=False)
    assert "<image-1>" in text and "<image-2>" in text, \
        f"single_stream=False 不得过滤双槽位: {text[:200]}"

    image_inputs, video_inputs = processor.process_vision_info(messages)
    assert image_inputs is not None and len(image_inputs) == 2

    inputs = processor(text=text, images=image_inputs, videos=video_inputs,
                       return_tensors="pt", padding=False, truncation=True,
                       single_stream=False)
    grid = np.asarray(inputs["image_grid_hws"])
    assert grid.shape == (2, 2), f"双图都应进 pixel_values/grid: {grid.shape}"
    n1 = int(grid[0][0]) * int(grid[0][1]) // 4
    n2 = int(grid[1][0]) * int(grid[1][1]) // 4
    assert n1 != n2, f"合成图应产生不同 token 数: {n1} vs {n2}"

    spans, n_spans = _span_counts(inputs["input_ids"], ctx_id, start_id, end_id)
    assert n_spans == 2, f"应恰好 2 个 IMG_CONTEXT 槽位: {spans}"
    assert spans[0] == n1, f"槽位1 (image-1, 可见光) 应 {n1} 个 IMG_CONTEXT: {spans[0]}"
    assert spans[1] == n2, f"槽位2 (image-2, 热成像) 应 {n2} 个 IMG_CONTEXT: {spans[1]}"

    # 数据侧 flags 语义 (locany_finetune_magi_stream.multi_modal_get_item):
    # image_flags = [len(image_grid_hws)] = [2] → 配对样本
    assert int(len(grid)) == 2
    print(f"[PASS] 2. 双槽位展开: 2 段 IMG_CONTEXT ({spans[0]}+{spans[1]}), "
          f"grid 2 行, 各槽位 tokens == 各图 grid/4")


# ---------------------------------------------------------------------------
# 3. 真实训练数据 (双槽位 recipe) 走数据链 (CPU)
# ---------------------------------------------------------------------------
def check_3_real_data_dual_slot():
    processor = _load_processor()
    tok = processor.tokenizer
    ctx_id = tok.convert_tokens_to_ids("<IMG_CONTEXT>")
    start_id = tok.convert_tokens_to_ids("<img>")
    end_id = tok.convert_tokens_to_ids("</img>")

    sys.path.insert(0, _PROJECT)
    from eaglevl.train.tools import process_multimodal_sample

    recipe = json.load(open(os.path.join(
        _PROJECT, "locany_recipe", "rgbt_det_rec_1x_recipe.json")))
    meta = list(recipe.values())[0]
    assert "single_stream" not in meta or not meta["single_stream"], \
        "双出 recipe 不得携带 single_stream=true"
    assert meta["annotation"].startswith(_PROJECT), "recipe 应指向本仓数据"

    samples = []
    with open(meta["annotation"], "r", encoding="utf-8") as f:
        for line in f:
            samples.append(json.loads(line))
            if len(samples) >= 4:
                break

    for sample in samples:
        messages = process_multimodal_sample(
            sample, meta["root"], 16, 2, 32000 * 28 * 28 * 0.9, single_stream=False)
        user = messages[0]["content"]
        n_image_items = sum(1 for c in user if isinstance(c, dict) and c.get("type") == "image")
        assert n_image_items == 2, f"content 应含双图: {n_image_items}"

        message_text = processor.py_apply_chat_template(
            messages, tokenize=False, single_stream=False)
        assert "<image-1>" in message_text and "<image-2>" in message_text, \
            f"双槽位前缀应保留: {message_text[:200]}"

        image_inputs, video_inputs = processor.process_vision_info(messages)
        inputs = processor(text=message_text, images=image_inputs, videos=video_inputs,
                           return_tensors="pt", padding=False, truncation=True,
                           single_stream=False)
        grid = np.asarray(inputs["image_grid_hws"])
        assert grid.shape == (2, 2), f"双图 grid: {grid.shape}"
        n1 = int(grid[0][0]) * int(grid[0][1]) // 4
        n2 = int(grid[1][0]) * int(grid[1][1]) // 4
        spans, n_spans = _span_counts(inputs["input_ids"], ctx_id, start_id, end_id)
        assert n_spans == 2 and spans == [n1, n2], \
            f"双槽位应逐图对齐: spans={spans}, 期望 [{n1}, {n2}]"
    print("[PASS] 3. 真实双槽位数据 × 数据链: 每样本 2 槽位逐图对齐 (image_flags=[2])")


# ---------------------------------------------------------------------------
# 4. tiny 视觉模型出口交付 (CPU, sdpa 回退, proj 融合开启)
# ---------------------------------------------------------------------------
def _build_tiny_vision(single_stream_exit, proj=True):
    from eaglevl.model.moon_vit import modeling_vit as vit_mod
    from eaglevl.model.moon_vit.modeling_vit import MoonViTConfig, MoonVitPretrainedModel

    cfg_kwargs = dict(
        hidden_size=64, num_hidden_layers=2, num_attention_heads=4,
        intermediate_size=128, patch_size=14, init_pos_emb_height=64,
        init_pos_emb_width=64, merge_kernel_size=(2, 2),
        single_stream_exit=single_stream_exit)
    if proj:
        # 与实验配置同构: 投影层融合开启 (proj+g+v 槽位, identity 冷启动)
        cfg_kwargs["projection_alignment"] = {
            "enable": True, "n_blocks": 1, "num_heads": 4,
            "disparity_heads": 4, "init_mode": "identity"}
    cfg = MoonViTConfig(**cfg_kwargs)
    cfg._attn_implementation = "sdpa"   # CPU: 不触 flash_attn 内核
    torch.manual_seed(0)
    model = MoonVitPretrainedModel(cfg)
    if proj and model.projection_fusion is None:
        raise AssertionError("projection_alignment 配置未生效")
    return model.eval()


def check_4_vision_delivery():
    from eaglevl.model.moon_vit.modeling_vit import patch_merger  # noqa: F401 (语义锚)

    g1 = (IMG1_SIZE[1] // 14, IMG1_SIZE[0] // 14)   # (H, W) grids
    g2 = (IMG2_SIZE[1] // 14, IMG2_SIZE[0] // 14)
    px = torch.randn(g1[0] * g1[1] + g2[0] * g2[1], 3, 14, 14)
    grid = torch.tensor([g1, g2], dtype=torch.long)

    model_a = _build_tiny_vision(single_stream_exit=False)
    model_b = _build_tiny_vision(single_stream_exit=True)
    model_b.load_state_dict(model_a.state_dict())

    with torch.no_grad():
        out_a = model_a(px, grid, image_flags=torch.tensor([2]))
        out_a_none = model_a(px, grid, image_flags=None)     # 推理路径 (generate)
        out_b = model_b(px, grid, image_flags=torch.tensor([2]))
    assert isinstance(out_a, list) and len(out_a) == 2, \
        f"双出应交付 2 块 (TIR 不销毁): {len(out_a)}"
    assert len(out_a_none) == 2, "开关=False 时推理路径 (flags=None) 同样不得销毁 TIR"
    assert out_a[0].shape == (g1[0] * g1[1] // 4, 4 * 64), out_a[0].shape
    assert out_a[1].shape == (g2[0] * g2[1] // 4, 4 * 64), out_a[1].shape
    assert len(out_b) == 1, f"路线 B 对照应交付 1 块: {len(out_b)}"
    # 第 1 块与路线 B 交付块逐位一致 (融合发生在出口之前, 与交付布局无关)
    assert torch.equal(out_a[0], out_b[0])
    print("[PASS] 4. tiny 视觉出口: 双出交付 2 块 (RGB+TIR, proj 融合开启, "
          "flags=[2]/None 一致), 路线 B 对照 1 块且第 1 块逐位一致")


# ---------------------------------------------------------------------------
# 5. tiny 全模型 (训练链) forward: 双槽位逐位注入 (CPU)
# ---------------------------------------------------------------------------
class _PlainCEReplacement:
    """CPU 测试替换: LigerFusedLinearCrossEntropyLoss 依赖 triton (需 GPU).
    语义等价的普通 fused CE (lm_head 权重 × 隐状态 → CE), 仅测试用。"""

    def __init__(self, *args, **kwargs):
        pass

    def forward(self, lin_weight, _input, target, bias=None, loss_weight=None):
        logits = _input.float() @ lin_weight.float().t()
        return F.cross_entropy(logits, target, ignore_index=-100)

    def __call__(self, lin_weight, _input, target, bias=None, loss_weight=None):
        return self.forward(lin_weight, _input, target, bias, loss_weight)


def _build_tiny_full_model(chain, single_stream_exit, image_token_index, proj=True):
    """chain: 'train' (eaglevl.model.locany) / 'runtime' (eaglevl.utils.locany)."""
    if chain == "train":
        from eaglevl.model.locany.configuration_locateanything import LocateAnythingConfig
        from eaglevl.model.locany.modeling_locateanything import LocateAnythingForConditionalGeneration
        from eaglevl.model.locany.modeling_qwen2 import Qwen2ForCausalLM
    else:
        from eaglevl.utils.locany.configuration_locateanything import LocateAnythingConfig
        from eaglevl.utils.locany.modeling_locateanything import LocateAnythingForConditionalGeneration
        from eaglevl.utils.locany.modeling_qwen2 import Qwen2ForCausalLM

    # 词表需覆盖 <IMG_CONTEXT> 的真实 id (与 3B text_config 同量级)
    vocab_size = max(152681, int(image_token_index) + 128)

    vision = _build_tiny_vision(single_stream_exit, proj=proj)

    config = LocateAnythingConfig(
        # hidden_size 须与注入的 tiny vision_model 一致 (mlp1 按 vit_hidden*4 构建)
        vision_config={"model_type": "moonvit", "hidden_size": 64,
                       "single_stream_exit": single_stream_exit},
        text_config={
            "architectures": ["Qwen2ForCausalLM"],
            "vocab_size": vocab_size, "hidden_size": 64, "intermediate_size": 128,
            "num_hidden_layers": 2, "num_attention_heads": 4,
            "num_key_value_heads": 2, "max_position_embeddings": 4096,
            "tie_word_embeddings": False,
        },
        image_token_index=image_token_index)
    config.text_config._attn_implementation = "sdpa"
    model = LocateAnythingForConditionalGeneration(
        config, vision_model=vision,
        language_model=Qwen2ForCausalLM(config.text_config))
    # bf16: 自定义 Qwen2 sdpa 掩码固定 bf16, 与视觉侧 FA2-fallback 断言同口径
    return model.eval().to(torch.bfloat16)


def _capture_llm_inputs(model, chain):
    """捕获 LLM 前向收到的 inputs_embeds。

    训练链以绑定方法 `self.language_model.model.forward(...)` 直接调用 (不走
    Module.__call__, forward-pre-hook 不触发), 故统一用实例级 forward 包装。
    返回捕获列表 (append 式)。
    """
    captured = []
    target = model.language_model.model if chain == "train" else model.language_model
    orig_forward = target.forward

    def _wrapping_forward(*args, **kwargs):
        captured.append(kwargs.get("inputs_embeds"))
        return orig_forward(*args, **kwargs)

    target.forward = _wrapping_forward
    return captured


def _dual_forward_inputs(model):
    """真实 processor 产出 tiny 模型 forward 输入 (双槽位文本 + 合成双图)."""
    processor = _load_processor()
    tok = processor.tokenizer
    messages, _, _ = _dual_messages()
    text = processor.py_apply_chat_template(messages, tokenize=False, single_stream=False)
    image_inputs, video_inputs = processor.process_vision_info(messages)
    inputs = processor(text=text, images=image_inputs, videos=video_inputs,
                       return_tensors="pt", padding=False, truncation=True,
                       single_stream=False)
    grid = torch.from_numpy(np.asarray(inputs["image_grid_hws"])).long()
    pixel_values = inputs["pixel_values"].to(model.dtype)
    input_ids = inputs["input_ids"]
    # 网格与处理器内插 pos emb 上限: tiny 模型 init_pos_emb 64×64, grid ≤ 64 满足
    flags = torch.tensor([int(len(grid))])
    labels = input_ids.clone()
    labels[:, : input_ids.shape[1] // 2] = -100   # 后半段保留监督 token
    return dict(pixel_values=pixel_values, input_ids=input_ids,
                image_grid_hws=grid, image_flags=flags,
                attention_mask=torch.ones_like(input_ids), labels=labels)


def check_5_training_chain_dualout():
    from eaglevl.model.locany import modeling_locateanything as train_la

    saved_liger = train_la.LigerFusedLinearCrossEntropyLoss
    train_la.LigerFusedLinearCrossEntropyLoss = _PlainCEReplacement
    try:
        processor = _load_processor()
        ctx_id = processor.tokenizer.convert_tokens_to_ids("<IMG_CONTEXT>")
        model = _build_tiny_full_model(
            "train", single_stream_exit=False,
            image_token_index=ctx_id, proj=True)
        batch = _dual_forward_inputs(model)
        input_ids = batch["input_ids"]

        n1 = int(batch["image_grid_hws"][0][0]) * int(batch["image_grid_hws"][0][1]) // 4
        n2 = int(batch["image_grid_hws"][1][0]) * int(batch["image_grid_hws"][1][1]) // 4

        mlp1_out = []
        lm_inputs = _capture_llm_inputs(model, "train")
        model.mlp1.register_forward_hook(lambda m, a, o: mlp1_out.append(o))

        with torch.no_grad():
            out = model(**batch)

        # (a) 视觉交付: mlp1 输入 tokens == 两图 token 总和 (TIR 未销毁)
        assert mlp1_out[0].shape[0] == n1 + n2, \
            f"LLM 侧应收到两图共 {n1 + n2} 个视觉 token: {mlp1_out[0].shape}"
        # (b) 注入总数 == 槽位总数 (两个 IMG_CONTEXT 槽位全部命中, 无失配兜底)
        sel = (input_ids.reshape(-1) == ctx_id)
        assert int(sel.sum()) == n1 + n2, \
            f"双槽位 IMG_CONTEXT 数 {int(sel.sum())} != 视觉 token 数 {n1 + n2}"
        # (c) 逐位核验: LLM 实际输入嵌入在两段槽位上的值 == mlp1 投影特征 (次序一致;
        #     bf16 精度 → float32 比较 + 宽容差)
        filled = lm_inputs[0].reshape(-1, lm_inputs[0].shape[-1])[sel].float()
        mlp_ref = mlp1_out[0].reshape(filled.shape).float()
        assert torch.allclose(filled, mlp_ref, atol=5e-2, rtol=1e-2), \
            "注入值应逐位等于 mlp1(视觉交付) —— 两图 token 已进 LLM 输入序列"
        m = min(n1, n2)
        assert not torch.allclose(filled[:m], filled[n1:n1 + m], atol=5e-1, rtol=1e-2), \
            "槽位1 (可见光) 与槽位2 (热成像) 特征应不同"
        # (d) loss 有限
        assert out.loss is not None and torch.isfinite(out.loss)
        print(f"[PASS] 5. 训练链双出 forward: 两段槽位逐位注入 ({n1}+{n2} tokens), "
              f"loss={out.loss.item():.4f} 有限")

        # (e) 反向约束: 双槽位文本 + single_stream_exit=True → 注入失配必须报错
        model_b = _build_tiny_full_model(
            "train", single_stream_exit=True, image_token_index=ctx_id, proj=True)
        model_b.mlp1.load_state_dict(model.mlp1.state_dict())
        raised = False
        try:
            with torch.no_grad():
                model_b(**batch)
        except Exception:
            raised = True
        assert raised, "双槽位文本 + single_stream_exit=True 应注入失配报错 (数据/开关必须配套)"
        print("[PASS] 5b. 反向约束: 双槽位文本 × 路线 B 开关 → 失配报错 (非静默错配)")
    finally:
        train_la.LigerFusedLinearCrossEntropyLoss = saved_liger


# ---------------------------------------------------------------------------
# 6. tiny 全模型 (runtime 链) forward + 三链同步 (CPU)
# ---------------------------------------------------------------------------
def check_6_runtime_chain_dualout():
    from types import SimpleNamespace

    processor = _load_processor()
    ctx_id = processor.tokenizer.convert_tokens_to_ids("<IMG_CONTEXT>")
    model = _build_tiny_full_model(
        "runtime", single_stream_exit=False, image_token_index=ctx_id, proj=True)
    batch = _dual_forward_inputs(model)
    batch.pop("labels")   # runtime 链 LLM 内部前向 (MTP 掩码) 不在本测试范围, 桩替换
    input_ids = batch["input_ids"]
    n1 = int(batch["image_grid_hws"][0][0]) * int(batch["image_grid_hws"][0][1]) // 4
    n2 = int(batch["image_grid_hws"][1][0]) * int(batch["image_grid_hws"][1][1]) // 4

    # LLM 内部 (Qwen2 MTP 掩码路径) 依赖完整 3B 语境, 以捕获桩替换; 视觉出口 →
    # 块消费游标 → mlp1 → 槽位注入均为 runtime 链真实代码 (注入语义与训练链同构,
    # 完整 LLM 前向已在 check_5 训练链端到端覆盖)
    lm_inputs = []

    def _stub_language_model_forward(*args, **kwargs):
        lm_inputs.append(kwargs.get("inputs_embeds"))
        return SimpleNamespace(logits=None, past_key_values=None,
                               hidden_states=None, attentions=None)

    model.language_model.forward = _stub_language_model_forward
    mlp1_out = []
    model.mlp1.register_forward_hook(lambda m, a, o: mlp1_out.append(o))

    with torch.no_grad():
        model(**batch)

    assert mlp1_out[0].shape[0] == n1 + n2, \
        f"runtime 链应交付两图 token: {mlp1_out[0].shape}"
    sel = (input_ids.reshape(-1) == ctx_id)
    assert int(sel.sum()) == n1 + n2
    filled = lm_inputs[0].reshape(-1, lm_inputs[0].shape[-1])[sel].float()
    assert torch.allclose(filled, mlp1_out[0].reshape(filled.shape).float(),
                          atol=5e-2, rtol=1e-2), \
        "runtime 链注入应逐位等于 mlp1(视觉交付)"
    print(f"[PASS] 6. runtime 链双出 forward: 两段槽位逐位注入 ({n1}+{n2} tokens)")

    # 三链同步: utils 链 == LocateAnything-3B remote-code 链
    pairs = [
        ("eaglevl/utils/locany/modeling_vit.py", "LocateAnything-3B/modeling_vit.py"),
        ("eaglevl/utils/locany/modeling_locateanything.py",
         "LocateAnything-3B/modeling_locateanything.py"),
        ("eaglevl/utils/locany/configuration_locateanything.py",
         "LocateAnything-3B/configuration_locateanything.py"),
    ]
    for a, b in pairs:
        ha, hb = _md5(os.path.join(_PROJECT, a)), _md5(os.path.join(_PROJECT, b))
        assert ha == hb, f"三链失同步: {a} != {b}"
    print("[PASS] 6b. 三链同步: utils 链 == LocateAnything-3B remote-code 链 (md5)")


# ---------------------------------------------------------------------------
# 7. 训练入口真实加载序列的顶层镜像一致性 (隐藏 bug 回归, CPU)
#    bug: LocateAnythingConfig.__init__ 只在构造时镜像 vision_config.single_stream_exit
#    到顶层 (configuration_locateanything.py:101); 训练入口 from_pretrained(基座,
#    True) 后【原地改写】vision_config (locany_finetune_magi_stream.py:1568) 不更新
#    顶层 → forward 消费游标 (读 config.single_stream_exit) 残留 True, 视觉出口
#    (读 vision_config) = False → 游标按配对样本消费 1 块 / 视觉交付 2 块 → 双出
#    训练首个 packed batch 注入形状崩溃。
# ---------------------------------------------------------------------------
def check_7_stale_mirror_regression():
    import re

    from eaglevl.model.locany.configuration_locateanything import LocateAnythingConfig
    from eaglevl.model.locany.modeling_locateanything import LocateAnythingForConditionalGeneration
    from eaglevl.model.locany.modeling_qwen2 import Qwen2ForCausalLM
    from transformers import Qwen2Config

    # (a) 源码守卫: 训练入口的镜像同步行必须紧跟 :1568 的原地改写
    entry_src = open(os.path.join(
        _PROJECT, "eaglevl", "train", "locany_finetune_magi_stream.py"),
        encoding="utf-8").read()
    i = entry_src.find(
        "config.vision_config.single_stream_exit = bool(model_args.single_stream_exit)")
    j = entry_src.find(
        "config.single_stream_exit = config.vision_config.single_stream_exit")
    assert 0 <= i < j, "训练入口缺少顶层镜像同步行 (双出训练会首 batch 崩溃, 回归!)"

    # (b) 动态复现真实序列: from_pretrained(基座) → 原地改写 vision_config
    cfg = LocateAnythingConfig.from_pretrained(CKPT)   # 只读 config.json, 不载权重
    assert cfg.vision_config.single_stream_exit is True, "基座默认路线 B"
    assert cfg.single_stream_exit is True
    cfg.vision_config.single_stream_exit = bool(False)   # 模拟 :1568 (不带同步行的旧写法)
    assert cfg.single_stream_exit is True, \
        "构造期镜像不自动跟随 (即 bug 本体); 若此断言失败说明上游已改为 property 等实现"
    assert cfg.single_stream_exit != cfg.vision_config.single_stream_exit

    # tiny 化并按训练路径建模型 (游标=残留 True, 视觉出口=False)
    cfg._attn_implementation = "sdpa"           # 对应训练入口 :1543 的覆写
    cfg.vision_config.hidden_size = 64          # mlp1 维度对齐注入的 tiny vision
    tc = Qwen2Config(vocab_size=152681, hidden_size=64, intermediate_size=128,
                     num_hidden_layers=2, num_attention_heads=4,
                     num_key_value_heads=2, max_position_embeddings=4096,
                     tie_word_embeddings=False)
    tc.architectures = ["Qwen2ForCausalLM"]
    tc._attn_implementation = "sdpa"
    cfg.text_config = tc
    cfg.image_token_index = _load_processor().tokenizer.convert_tokens_to_ids("<IMG_CONTEXT>")
    model = LocateAnythingForConditionalGeneration(
        cfg, vision_model=_build_tiny_vision(False),
        language_model=Qwen2ForCausalLM(tc)).eval().to(torch.bfloat16)
    batch = _dual_forward_inputs(model)
    n1 = int(batch["image_grid_hws"][0][0]) * int(batch["image_grid_hws"][0][1]) // 4
    n2 = int(batch["image_grid_hws"][1][0]) * int(batch["image_grid_hws"][1][1]) // 4

    from eaglevl.model.locany import modeling_locateanything as train_la
    saved_liger = train_la.LigerFusedLinearCrossEntropyLoss
    train_la.LigerFusedLinearCrossEntropyLoss = _PlainCEReplacement
    try:
        # (c) bug 复现: 失配必须崩溃 (不能静默错配)
        raised = False
        try:
            with torch.no_grad():
                model(**batch)
        except Exception:
            raised = True
        assert raised, "残留镜像下双出 forward 应崩溃"
        # (d) 修复 = 训练入口同步行: 顶层镜像跟随 vision_config → 注入恢复
        model.config.single_stream_exit = model.config.vision_config.single_stream_exit
        mlp1_out = []
        model.mlp1.register_forward_hook(lambda m, a, o: mlp1_out.append(o))
        with torch.no_grad():
            out = model(**batch)
        assert mlp1_out[0].shape[0] == n1 + n2 and torch.isfinite(out.loss)
        print(f"[PASS] 7. 顶层镜像回归: 失配→崩溃 (复现), 同步→双出交付 {n1}+{n2} tokens; "
              f"训练入口同步行在位")
    finally:
        train_la.LigerFusedLinearCrossEntropyLoss = saved_liger


# ---------------------------------------------------------------------------
# 8. 推理管线 (CPU 可验部分): worker 槽位自动切换 + 推理时注入 + 评测入口守卫
# ---------------------------------------------------------------------------
def check_8_inference_pipeline():
    from eaglevl.model.locany.modeling_qwen2 import Qwen2Config as TrainQwen2Config  # noqa: F401

    # (a) worker 槽位自动切换决策 (locany_eval_worker_rgbt.py / locany_rec_eval_worker_rgbt.py):
    #     读 AutoConfig(...).vision_config.single_stream_exit → True 单槽位 / False 双槽位前缀
    from transformers import AutoConfig
    cfg_base = AutoConfig.from_pretrained(CKPT, trust_remote_code=True)
    ss_base = bool(getattr(getattr(cfg_base, "vision_config", None),
                           "single_stream_exit", False))
    assert ss_base is True, "基座应为路线 B (True) → 单槽位评测"
    cfg_dual_vision = {"single_stream_exit": False}
    ss_dual = bool(getattr(cfg_dual_vision, "single_stream_exit", False))
    assert ss_dual is False
    for w in ("evaluation/locany_eval_worker_rgbt.py",
              "evaluation/locany_rec_eval_worker_rgbt.py"):
        src = open(os.path.join(_PROJECT, w), encoding="utf-8").read()
        assert "DUAL_QUESTION_PREFIX" in src and 'single_stream=self.single_stream' in src, \
            f"{w} 缺少双槽位自动切换逻辑"
        assert "<image-1>\\n<image-2>" in src, f"{w} 缺少双槽位前缀"

    # (b) runtime 链推理时注入: generate() 的视觉填充发生在内层 LLM 的
    #     image_processing(input_ids, visual_features, image_token_index) ——
    #     用真实函数验证双槽位两段按序填满
    processor = _load_processor()
    ctx_id = processor.tokenizer.convert_tokens_to_ids("<IMG_CONTEXT>")
    model = _build_tiny_full_model(
        "runtime", single_stream_exit=False, image_token_index=ctx_id, proj=True)
    batch = _dual_forward_inputs(model)
    batch.pop("labels", None)
    n1 = int(batch["image_grid_hws"][0][0]) * int(batch["image_grid_hws"][0][1]) // 4
    n2 = int(batch["image_grid_hws"][1][0]) * int(batch["image_grid_hws"][1][1]) // 4
    with torch.no_grad():
        blocks = model.extract_feature(
            batch["pixel_values"], batch["image_grid_hws"],
            image_flags=batch["image_flags"])          # 推理 generate 同款调用 (flags)
        visual_features = model.mlp1(torch.cat(blocks, dim=0))
        input_embeds = model.language_model.model.image_processing(
            batch["input_ids"], visual_features, ctx_id)
    sel = (batch["input_ids"].reshape(-1) == ctx_id)
    assert int(sel.sum()) == n1 + n2, \
        f"推理输入应含两段共 {n1 + n2} 个 IMG_CONTEXT: {int(sel.sum())}"
    filled = input_embeds.reshape(-1, input_embeds.shape[-1])[sel].float()
    assert torch.allclose(filled, visual_features.reshape(filled.shape).float(),
                          atol=5e-2, rtol=1e-2), \
        "推理时注入应逐位等于 mlp1(视觉交付) —— 两图 token 进入推理序列"
    print(f"[PASS] 8. 推理管线: worker 自动切槽 (基座 True→单/双出 False→双), "
          f"generate 注入函数两段按序填满 ({n1}+{n2} tokens)")





# ---------------------------------------------------------------------------
# 9. 评测 compat 封装回归: apply_chat_template 严禁走 Jinja (双图会渲染 4 占位符)
# ---------------------------------------------------------------------------
def check_9_compat_template_regression():
    sys.path.insert(0, os.path.join(_PROJECT, "evaluation"))
    from inference_compat import apply_chat_template
    processor = _load_processor()
    tok = processor.tokenizer
    messages, _, _ = _dual_messages()

    t_dual = apply_chat_template(processor, messages, single_stream=False)
    assert t_dual.count("<image-1>") == 1 and t_dual.count("<image-2>") == 1, \
        "双槽位模式下 compat 封装重复渲染占位符 (回退 Jinja 了?)"
    t_b = apply_chat_template(processor, messages, single_stream=True)
    assert t_b.count("<image-1>") == 1 and t_b.count("<image-2>") == 0, \
        "单槽位模式下 compat 封装未收敛/误渲染"
    print("[PASS] 9. compat 封装: 双槽位 1+1 / 单槽位 1+0, 无 Jinja 重复渲染")


def test_full_suite():
    check_1_config_switch()
    check_2_processor_dual_slot()
    check_3_real_data_dual_slot()
    check_4_vision_delivery()
    check_5_training_chain_dualout()
    check_6_runtime_chain_dualout()
    check_7_stale_mirror_regression()
    check_8_inference_pipeline()
    check_9_compat_template_regression()
    print("\nALL TESTS PASSED — 双进双出 (Route A): LLM 确认拿到两张图的 token "
          "(训练链 + runtime 链 + remote-code 链, 含训练入口镜像同步回归)")


if __name__ == "__main__":
    test_full_suite()
