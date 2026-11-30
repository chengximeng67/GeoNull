# -*- coding: utf-8 -*-
"""ViPT (CVPR'23) 对比基线 (虚拟 Prompt 前缀注入) 验证套件.

任务书定位: 红外特征经浅层 CNN 压缩为虚拟 Prompt Tokens, 拼接到 RGB 图像序列
最前面一起输入 ViT, 出口处丢弃 Prompt; 不改动 ViT 内部结构。纯 ViPT 行
(无 g/v 算子/无门控), Route B 单流存活保持, FA-2 原生。

验收断言:
  1. ViPTPromptCompressor 单元: 输出形状/确定性/官方初始化纪律/网格失配护栏;
  2. 关闭逐位等价: vipt 关闭路径与构建确定性回归 (prompt 模块零构建);
  3. 前缀生效 + 出口剥离: 出口 token 数恢复基线; TIR 块逐位不变; RGB 块被改写;
  4. flag 语义全分支: [1] 单图无前缀 / [0,2] dummy+配对 / [2,2] 多对各自独立 /
     None+2 块推理启发式 / None+1 块安全;
  5. Route B 端到端: 交付 1 块 (TIR 销毁), prompt 经编码器后改写 RGB 流;
  6. cu_seqlens/rope 增广形状合法性;
  7. 梯度连通: 配对步压缩器有梯度; 无配对步零梯度不报错;
  8. FA2 vs SDPA 回退等价 (开启前缀的段内);
  9. 初始化分派纪律 (_init_weights 命中压缩器 → 生产初始化, 幂等);
 10. 互斥护栏: vipt × spatial_alignment / projection_alignment 全方向;
 11. lr_scale 子组: vipt_prompt 键生效/缺省回退;
 12. 训练参数接线: ModelArguments 默认值与 config 持久化;
 13. 三链逐位同步 (md5 + AST 双重校验)。

执行: pytest tests/test_vipt_prompt.py -v  或 python tests/test_vipt_prompt.py
"""
import ast
import hashlib
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

_PROJECT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")

D = 1152
H_P, W_P = 8, 10  # 小网格, 单测提速 (patch 14)
N_TOK = H_P * W_P
P_GRID = 8
P2 = P_GRID * P_GRID


def _md5(path):
    with open(path, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()


def _device_dtype():
    if torch.cuda.is_available():
        return (torch.device("cuda"),
                torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16)
    return torch.device("cpu"), torch.float32


_BLOCK_CFG = {
    "num_heads": 16,
    "hidden_dim": D,
    "mlp_dim": 4304,
    "activation": None,   # 由 _build_encoder 内填充 (PytorchGELUTanh)
    "attn_bias": True,
    # 生产实现 (FA2 varlen 段隔离; CPU 无 FA2 时回退 sdpa, 段语义同为正确掩码;
    # 不可用 eager —— 上游 eager_attention 的 bool mask 是 += 加权而非 -inf, 段间泄漏)
    "attn_implementation": "flash_attention_2",
}


def _build_encoder(vipt: bool, num_layers: int = 2, device=None, dtype=None, seed=1234):
    import eaglevl.model.moon_vit.modeling_vit as mv
    from eaglevl.model.moon_vit.modeling_vit import MoonVitEncoder

    torch.manual_seed(seed)
    cfg = dict(_BLOCK_CFG)
    cfg["activation"] = mv.PytorchGELUTanh()
    if device is None or (isinstance(device, torch.device) and device.type == "cpu"):
        # CPU/fp32: FA2 有 bf16/fp16 dtype 断言, 降级 sdpa (段隔离语义相同)
        cfg["attn_implementation"] = "sdpa"
    enc = MoonVitEncoder(
        hidden_dim=D, num_layers=num_layers, block_cfg=cfg,
        spatial_alignment=None,
        vipt_prompt=({"enable": True, "prompt_grid": P_GRID,
                      "hide_channel": 8, "smooth": True} if vipt else None),
    )
    enc.gradient_checkpointing = False
    if device is not None:
        enc = enc.to(device=device, dtype=dtype)
    return enc.eval()


def _rand_inputs(device, dtype, n_blocks=2):
    px = torch.randn(n_blocks * N_TOK, 3, 14, 14, device=device, dtype=dtype)
    grid = torch.tensor([[H_P, W_P]] * n_blocks, device=device)
    return px, grid


# ---------------------------------------------------------------------------
# 1. ViPTPromptCompressor 单元 (纯 CPU)
# ---------------------------------------------------------------------------
def check_1_compressor_unit():
    from eaglevl.model.moon_vit.modeling_vit import ViPTPromptCompressor

    comp = ViPTPromptCompressor(hidden_dim=D, prompt_grid=P_GRID, hide_channel=8,
                                smooth=True)
    torch.manual_seed(0)
    tgt = torch.randn(N_TOK, D)
    out = comp(tgt, torch.tensor([H_P, W_P]))
    assert out.shape == (P2, D), out.shape
    # 确定性: 同输入两次前向逐位一致
    assert torch.equal(out, comp(tgt, torch.tensor([H_P, W_P])))
    # 官方初始化纪律: Fovea smooth=10.0, LN=ones/zeros, conv 权重非零 (xavier)
    assert float(comp.fovea.smooth) == 10.0, float(comp.fovea.smooth)
    assert torch.all(comp.norm.weight == 1) and torch.all(comp.norm.bias == 0)
    assert comp.conv0_0.weight.abs().sum() > 0 and comp.conv1x1.weight.abs().sum() > 0
    # 网格失配护栏
    try:
        comp(torch.randn(N_TOK + 1, D), torch.tensor([H_P, W_P]))
        raise AssertionError("grid/token 数失配应 raise")
    except ValueError:
        pass
    # 非平滑模式
    comp_ns = ViPTPromptCompressor(hidden_dim=D, prompt_grid=4, hide_channel=8,
                                   smooth=False)
    assert not hasattr(comp_ns.fovea, "smooth") or not comp_ns.fovea.use_smooth
    assert comp_ns(torch.randn(N_TOK, D), torch.tensor([H_P, W_P])).shape == (16, D)
    print("[PASS] 1. 压缩器单元: 形状/确定性/官方初始化/失配护栏/非平滑模式")


# ---------------------------------------------------------------------------
# 2. 关闭逐位等价 + 构建确定性 (纯 CPU, 2 层小编码器)
# ---------------------------------------------------------------------------
def check_2_disabled_equivalence():
    enc_a = _build_encoder(vipt=False)
    enc_b = _build_encoder(vipt=False, seed=1234)
    # 构建确定性: 同种子两次构建 state_dict 逐位一致 (关闭路径回归基线)
    sa, sb = enc_a.state_dict(), enc_b.state_dict()
    assert set(sa) == set(sb) and all(torch.equal(sa[k], sb[k]) for k in sa)
    # vipt 关闭 → 零构建
    assert enc_a.vipt_prompt is None and enc_a.vipt_prompt_grid is None

    enc_c = _build_encoder(vipt=False, seed=4321)
    x = torch.randn(2 * N_TOK, D)
    grid = torch.tensor([[H_P, W_P]] * 2)
    flags = torch.tensor([2])
    with torch.no_grad():
        oa = enc_a(x, grid, image_flags=flags)
        oc = enc_c(x, grid, image_flags=flags)
    assert oa.shape == oc.shape == (2 * N_TOK, D)
    # 关闭路径不依赖 prompt 模块: 前缀函数返回 None
    assert enc_a._prepend_vipt_prompts(x, grid, flags) is None
    # 开启构建: prompt 模块存在, 27 层外的编码器主干权重不受影响
    enc_on = _build_encoder(vipt=True, seed=1234)
    assert enc_on.vipt_prompt is not None and enc_on.vipt_prompt.num_prompt_tokens == P2
    sa_on = enc_on.state_dict()
    shared = [k for k in sa if k in sa_on]
    assert len(shared) == len(sa), "开启 ViPT 不得改变既有参数键集合"
    assert all(torch.equal(sa[k], sa_on[k]) for k in shared), \
        "开启 ViPT 不得改变既有参数初始值"
    print("[PASS] 2. 关闭逐位等价 (零构建/构建确定性), 开启不扰动既有参数")


# ---------------------------------------------------------------------------
# 3. 前缀生效 + 出口剥离 (GPU 优先, CPU 回退)
# ---------------------------------------------------------------------------
def _reseed_prompt_content(enc, seed=999):
    """测试专用干预: 仅重置压缩器 conv0_0 → prompt 内容改变, 而序列长度/形状/
    FA2 调度完全不变 (pre-norm 的逐行 LN 使幅度放大无效, 只有方向变化可生效)。"""
    import torch.nn as nn

    torch.manual_seed(seed)
    with torch.no_grad():
        nn.init.xavier_uniform_(enc.vipt_prompt.conv0_0.weight)


def check_3_prefix_and_strip():
    """判别设计 (无浮点噪声): 同一模型两次前向, 仅 prompt 内容不同 ——
    序列总长相等 → FA2 varlen 调度逐位一致 → TIR 行逐位一致 (段隔离证明),
    RGB 行必然不同 (prompt 因果效应证明)。"""
    device, dtype = _device_dtype()
    enc = _build_encoder(vipt=True, device=device, dtype=dtype)

    torch.manual_seed(0)
    x = torch.randn(2 * N_TOK, D, device=device, dtype=dtype)
    grid = torch.tensor([[H_P, W_P]] * 2, device=device)
    flags = torch.tensor([2], device=device)
    with torch.no_grad():
        out_a = enc(x, grid, image_flags=flags)
    _reseed_prompt_content(enc)
    with torch.no_grad():
        out_b = enc(x, grid, image_flags=flags)
    assert out_a.shape == out_b.shape == (2 * N_TOK, D), \
        (out_a.shape, out_b.shape)  # 出口剥离恢复基线布局 (token 数与基线一致)
    # TIR 块逐位不变: 独立注意力段, prompt 内容不影响 (同形状 → 无调度噪声)
    assert torch.equal(out_a[N_TOK:], out_b[N_TOK:]), "TIR 块必须逐位不变"
    # RGB 块因果改写: prompt 内容变化 → RGB 流变化 (前缀真实参与段内注意力)
    assert not torch.equal(out_a[:N_TOK], out_b[:N_TOK]), \
        "RGB 块必须随 prompt 内容变化 (前缀生效证据)"
    # 无配对样本 (单图): 无 prompt 注入 → 与压缩器状态无关, 逐位一致
    x1 = torch.randn(N_TOK, D, device=device, dtype=dtype)
    grid1 = torch.tensor([[H_P, W_P]], device=device)
    with torch.no_grad():
        o1_a = enc(x1, grid1, image_flags=torch.tensor([1], device=device))
    _reseed_prompt_content(enc, seed=555)
    with torch.no_grad():
        o1_b = enc(x1, grid1, image_flags=torch.tensor([1], device=device))
    assert torch.equal(o1_a, o1_b), "单图 (flag=1) 不得注入 prompt"
    print("[PASS] 3. 前缀生效 + 出口剥离: token 数恢复基线, TIR 逐位不变, RGB 随 prompt 内容因果变化")


# ---------------------------------------------------------------------------
# 4. flag 语义全分支 (GPU 优先)
# ---------------------------------------------------------------------------
def check_4_flag_semantics():
    """判别设计同 check_3: 同一 ViPT 模型两次前向 (仅 prompt 内容不同) ——
    不受 prompt 影响的块必须逐位一致, 受 prompt 影响的 RGB 块必须变化。"""
    device, dtype = _device_dtype()
    enc = _build_encoder(vipt=True, device=device, dtype=dtype)

    def blocks_of(flags_list, grids, seed=7):
        torch.manual_seed(seed)
        total = sum(g[0] * g[1] for g in grids)
        x = torch.randn(total, D, device=device, dtype=dtype)
        grid = torch.tensor(grids, device=device)
        flags = (None if flags_list is None
                 else torch.tensor(flags_list, device=device))
        with torch.no_grad():
            out = enc(x, grid, image_flags=flags)
        return out

    # [0, 2] dummy + 配对: dummy 块与配对 TIR 块逐位不变, 配对 RGB 块因果变化
    grids = [[2, 2], [H_P, W_P], [H_P, W_P]]
    o_a = blocks_of([0, 2], grids)
    _reseed_prompt_content(enc, seed=101)
    o_b = blocks_of([0, 2], grids)
    assert o_a.shape == o_b.shape == (4 + 2 * N_TOK, D)
    assert torch.equal(o_a[:4], o_b[:4]), "dummy 块必须逐位不变"
    assert torch.equal(o_a[4 + N_TOK:], o_b[4 + N_TOK:]), "配对 TIR 块必须逐位不变"
    assert not torch.equal(o_a[4:4 + N_TOK], o_b[4:4 + N_TOK]), \
        "配对 RGB 块必须随 prompt 内容因果变化"

    # [2, 2] 多对打包: 出口布局 [RGB0; TIR0; RGB1; TIR1] ——
    # 两个 TIR 块逐位不变, 两个 RGB 块各自因果变化
    o_a = blocks_of([2, 2], [[H_P, W_P]] * 4)
    _reseed_prompt_content(enc, seed=102)
    o_b = blocks_of([2, 2], [[H_P, W_P]] * 4)
    assert o_a.shape == o_b.shape == (4 * N_TOK, D)
    assert torch.equal(o_a[N_TOK:2 * N_TOK], o_b[N_TOK:2 * N_TOK]), \
        "TIR0 必须逐位不变"
    assert torch.equal(o_a[3 * N_TOK:], o_b[3 * N_TOK:]), "TIR1 必须逐位不变"
    assert not torch.equal(o_a[:N_TOK], o_b[:N_TOK]), "第一对 RGB 必须因果变化"
    assert not torch.equal(o_a[2 * N_TOK:3 * N_TOK], o_b[2 * N_TOK:3 * N_TOK]), \
        "第二对 RGB 必须因果变化"

    # None + 2 块: 推理启发式 (视为单对) → prompt 注入 → RGB 因果变化
    a = blocks_of(None, [[H_P, W_P]] * 2, seed=9)
    _reseed_prompt_content(enc, seed=103)
    b = blocks_of(None, [[H_P, W_P]] * 2, seed=9)
    assert not torch.equal(a[:N_TOK], b[:N_TOK]), "None+2 块启发式应注入 prompt"
    assert torch.equal(a[N_TOK:], b[N_TOK:]), "None+2 块的 TIR 行必须逐位不变"

    # None + 1 块: 无配对 → 无 prompt → 与压缩器状态无关, 逐位一致
    a = blocks_of(None, [[H_P, W_P]], seed=10)
    _reseed_prompt_content(enc, seed=104)
    b = blocks_of(None, [[H_P, W_P]], seed=10)
    assert torch.equal(a, b), "None+1 块不得注入 prompt"
    print("[PASS] 4. flag 语义: [0,2]/[2,2]/None+2/None+1 全分支正确")


# ---------------------------------------------------------------------------
# 5. Route B 端到端 (GPU 优先): MoonVitPretrainedModel + patch_merger
# ---------------------------------------------------------------------------
def _build_model(vipt: bool, device, dtype, seed=11):
    from eaglevl.model.moon_vit.modeling_vit import MoonViTConfig, MoonVitPretrainedModel

    torch.manual_seed(seed)
    cfg = MoonViTConfig(hidden_size=D, num_hidden_layers=2, num_attention_heads=16,
                        intermediate_size=4304, patch_size=14, init_pos_emb_height=64,
                        init_pos_emb_width=64, merge_kernel_size=(2, 2),
                        single_stream_exit=True,
                        vipt_prompt=({"enable": True, "prompt_grid": P_GRID,
                                      "hide_channel": 8, "smooth": True} if vipt else None))
    if device.type == "cpu":
        cfg._attn_implementation = "sdpa"
    else:
        cfg._attn_implementation = "flash_attention_2"
    model = MoonVitPretrainedModel(cfg).to(device=device, dtype=dtype)
    return model.eval()


def check_5_route_b_end_to_end():
    device, dtype = _device_dtype()
    m_off = _build_model(vipt=False, device=device, dtype=dtype)
    m_on = _build_model(vipt=True, device=device, dtype=dtype, seed=11)
    # 共享主干权重 (vipt 模块除外): off 的全部键必须被 on 接受
    sd = m_off.state_dict()
    missing, unexpected = m_on.load_state_dict(sd, strict=False)
    assert not unexpected, f"意外键: {unexpected}"
    assert all("vipt_prompt" in k for k in missing), f"缺失键应全为 vipt 模块: {missing[:3]}"

    px, grid = _rand_inputs(device, dtype, n_blocks=2)
    flags = torch.tensor([2], device=device)
    with torch.no_grad():
        out_a = m_on(px, grid, image_flags=flags)
    _reseed_prompt_content(m_on.encoder, seed=111)  # MoonVitPretrainedModel 自身即 vision model
    with torch.no_grad():
        out_b = m_on(px, grid, image_flags=flags)
    assert isinstance(out_a, list) and len(out_a) == 1, "Route B 应交付 1 块"
    assert isinstance(out_b, list) and len(out_b) == 1
    assert out_a[0].shape == out_b[0].shape == (N_TOK // 4, 4 * D), \
        (out_a[0].shape, out_b[0].shape)  # 交付布局与基线一致 (TIR 销毁 + prompt 剥离)
    assert not torch.equal(out_a[0], out_b[0]), \
        "prompt 内容变化必须因果改写交付特征 (穿过整条 ViT→patch_merger 链路)"
    # Route B 行为回归: 与关闭模型同样只交付 1 块、形状一致
    with torch.no_grad():
        out_off = m_off(px, grid, image_flags=flags)
    assert len(out_off) == 1 and out_off[0].shape == out_a[0].shape
    print("[PASS] 5. Route B 端到端: 交付 1 块, 布局与基线一致, prompt 穿链改写交付特征")


# ---------------------------------------------------------------------------
# 6. cu_seqlens/rope 增广形状合法性 (纯 CPU)
# ---------------------------------------------------------------------------
def check_6_cu_rope_shapes():
    enc = _build_encoder(vipt=True)
    grid = torch.tensor([[H_P, W_P]] * 2)
    prefix_lens = torch.tensor([P2, 0], dtype=torch.long)

    freqs = enc._get_freqs_cis_with_prefix(grid, prefix_lens)
    assert freqs.shape == (P2 + 2 * N_TOK, freqs.shape[-1]), freqs.shape
    # 无前缀时与原 get_freqs_cis 逐位一致
    freqs_ref = enc.rope_2d.get_freqs_cis(grid_hws=grid)
    freqs_off = enc._get_freqs_cis_with_prefix(grid, None)
    assert torch.equal(freqs_ref, freqs_off)

    # 剥离掩码: 增广序列 (前缀拼在 RGB 块头部) 剥离后行序恢复
    seg = torch.arange(2 * N_TOK).float().unsqueeze(1)          # (2N, 1) 行号即内容
    aug = torch.cat([torch.full((P2, 1), -1.0), seg[:N_TOK], seg[N_TOK:]], dim=0)
    aug_cu = torch.tensor([0, N_TOK + P2, 2 * N_TOK + P2], dtype=torch.int32)
    stripped = enc._strip_vipt_prompts(aug, aug_cu, prefix_lens)
    assert torch.equal(stripped, seg), "剥离后必须恢复原始行序"
    print("[PASS] 6. cu/rope 增广形状合法, 剥离掩码恢复原始行序")


# ---------------------------------------------------------------------------
# 7. 梯度连通 (GPU 优先)
# ---------------------------------------------------------------------------
def check_7_gradient_flow():
    device, dtype = _device_dtype()
    enc = _build_encoder(vipt=True, num_layers=1, device=device, dtype=dtype)
    enc.train()

    # 配对步: 压缩器全参数有非零梯度
    x = torch.randn(2 * N_TOK, D, device=device, dtype=dtype)
    grid = torch.tensor([[H_P, W_P]] * 2, device=device)
    out = enc(x, grid, image_flags=torch.tensor([2], device=device))
    out.sum().backward()
    grads = {n: p.grad for n, p in enc.vipt_prompt.named_parameters()}
    assert all(g is not None for g in grads.values()), f"存在未收到梯度的参数: {grads}"
    assert all(g.abs().sum() > 0 for g in grads.values()), "存在全零梯度"
    enc.zero_grad(set_to_none=True)

    # 无配对步: 压缩器无前向 → 梯度为 None (零参与), 不报错
    x1 = torch.randn(N_TOK, D, device=device, dtype=dtype)
    grid1 = torch.tensor([[H_P, W_P]], device=device)
    out = enc(x1, grid1, image_flags=torch.tensor([1], device=device))
    out.sum().backward()
    grads = {n: p.grad for n, p in enc.vipt_prompt.named_parameters()}
    assert all(g is None or g.abs().sum() == 0 for g in grads.values()), \
        f"无配对步压缩器不得收到梯度: {grads}"
    print("[PASS] 7. 梯度连通: 配对步全参数非零梯度, 无配对步零参与不报错")


# ---------------------------------------------------------------------------
# 8. FA2 vs SDPA 等价 (GPU 优先, 开启前缀段内)
# ---------------------------------------------------------------------------
def check_8_fa2_sdpa_equivalence():
    device, dtype = _device_dtype()
    if device.type != "cuda":
        print("[SKIP] 8. 无 CUDA, 跳过 FA2/SDPA 等价 (CPU 已走 sdpa 回退路径)")
        return
    import eaglevl.model.moon_vit.modeling_vit as mv
    from eaglevl.model.moon_vit.modeling_vit import MoonVitEncoder

    cfg = dict(_BLOCK_CFG)
    cfg["activation"] = mv.PytorchGELUTanh()
    outs = {}
    for impl in ("flash_attention_2", "sdpa"):
        torch.manual_seed(77)
        enc = MoonVitEncoder(hidden_dim=D, num_layers=1, block_cfg=cfg,
                             spatial_alignment=None,
                             vipt_prompt={"enable": True, "prompt_grid": P_GRID,
                                          "hide_channel": 8, "smooth": True})
        enc.gradient_checkpointing = False
        enc.blocks[0].attn_implementation = impl
        enc = enc.to(device=device, dtype=dtype).eval()
        x = torch.randn(2 * N_TOK, D, device=device, dtype=dtype)
        grid = torch.tensor([[H_P, W_P]] * 2, device=device)
        with torch.no_grad():
            outs[impl] = enc(x, grid, image_flags=torch.tensor([2], device=device))
    diff = (outs["flash_attention_2"] - outs["sdpa"]).abs().max().item()
    # 整层编码器 (残差 + MLP 放大) 的 bf16 内核级差异; 单算子口径见
    # test_spatial_alignment (1.5e-3), 此处为其 ~64 倍整层口径
    assert diff < 1e-1, f"FA2 与 SDPA 前缀段输出差异过大: {diff}"
    print(f"[PASS] 8. FA2 vs SDPA 等价 (整层 bf16, max diff={diff:.2e} < 1e-1)")


# ---------------------------------------------------------------------------
# 9. 初始化分派纪律 (容器恢复生产初始化 + 子层回调命中, meta 物化路径关键)
# ---------------------------------------------------------------------------
def check_9_init_dispatch():
    from eaglevl.model.moon_vit.modeling_vit import MoonVitPretrainedModel, ViPTPromptCompressor

    inst = MoonVitPretrainedModel.__new__(MoonVitPretrainedModel)
    comp = ViPTPromptCompressor(hidden_dim=D, prompt_grid=P_GRID)
    # 人为破坏后经 _init_weights (容器分派 → _reset_parameters) 恢复设计初始化
    with torch.no_grad():
        comp.fovea.smooth.fill_(99.0)
        comp.norm.weight.fill_(0.0)
        comp.conv1x1.bias.fill_(5.0)
    MoonVitPretrainedModel._init_weights(inst, comp)
    assert float(comp.fovea.smooth) == 10.0
    assert torch.all(comp.norm.weight == 1) and torch.all(comp.norm.bias == 0)
    assert torch.all(comp.conv1x1.bias == 0)
    # 子层分派 (meta 物化路径的关键): conv 命中 _vipt_conv_init 回调 →
    # xavier 权重 (std≈0.059, 区别于基类 std=0.02 重置) + 零 bias
    with torch.no_grad():
        comp.conv0_0.weight.fill_(0.123)
        comp.conv0_0.bias.fill_(0.456)
    MoonVitPretrainedModel._init_weights(inst, comp.conv0_0)
    assert torch.all(comp.conv0_0.bias == 0), "回调必须零置 bias"
    w_std = comp.conv0_0.weight.std().item()
    assert 0.04 < w_std < 0.08, f"回调应为 xavier (std≈0.059), 实测 {w_std:.4f}"
    # 完整遍历语义: 容器 + 全部子层走一遍后设计值仍成立 (模拟 HF apply 顺序)
    MoonVitPretrainedModel._init_weights(inst, comp)
    for m in (comp.pool, comp.conv0_0, comp.conv0_1, comp.fovea, comp.conv1x1, comp.norm):
        MoonVitPretrainedModel._init_weights(inst, m)
    assert float(comp.fovea.smooth) == 10.0
    assert torch.all(comp.norm.weight == 1) and torch.all(comp.norm.bias == 0)
    for m in (comp.conv0_0, comp.conv0_1, comp.conv1x1):
        assert torch.all(m.bias == 0)
        assert 0.04 < m.weight.std().item() < 0.08
    print("[PASS] 9. 初始化分派: 容器恢复生产初始化, 子层命中回调 (xavier+零 bias)")


# ---------------------------------------------------------------------------
# 10. 互斥护栏全方向 (纯 CPU)
# ---------------------------------------------------------------------------
def check_10_mutual_exclusion():
    from eaglevl.model.moon_vit.modeling_vit import MoonViTConfig, MoonVitPretrainedModel

    def _tiny_cfg(**kw):
        return MoonViTConfig(hidden_size=D, num_hidden_layers=1, num_attention_heads=16,
                             intermediate_size=4304, patch_size=14,
                             merge_kernel_size=(2, 2), **kw)

    # vipt + spatial (config 级) → 构造即 raise
    try:
        MoonVitPretrainedModel(_tiny_cfg(
            spatial_alignment={"enable": True},
            vipt_prompt={"enable": True}))
        raise AssertionError("vipt×spatial 应 raise")
    except ValueError:
        pass
    # vipt + projection (config 级)
    try:
        MoonVitPretrainedModel(_tiny_cfg(
            projection_alignment={"enable": True, "n_blocks": 1},
            vipt_prompt={"enable": True}))
        raise AssertionError("vipt×projection 应 raise")
    except ValueError:
        pass
    # 动态入口互方向
    m = MoonVitPretrainedModel(_tiny_cfg(vipt_prompt={"enable": True}))
    try:
        m.enable_spatial_alignment()
        raise AssertionError("vipt 已开时 enable_spatial_alignment 应 raise")
    except ValueError:
        pass
    try:
        m.enable_projection_alignment(n_blocks=1)
        raise AssertionError("vipt 已开时 enable_projection_alignment 应 raise")
    except ValueError:
        pass
    m2 = MoonVitPretrainedModel(_tiny_cfg(spatial_alignment={"enable": True}))
    try:
        m2.enable_vipt_prompt()
        raise AssertionError("spatial 已开时 enable_vipt_prompt 应 raise")
    except ValueError:
        pass
    m3 = MoonVitPretrainedModel(_tiny_cfg(projection_alignment={"enable": True, "n_blocks": 1}))
    try:
        m3.enable_vipt_prompt()
        raise AssertionError("projection 已开时 enable_vipt_prompt 应 raise")
    except ValueError:
        pass
    print("[PASS] 10. 互斥护栏: config 级与动态入口全方向 raise")


# ---------------------------------------------------------------------------
# 11. lr_scale 子组 (纯 CPU)
# ---------------------------------------------------------------------------
def check_11_lr_scale_subgroup():
    from eaglevl.train.trainer_monkey_patch import build_lr_groups

    named = [
        ("vision_model.encoder.vipt_prompt.conv0_0.weight", torch.nn.Parameter(torch.zeros(1))),
        ("vision_model.encoder.vipt_prompt.fovea.smooth", torch.nn.Parameter(torch.zeros(1))),
        ("vision_model.encoder.blocks.0.wqkv.weight", torch.nn.Parameter(torch.zeros(1))),
        ("mlp1.0.weight", torch.nn.Parameter(torch.zeros(1))),
    ]
    for p in named:
        p[1].requires_grad_(True)

    groups = build_lr_groups(list(named), base_lr=1e-5,
                             lr_scale={"vision_model": 1.0, "llm": 1.0, "mlp": 1.0,
                                       "vipt_prompt": 10.0},
                             decay_set=set(), weight_decay=0.01)
    lr_by_key = {}
    for gk, g in groups:
        lr_by_key.setdefault(gk[0], g["lr"])
    assert abs(lr_by_key["vipt_prompt"] - 1e-4) < 1e-12, lr_by_key
    assert abs(lr_by_key["vision"] - 1e-5) < 1e-12, lr_by_key
    assert abs(lr_by_key["mlp"] - 1e-5) < 1e-12, lr_by_key
    # 缺省回退 1.0
    groups = build_lr_groups(list(named), base_lr=1e-5,
                             lr_scale={"vision_model": 1.0, "llm": 1.0, "mlp": 1.0},
                             decay_set=set(), weight_decay=0.01)
    for gk, g in groups:
        if gk[0] == "vipt_prompt":
            assert abs(g["lr"] - 1e-5) < 1e-12, f"缺省应回退 1.0: {g['lr']}"
            break
    else:
        raise AssertionError("vipt_prompt 参数应成组")
    print("[PASS] 11. lr_scale 子组: vipt_prompt 10× 生效, 缺省回退 1.0")


# ---------------------------------------------------------------------------
# 12. 训练参数接线 + config 持久化 (纯 CPU)
# ---------------------------------------------------------------------------
def check_12_args_and_config():
    from eaglevl.train.arguments import ModelArguments
    from eaglevl.model.moon_vit.modeling_vit import MoonViTConfig

    args = ModelArguments()
    assert args.enable_vipt_prompt is False
    assert args.vipt_prompt_grid == 8 and args.vipt_hide_channel == 8
    assert args.vipt_smooth is True
    # config 持久化往返 (trust_remote_code 激活依赖此键)
    cfg = MoonViTConfig(vipt_prompt={"enable": True, "prompt_grid": 8,
                                     "hide_channel": 8, "smooth": True})
    assert cfg.to_dict()["vipt_prompt"]["enable"] is True
    cfg_off = MoonViTConfig()
    assert cfg_off.vipt_prompt is None
    print("[PASS] 12. 参数默认值与 config 持久化往返正确")


# ---------------------------------------------------------------------------
# 13. 三链逐位同步 (md5 + AST 双重校验)
# ---------------------------------------------------------------------------
def check_13_three_chain_sync():
    files = [
        "eaglevl/model/moon_vit/modeling_vit.py",
        "eaglevl/utils/locany/modeling_vit.py",
        "LocateAnything-3B/modeling_vit.py",
    ]
    bodies, trees = set(), set()
    for f in files:
        src = open(os.path.join(_PROJECT, f), "rb").read()
        bodies.add(hashlib.md5(src).hexdigest())
        trees.add(hashlib.md5(ast.dump(ast.parse(src.decode())).encode()).hexdigest())
    assert len(bodies) == 1, f"三链 md5 不一致: {bodies}"
    assert len(trees) == 1, f"三链 AST 不一致: {trees}"
    # ViPT 关键符号必须在统一文件中
    src = open(os.path.join(_PROJECT, files[0])).read()
    for marker in ("class Fovea", "class ViPTPromptCompressor",
                   "def _prepend_vipt_prompts", "def _strip_vipt_prompts",
                   "def enable_vipt_prompt", "vipt_prompt: Optional[dict] = None"):
        assert marker in src, f"统一文件缺少 {marker!r}"
    print("[PASS] 13. 三链逐位同步: md5 + AST 双重校验, ViPT 符号齐全")


def test_full_suite():
    check_1_compressor_unit()
    check_2_disabled_equivalence()
    check_6_cu_rope_shapes()
    check_9_init_dispatch()
    check_10_mutual_exclusion()
    check_11_lr_scale_subgroup()
    check_12_args_and_config()
    check_13_three_chain_sync()
    device, dtype = _device_dtype()
    check_3_prefix_and_strip()
    check_4_flag_semantics()
    check_5_route_b_end_to_end()
    check_7_gradient_flow()
    check_8_fa2_sdpa_equivalence()
    print("\nALL TESTS PASSED — ViPT (CVPR'23) 对比基线三链验证通过")


if __name__ == "__main__":
    test_full_suite()
