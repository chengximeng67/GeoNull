#!/usr/bin/env bash
# 仓库根: 自动向上查找 pyproject.toml (可用 REPO_ROOT 覆盖)
if [ -z "${REPO_ROOT:-}" ]; then
    REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
    while [ ! -f "${REPO_ROOT}/pyproject.toml" ] && [ "${REPO_ROOT}" != "/" ]; do
        REPO_ROOT="$(dirname "${REPO_ROOT}")"
    done
    export REPO_ROOT
fi
# ============================================================================
# 双进双出 (Route A) 对照实验训练脚本 —— 本仓
#
# 实验定义 (对照 10 格实验 #1 proj_gv 双进单出, 见《正式实验10格_训练管线交底书.md》):
#   唯一改动 = --single_stream_exit False: proj 侧交叉注意力 (proj+g算子+v算子)
#   照常在 ViT 出口把 TIR 能量写入 RGB 行, 但 TIR token 不再销毁, 而是连同融合后
#   的 RGB token 一起全量交付 LLM (文本双槽位 <image-1>\\n<image-2>)。
#   → 验证 "热成像同时送进 LLM" 相对 "融合后单出" 是否增益, 即 proj 侧
#     交叉注意力的有效性。
#   其余口径与 proj_gv 双进单出逐项一致: ViT 侧算子关, 投影层开 (g=1, v=1,
#   identity 冷启动), LR 串含 proj_* 键, 800 steps / bs4×ga8 / seed42。
#
# 用法:
#   bash shell/train_mm_rgbt_alignment.sh              # 正式训练 (800 steps)
#   SMOKE=1 bash shell/train_mm_rgbt_alignment.sh      # 1-step 闭环冒烟验证 (需 GPU)
# ============================================================================
set -xeuo pipefail

SMOKE="${SMOKE:-0}"

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
VRAM_THRESHOLD_MIB=30000
CHECK_INTERVAL=60
REQUIRED_CHECKS=1

if [ "${SMOKE}" != "1" ]; then
    echo "Will check GPU VRAM every ${CHECK_INTERVAL}s."
    echo "Waiting until all visible GPUs are below ${VRAM_THRESHOLD_MIB} MiB for ${REQUIRED_CHECKS} consecutive checks..."

    consecutive_checks=0
    while [ "${consecutive_checks}" -lt "${REQUIRED_CHECKS}" ]; do
        all_ok=1
        IFS=',' read -r -a gpu_ids <<< "${CUDA_VISIBLE_DEVICES}"
        for gpu_id in "${gpu_ids[@]}"; do
            used_mib_str=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "${gpu_id}" 2>/dev/null || true)
            if [[ ! "${used_mib_str}" =~ ^[0-9]+$ ]]; then
                echo "Failed to query GPU ${gpu_id} memory usage: '${used_mib_str}'"
                all_ok=0
                break
            fi
            used_mib="${used_mib_str}"
            if [ "${used_mib}" -ge "${VRAM_THRESHOLD_MIB}" ]; then
                echo "GPU ${gpu_id} memory is ${used_mib} MiB (>= ${VRAM_THRESHOLD_MIB} MiB)."
                all_ok=0
                break
            fi
        done

        if [ "${all_ok}" -eq 1 ]; then
            consecutive_checks=$((consecutive_checks + 1))
            echo "Check passed (${consecutive_checks}/${REQUIRED_CHECKS}): all visible GPUs are below ${VRAM_THRESHOLD_MIB} MiB."
        else
            consecutive_checks=0
            echo "Check failed. Resetting counter."
        fi

        if [ "${consecutive_checks}" -lt "${REQUIRED_CHECKS}" ]; then
            echo "Sleeping ${CHECK_INTERVAL}s before next check..."
            sleep "${CHECK_INTERVAL}"
        fi
    done
fi

echo "VRAM condition satisfied. Starting training..."

# 运行环境: 设置 CONDA_SH (conda.sh 路径) 与 CONDA_ENV 即可自动激活

if [ -n "${CONDA_SH:-}" ] && [ -f "${CONDA_SH}" ]; then source "${CONDA_SH}"; fi
if [ -n "${CONDA_ENV:-}" ]; then conda activate "${CONDA_ENV}"; fi
cd "${REPO_ROOT}"
# 本仓代码优先: conda env 的 editable 安装已指向本仓, PYTHONPATH 兜底双保险
export PYTHONPATH="${PWD}:${PYTHONPATH:-}"

# 数据集再生成默认关闭 (双槽位 jsonl 已就绪); 需要 regenerate 时: REGEN_DATA=1
# (build_det_rec_dataset.py 默认即 Route A 双槽位模式, 1x + seed42, 输出本仓 locany_recipe/)
if [ "${REGEN_DATA:-0}" = "1" ]; then
    python3 locany_recipe/build_det_rec_dataset.py
fi

export NCCL_DEBUG=INFO
export TOKENIZERS_PARALLELISM=true
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

NNODES=1
NODE_RANK=0
MASTER_ADDR=localhost

# ---------------- 路径 ----------------
MODEL_PATH="${MODEL_PATH:-${REPO_ROOT}/LocateAnything-3B}"
# 双进双出 (Route A): det+rec 混合双槽位训练集 (<image-1>\n<image-2>, 绝对像素
# 坐标, 1x, seed42), 由 locany_recipe/build_det_rec_dataset.py 默认模式生成;
# 与双进单出用的 _ss 数据逐行对应 (仅前缀多 <image-2>), 受控对比
META_PATH="${META_PATH:-${REPO_ROOT}/locany_recipe/rgbt_det_rec_1x_recipe.json}"

if [ "${SMOKE}" = "1" ]; then
    OUTPUT_DIR="${SMOKE_OUTPUT_DIR:-${REPO_ROOT}/outputs/train_mm_rgbt_alignment_smoke}"
    RUN_NAME="${RUN_NAME:-train_dual_rgbt_alignment_dualout_smoke}"
    GPUS="${GPUS:-4}"
    MASTER_PORT="${MASTER_PORT:-29507}"
    MAX_STEPS="${MAX_STEPS:-1}"
    SAVE_STEPS="${SAVE_STEPS:-1}"
    PER_DEVICE_BATCH_SIZE="${PER_DEVICE_BATCH_SIZE:-1}"
    GRADIENT_ACC="${GRADIENT_ACC:-1}"
    PACKING_BUFFER_SIZE="${PACKING_BUFFER_SIZE:-4}"
    DATALOADER_WORKERS="${DATALOADER_WORKERS:-0}"
else
    OUTPUT_DIR="${ABL_OUTPUT_DIR:-${REPO_ROOT}/outputs/train_mm_rgbt_alignment_dualout}"
    RUN_NAME="${ABL_RUN_NAME:-$(basename "${OUTPUT_DIR}")}"
    GPUS=4
    MASTER_PORT="${MASTER_PORT:-29507}"
    MAX_STEPS="${MAX_STEPS:-800}"
    SAVE_STEPS="${SAVE_STEPS:-100}"
    PER_DEVICE_BATCH_SIZE="${PER_DEVICE_BATCH_SIZE:-4}"
    GRADIENT_ACC="${GRADIENT_ACC:-8}"
    PACKING_BUFFER_SIZE="${PACKING_BUFFER_SIZE:-32}"
    DATALOADER_WORKERS="${DATALOADER_WORKERS:-4}"
fi

# 注意力实现: 论文使用 FlashAttention-2; 环境不支持时可 ATTN_IMPL=sdpa 回退
ATTN_IMPL="${ATTN_IMPL:-flash_attention_2}"
MAX_SEQ_LENGTH=4096
MAX_NUM_TOKENS_PER_SAMPLE=4096
MAX_NUM_TOKENS=4096
VIDEO_TOTAL_PIXELS=4096

NUM_TRAIN_EPOCHS=1
SAVE_TOTAL_LIMIT=500
LEARNING_RATE="${LEARNING_RATE:-1e-5}"
WEIGHT_DECAY=0.01
WARMUP_STEPS="${WARMUP_STEPS:-80}"
MAX_GRAD_NORM=1
OPTIM=adamw_torch_fused
LOGGING_STEPS=1

# 随机种子（显式传给 HF TrainingArguments，默认 42 与历史各期一致；复现实验可传 43）
TRAIN_SEED="${TRAIN_SEED:-42}"

# ---------------- F_spatial 算子开关 ----------------
# 对照实验口径 (10 格 #1 proj_gv): ViT 侧算子关闭, 融合只走投影层
ENABLE_SPATIAL_ALIGNMENT="${ENABLE_SPATIAL_ALIGNMENT:-False}"
SPATIAL_ALIGN_BOTTLENECK="${SPATIAL_ALIGN_BOTTLENECK:-144}"
# 注入层位: "all" (全部层注入, 默认) / "a-b" 1-based 范围串 (如 "6-26" = 0-based 5..25,
# 末层 27 留空, 旧设计书口径) / "final" / 逗号分隔负索引 (如 "-4,-3,-2")
SPATIAL_APPLY_LAYERS="${SPATIAL_APPLY_LAYERS:-all}"
SPATIAL_DISPARITY_HEADS="${SPATIAL_DISPARITY_HEADS:-8}"
# 消融开关: False = 几何通道整体关闭 (各层退化为纯语义 144 维跨模态注意力)
SPATIAL_USE_GEO_CHANNEL="${SPATIAL_USE_GEO_CHANNEL:-True}"
SPATIAL_USE_VACUUM_STATE="${SPATIAL_USE_VACUUM_STATE:-True}"
SPATIAL_USE_GEO_BIAS="${SPATIAL_USE_GEO_BIAS:-True}"
# 分组学习率 (V3.1 · 第一层消融 800 步配方): 主干 1×, 算子按模块 5 档
# 任务书 §2.5: out_proj/mu/tau_head 20×, geo/tau_sample 10×, sem 5× (v2.3 的 ×2 已回退: 40× 实测 grad_norm 巨幅波动)
# tau 档依据: tau_raw 与 mu_max_raw 同类 (裸 Parameter/阈值角色/零初始化), 按《指导书》§3.2 判例同档 20×
# tau_head→tau_raw, tau_sample→mlp_tau (trainer_monkey_patch P4 独立子键); 无对应参数的键闲置无害
# ---------------- 投影层跨光谱融合开关 (DualVision 底座 + ViT 同构算子) ----------------
# 对照实验口径: 投影层开启, 几何+真空全开 (proj_gv), identity 恒等冷启动。
# 位置: ViT 出口 → patch_merger → mlp1 通路 (TIR 销毁之前, 只写 RGB 行)。
ENABLE_PROJECTION_ALIGNMENT="${ENABLE_PROJECTION_ALIGNMENT:-True}"
PROJ_ALIGN_N_BLOCKS="${PROJ_ALIGN_N_BLOCKS:-3}"
PROJ_ALIGN_BOTTLENECK="${PROJ_ALIGN_BOTTLENECK:-144}"
PROJ_DISPARITY_HEADS="${PROJ_DISPARITY_HEADS:-8}"
PROJ_ALIGN_N_HEADS="${PROJ_ALIGN_N_HEADS:-8}"
PROJ_USE_GEO_CHANNEL="${PROJ_USE_GEO_CHANNEL:-True}"
PROJ_USE_VACUUM_STATE="${PROJ_USE_VACUUM_STATE:-True}"
PROJ_USE_GEO_BIAS="${PROJ_USE_GEO_BIAS:-True}"
# init_mode: "identity" = 残差出口零初始化恒等冷启动 (仓库纪律, 消融默认);
#            "xavier" = 复刻对照模块原版非恒等起点 (实测 3 块叠加会数值爆炸, 勿用)
PROJ_FUSION_INIT_MODE="${PROJ_FUSION_INIT_MODE:-identity}"
PROJ_ATTN_DROPOUT="${PROJ_ATTN_DROPOUT:-0.1}"
PROJ_RESID_DROPOUT="${PROJ_RESID_DROPOUT:-0.1}"
PROJ_FFN_DROPOUT="${PROJ_FFN_DROPOUT:-0.1}"
PROJ_FFN_MULT="${PROJ_FFN_MULT:-4.0}"
PROJ_FFN_GATED="${PROJ_FFN_GATED:-True}"

LR_SCALE="${LR_SCALE:-vision_model: 1.0, llm: 1.0, mlp: 1.0, spatial_out_proj: 20.0, spatial_mu: 20.0, spatial_geo: 10.0, spatial_sem: 5.0, spatial_tau_head: 20.0, spatial_tau_sample: 10.0, proj_fusion: 10.0, proj_align: 10.0, proj_geo: 10.0, proj_vac: 20.0}"
# 使用 lr_scale 时 HF 侧自建分组优化器, DeepSpeed 配置须去掉 optimizer 段
DEEPSPEED_CONFIG="${DEEPSPEED_CONFIG:-deepspeed_configs/zero_stage2_config_grouped_lr.json}"

mkdir -p "${OUTPUT_DIR}"
find "${OUTPUT_DIR}" -maxdepth 1 -type d -name 'checkpoint-*' -exec rm -rf {} +

echo "==================================================="
echo "Starting LocateAnything dual RGB-T training (dual-out Route A 对照实验)"
echo "Run Name: ${RUN_NAME}"
echo "Model: ${MODEL_PATH}"
echo "Recipe: ${META_PATH}"
echo "Output: ${OUTPUT_DIR}"
echo "Route: single_stream_exit=False (双进双出, TIR token 全量交付 LLM)"
echo "Projection-pathway alignment: enable=${ENABLE_PROJECTION_ALIGNMENT}, n_blocks=${PROJ_ALIGN_N_BLOCKS}"
echo "F_spatial (ViT-side): enable=${ENABLE_SPATIAL_ALIGNMENT}"
echo "==================================================="

LAUNCHER=pytorch torchrun \
    --nnodes=${NNODES} \
    --node_rank=${NODE_RANK} \
    --master_addr=${MASTER_ADDR} \
    --nproc_per_node=${GPUS} \
    --master_port=${MASTER_PORT} \
  eaglevl/train/locany_finetune_magi_stream.py \
    --model_name_or_path "${MODEL_PATH}" \
    --output_dir "${OUTPUT_DIR}" \
    --meta_path "${META_PATH}" \
    --overwrite_output_dir False \
    --block_size 6 \
    --attn_implementation "${ATTN_IMPL}" \
    --causal_attn False \
    --freeze_llm "${FREEZE_LLM:-False}" \
    --freeze_mlp "${FREEZE_MLP:-False}" \
    --freeze_backbone "${FREEZE_BACKBONE:-False}" \
    --save_every_n_hours 0 \
    --vision_select_layer -1 \
    --dataloader_num_workers "${DATALOADER_WORKERS}" \
    --bf16 True \
    --num_train_epochs "${NUM_TRAIN_EPOCHS}" \
    --max_steps "${MAX_STEPS}" \
    --per_device_train_batch_size "${PER_DEVICE_BATCH_SIZE}" \
    --gradient_accumulation_steps "${GRADIENT_ACC}" \
    --save_strategy "steps" \
    --save_steps "${SAVE_STEPS}" \
    --save_total_limit "${SAVE_TOTAL_LIMIT}" \
    --save_only_model True \
    --learning_rate "${LEARNING_RATE}" \
    --lr_scale "${LR_SCALE}" \
    --weight_decay "${WEIGHT_DECAY}" \
    --warmup_steps "${WARMUP_STEPS}" \
    --max_grad_norm "${MAX_GRAD_NORM}" \
    --optim "${OPTIM}" \
    --lr_scheduler_type "cosine" \
    --logging_steps "${LOGGING_STEPS}" \
    --video_total_pixels "${VIDEO_TOTAL_PIXELS}" \
    --sample_log_interval 1 \
    --packing_buffer_size "${PACKING_BUFFER_SIZE}" \
    --max_seq_length "${MAX_SEQ_LENGTH}" \
    --max_num_tokens_per_sample "${MAX_NUM_TOKENS_PER_SAMPLE}" \
    --max_num_tokens "${MAX_NUM_TOKENS}" \
    --do_train True \
    --grad_checkpoint True \
    --group_by_length False \
    --enable_spatial_alignment "${ENABLE_SPATIAL_ALIGNMENT}" \
    --spatial_align_bottleneck "${SPATIAL_ALIGN_BOTTLENECK}" \
    --spatial_disparity_heads "${SPATIAL_DISPARITY_HEADS}" \
    --spatial_apply_layers="${SPATIAL_APPLY_LAYERS}" \
    --spatial_use_geo_channel "${SPATIAL_USE_GEO_CHANNEL}" \
    --spatial_use_vacuum_state "${SPATIAL_USE_VACUUM_STATE}" \
    --spatial_use_geo_bias "${SPATIAL_USE_GEO_BIAS}" \
    --enable_projection_alignment "${ENABLE_PROJECTION_ALIGNMENT}" \
    --proj_align_n_blocks "${PROJ_ALIGN_N_BLOCKS}" \
    --proj_align_bottleneck "${PROJ_ALIGN_BOTTLENECK}" \
    --proj_disparity_heads "${PROJ_DISPARITY_HEADS}" \
    --proj_align_n_heads "${PROJ_ALIGN_N_HEADS}" \
    --proj_use_geo_channel "${PROJ_USE_GEO_CHANNEL}" \
    --proj_use_vacuum_state "${PROJ_USE_VACUUM_STATE}" \
    --proj_use_geo_bias "${PROJ_USE_GEO_BIAS}" \
    --proj_fusion_init_mode "${PROJ_FUSION_INIT_MODE}" \
    --proj_attn_dropout "${PROJ_ATTN_DROPOUT}" \
    --proj_resid_dropout "${PROJ_RESID_DROPOUT}" \
    --proj_ffn_dropout "${PROJ_FFN_DROPOUT}" \
    --proj_ffn_mult "${PROJ_FFN_MULT}" \
    --proj_ffn_gated "${PROJ_FFN_GATED}" \
    --single_stream_exit False \
    --deepspeed "${DEEPSPEED_CONFIG}" \
    --report_to "tensorboard" \
    --run_name "${RUN_NAME}" \
    --seed "${TRAIN_SEED}" \
    --use_onelogger True \
    --mlp_connector_layers 2 \
  2>&1 | tee -a "${OUTPUT_DIR}/training_log.txt"
