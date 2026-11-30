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
# DualVision 出口融合 (双进单出 v2) 训练脚本
# 实验线: train_mm_rgbt_dualvision (替换式对照: StereoGeoAlignment 算子关闭,
# 出口以 RGB←TIR 局部交叉注意力融合替代, 融合后 TIR 照旧销毁)
#
# 用法:
#   bash shell/train_mm_rgbt_dualvision.sh              # 正式训练 (800 steps)
#   SMOKE=1 bash shell/train_mm_rgbt_dualvision.sh      # 1-step 闭环冒烟验证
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
# 数据集再生成默认关闭 (jsonl 已就绪); 需要 regenerate 时: REGEN_DATA=1
if [ "${REGEN_DATA:-0}" = "1" ]; then
    echo "Please regenerate the recipe with locany_recipe/build_det_rec_dataset.py --single-stream"
fi

export NCCL_DEBUG=INFO
export TOKENIZERS_PARALLELISM=true
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

NNODES=1
NODE_RANK=0
MASTER_ADDR=localhost

# ---------------- 路径 (输出统一 dualvision 后缀) ----------------
MODEL_PATH=${REPO_ROOT}/LocateAnything-3B
# 路线 B (双进单出): det+rec 混合单槽位训练集 (绝对像素坐标, 1x, seed42),
# 由 locany_recipe/build_det_rec_dataset.py --single-stream 生成
# 可用环境变量 META_PATH 覆写 (如指向 _si10 单图混入变体)
META_PATH="${META_PATH:-${REPO_ROOT}/locany_recipe/rgbt_det_rec_1x_ss_recipe.json}"

if [ "${SMOKE}" = "1" ]; then
    OUTPUT_DIR="${SMOKE_OUTPUT_DIR:-${REPO_ROOT}/outputs/train_mm_rgbt_dualvision_smoke}"
    RUN_NAME="${RUN_NAME:-train_dual_rgbt_dualvision_smoke}"
    GPUS="${GPUS:-4}"
    MASTER_PORT="${MASTER_PORT:-29506}"
    MAX_STEPS="${MAX_STEPS:-1}"
    SAVE_STEPS="${SAVE_STEPS:-1}"
    PER_DEVICE_BATCH_SIZE="${PER_DEVICE_BATCH_SIZE:-1}"
    GRADIENT_ACC="${GRADIENT_ACC:-1}"
    PACKING_BUFFER_SIZE="${PACKING_BUFFER_SIZE:-4}"
    DATALOADER_WORKERS="${DATALOADER_WORKERS:-0}"
else
    OUTPUT_DIR="${ABL_OUTPUT_DIR:-${REPO_ROOT}/outputs/train_mm_rgbt_dualvision}"
    RUN_NAME="${ABL_RUN_NAME:-$(basename "${OUTPUT_DIR}")}"
    GPUS=4
    MASTER_PORT=29505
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

# ---------------- F_spatial 算子开关 (替换式对照: 默认关闭) ----------------
# 本实验体关闭 StereoGeoAlignment 逐层算子, 只用 DualVision 出口融合做纯对照;
# 如需叠加消融, 可显式 ENABLE_SPATIAL_ALIGNMENT=True 打开
ENABLE_SPATIAL_ALIGNMENT="${ENABLE_SPATIAL_ALIGNMENT:-False}"
SPATIAL_ALIGN_BOTTLENECK="${SPATIAL_ALIGN_BOTTLENECK:-144}"
SPATIAL_APPLY_LAYERS="${SPATIAL_APPLY_LAYERS:-all}"
SPATIAL_DISPARITY_HEADS="${SPATIAL_DISPARITY_HEADS:-8}"
SPATIAL_USE_GEO_CHANNEL="${SPATIAL_USE_GEO_CHANNEL:-True}"
SPATIAL_USE_VACUUM_STATE="${SPATIAL_USE_VACUUM_STATE:-True}"
SPATIAL_USE_GEO_BIAS="${SPATIAL_USE_GEO_BIAS:-True}"

# ---------------- DualVision 出口融合开关 ----------------
# n_blocks 个串联局部交叉注意力块 (RGB 为 Q, TIR 为 K/V), 窗口半径逐块递增 1..n_blocks;
# init_mode: "identity" = 残差出口零初始化恒等冷启动 (仓库纪律) / "xavier" = DualVision 原版;
# 口径开关 (V3.1 同构复用, 默认关): 几何 = 逐头解析 logit 偏置 (强制头数=8);
# 真空 = 逐头 tau_raw 弃权列 (无 mlp_tau); 几何+真空 = dualvision(full) 口径
ENABLE_EXIT_FUSION="${ENABLE_EXIT_FUSION:-True}"
EXIT_FUSION_N_BLOCKS="${EXIT_FUSION_N_BLOCKS:-3}"
EXIT_FUSION_WINDOW_RADIUS="${EXIT_FUSION_WINDOW_RADIUS:-1}"
EXIT_FUSION_N_HEADS="${EXIT_FUSION_N_HEADS:-1}"
EXIT_FUSION_INIT_MODE="${EXIT_FUSION_INIT_MODE:-identity}"
EXIT_FUSION_USE_GEO_CHANNEL="${EXIT_FUSION_USE_GEO_CHANNEL:-False}"
EXIT_FUSION_USE_VACUUM_STATE="${EXIT_FUSION_USE_VACUUM_STATE:-False}"

# 分组学习率: 主干/LLM/mlp 1×; DualVision 出口融合为全新模块, 用户指定 10× 倍率
# (trainer_monkey_patch.build_lr_groups 按 'exit_fusion' 子串独立成档, 先于 vision_model 匹配);
# 2026-09-27 起 g/v 算子独立成档: 几何通道 exit_fusion_geo (对齐空间线 geo 10×),
# 真空阈值 exit_fusion_tau (对齐空间线 tau_head 20×); 缺省子键则全部回落到 10× 主档
LR_SCALE="${LR_SCALE:-vision_model: 1.0, llm: 1.0, mlp: 1.0, exit_fusion: 10.0, exit_fusion_geo: 10.0, exit_fusion_tau: 20.0}"
# 使用 lr_scale 时 HF 侧自建分组优化器, DeepSpeed 配置须去掉 optimizer 段
DEEPSPEED_CONFIG="${DEEPSPEED_CONFIG:-deepspeed_configs/zero_stage2_config_grouped_lr.json}"

mkdir -p "${OUTPUT_DIR}"
find "${OUTPUT_DIR}" -maxdepth 1 -type d -name 'checkpoint-*' -exec rm -rf {} +

echo "==================================================="
echo "Starting LocateAnything dual RGB-T training (DualVision exit fusion)"
echo "Run Name: ${RUN_NAME}"
echo "Model: ${MODEL_PATH}"
echo "Recipe: ${META_PATH}"
echo "Output: ${OUTPUT_DIR}"
echo "F_spatial: enable=${ENABLE_SPATIAL_ALIGNMENT} (replacement-style: off by default)"
echo "Exit fusion: enable=${ENABLE_EXIT_FUSION}, n_blocks=${EXIT_FUSION_N_BLOCKS}, radius=${EXIT_FUSION_WINDOW_RADIUS}, heads=${EXIT_FUSION_N_HEADS}, init=${EXIT_FUSION_INIT_MODE}"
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
    --single_stream_exit True \
    --exit_fusion "${ENABLE_EXIT_FUSION}" \
    --exit_fusion_n_blocks "${EXIT_FUSION_N_BLOCKS}" \
    --exit_fusion_window_radius "${EXIT_FUSION_WINDOW_RADIUS}" \
    --exit_fusion_n_heads "${EXIT_FUSION_N_HEADS}" \
    --exit_fusion_init_mode "${EXIT_FUSION_INIT_MODE}" \
    --exit_fusion_use_geo_channel "${EXIT_FUSION_USE_GEO_CHANNEL}" \
    --exit_fusion_use_vacuum_state "${EXIT_FUSION_USE_VACUUM_STATE}" \
    --deepspeed "${DEEPSPEED_CONFIG}" \
    --report_to "tensorboard" \
    --run_name "${RUN_NAME}" \
    --seed "${TRAIN_SEED}" \
    --use_onelogger True \
    --mlp_connector_layers 2 \
  2>&1 | tee -a "${OUTPUT_DIR}/training_log.txt"
