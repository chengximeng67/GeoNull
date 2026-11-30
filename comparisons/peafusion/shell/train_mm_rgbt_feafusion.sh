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
# FEAFusion (PEAFusion, Info. Fus. 2025) 模态偏置对比实验训练脚本
# 实验线: train_mm_rgbt_feafusion (输出根 ${REPO_ROOT}/outputs)
#
# 对比实验任务书表 1 两组竞品行 (与纯 g 公平单挑, 无抗噪门控):
#   小段 1-A 行 (ViT 层):  默认 — ENABLE_SPATIAL_ALIGNMENT=True  + SPATIAL_MECHANISM=modality_bias
#   小段 2-A 行 (Proj 层): ENABLE_PROJECTION_ALIGNMENT=True ENABLE_SPATIAL_ALIGNMENT=False
#                          PROJ_MECHANISM=modality_bias ABL_OUTPUT_DIR=.../train_mm_rgbt_feafusion_proj
#
# 用法:
#   bash shell/train_mm_rgbt_feafusion.sh              # 正式训练 (800 steps, ViT+MB 组)
#   ENABLE_PROJECTION_ALIGNMENT=True ENABLE_SPATIAL_ALIGNMENT=False
#     ABL_OUTPUT_DIR=${REPO_ROOT}/outputs/train_mm_rgbt_feafusion_proj
#     bash shell/train_mm_rgbt_feafusion.sh            # Proj+MB 组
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
# 本仓代码优先: conda env 的 editable 安装指向兄弟实验仓, 显式钉住本仓
export PYTHONPATH="${PWD}:${PYTHONPATH:-}"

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

# ---------------- 路径 (输出统一 alignment 后缀) ----------------
MODEL_PATH="${MODEL_PATH:-${REPO_ROOT}/LocateAnything-3B}"
# 路线 B (双进单出): det+rec 混合单槽位训练集 (绝对像素坐标, 1x, seed42),
# 由 locany_recipe/build_det_rec_dataset.py --single-stream 生成
# 可用环境变量 META_PATH 覆写 (如指向 _si10 单图混入变体)
META_PATH="${META_PATH:-${REPO_ROOT}/locany_recipe/rgbt_det_rec_1x_ss_recipe.json}"

if [ "${SMOKE}" = "1" ]; then
    OUTPUT_DIR="${SMOKE_OUTPUT_DIR:-${REPO_ROOT}/outputs/train_mm_rgbt_feafusion_smoke}"
    RUN_NAME="${RUN_NAME:-train_dual_rgbt_feafusion_smoke}"
    GPUS="${GPUS:-4}"
    MASTER_PORT="${MASTER_PORT:-29505}"
    MAX_STEPS="${MAX_STEPS:-1}"
    SAVE_STEPS="${SAVE_STEPS:-1}"
    PER_DEVICE_BATCH_SIZE="${PER_DEVICE_BATCH_SIZE:-1}"
    GRADIENT_ACC="${GRADIENT_ACC:-1}"
    PACKING_BUFFER_SIZE="${PACKING_BUFFER_SIZE:-4}"
    DATALOADER_WORKERS="${DATALOADER_WORKERS:-0}"
else
    OUTPUT_DIR="${ABL_OUTPUT_DIR:-${REPO_ROOT}/outputs/train_mm_rgbt_feafusion}"
    RUN_NAME="${ABL_RUN_NAME:-$(basename "${OUTPUT_DIR}")}"
    GPUS=4
    MASTER_PORT="${MASTER_PORT:-29505}"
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
ENABLE_SPATIAL_ALIGNMENT="${ENABLE_SPATIAL_ALIGNMENT:-True}"
SPATIAL_ALIGN_BOTTLENECK="${SPATIAL_ALIGN_BOTTLENECK:-144}"
# 注入层位: "all" (全部层注入, 默认) / "a-b" 1-based 范围串 (如 "6-26" = 0-based 5..25,
# 末层 27 留空, 旧设计书口径) / "final" / 逗号分隔负索引 (如 "-4,-3,-2")
SPATIAL_APPLY_LAYERS="${SPATIAL_APPLY_LAYERS:-all}"
SPATIAL_DISPARITY_HEADS="${SPATIAL_DISPARITY_HEADS:-8}"
# 消融开关: False = 几何通道整体关闭 (各层退化为纯语义 144 维跨模态注意力)
SPATIAL_USE_GEO_CHANNEL="${SPATIAL_USE_GEO_CHANNEL:-True}"
SPATIAL_USE_VACUUM_STATE="${SPATIAL_USE_VACUUM_STATE:-True}"
SPATIAL_USE_GEO_BIAS="${SPATIAL_USE_GEO_BIAS:-True}"

# 算子机制 (对比实验竞品行): "modality_bias" = PEAFusion CM-SA 模态偏置 (默认, 本仓);
# "geovac" = 几何+真空算子 g+v (对照线, 复现用)
SPATIAL_MECHANISM="${SPATIAL_MECHANISM:-modality_bias}"
PROJ_MECHANISM="${PROJ_MECHANISM:-modality_bias}"
# 分组学习率 (FEAFusion 新加模块 = 模态偏置算子全部参数统一 10×
# 基础 lr; 旧 g/v 档位维持不变 —— g/v 线忠实配方在 shell/train_mm_rgbt_alignment.sh, 未改动。
# 注意: spatial_out_proj/spatial_sem 两键在本脚本已按 10× 设置 (modality_bias 的 out_proj/
# qkv_sem 命中), 故本脚本内 mechanism=geovac 覆盖跑时这两档与 sgeo 原 20×/5× 不同; 复现
# g/v 线请用 alignment 脚本, 勿用本脚本覆盖 mechanism)
# modality_bias 实际命中的 6 个子键全部 10×:
#   ViT 组 (ModalityBiasAlignment):  bias_rgb/bias_tir→spatial_mod, qkv_sem→spatial_sem,
#                                    out_proj→spatial_out_proj
#   Proj 组 (ProjFusionModalityBiasAttention): attn.bias_*→proj_mod, attn.qkv→proj_sem,
#                                    attn.to_out→proj_out_proj
#   (proj_fusion = DualVision 底座 LayerNorm+FFN, 配方本就是 10×, 维持不变)
# 其余子键 (spatial_mu/geo/tau_*, proj_geo/vac) 在 modality_bias 下无对应参数、闲置无害,
# 保留原档位值
# ---------------- 投影层跨光谱融合开关 (DualVision 底座 + ViT 同构算子, 默认关) ----------------
# 位置: ViT 出口 → patch_merger → mlp1 通路 (TIR 销毁之前); 与编码器级 spatial_alignment
# 解耦, 可单独开。底座 = DualVision 出口融合形态 (Pre-Norm + 双残差 + gated SwiGLU FFN
# + dropout + init_mode); 每个 block 的交叉注意力槽位换成 ViT 端同构几何/真空算子
# (窗口掩码与 1152 维冗余 QKVO 已移除)。
ENABLE_PROJECTION_ALIGNMENT="${ENABLE_PROJECTION_ALIGNMENT:-False}"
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

LR_SCALE="${LR_SCALE:-vision_model: 1.0, llm: 1.0, mlp: 1.0, spatial_out_proj: 10.0, spatial_mu: 20.0, spatial_geo: 10.0, spatial_sem: 10.0, spatial_tau_head: 20.0, spatial_tau_sample: 10.0, spatial_mod: 10.0, proj_fusion: 10.0, proj_align: 10.0, proj_geo: 10.0, proj_vac: 20.0, proj_mod: 10.0, proj_sem: 10.0, proj_out_proj: 10.0}"
# 使用 lr_scale 时 HF 侧自建分组优化器, DeepSpeed 配置须去掉 optimizer 段
DEEPSPEED_CONFIG="${DEEPSPEED_CONFIG:-deepspeed_configs/zero_stage2_config_grouped_lr.json}"

mkdir -p "${OUTPUT_DIR}"
find "${OUTPUT_DIR}" -maxdepth 1 -type d -name 'checkpoint-*' -exec rm -rf {} +

echo "==================================================="
echo "Starting LocateAnything dual RGB-T training (F_spatial)"
echo "Run Name: ${RUN_NAME}"
echo "Model: ${MODEL_PATH}"
echo "Recipe: ${META_PATH}"
echo "Output: ${OUTPUT_DIR}"
echo "F_spatial: enable=${ENABLE_SPATIAL_ALIGNMENT}, bottleneck=${SPATIAL_ALIGN_BOTTLENECK}"
echo "Mechanism: spatial=${SPATIAL_MECHANISM}, proj=${PROJ_MECHANISM}"
echo "Projection-pathway alignment: enable=${ENABLE_PROJECTION_ALIGNMENT}, n_blocks=${PROJ_ALIGN_N_BLOCKS}"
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
    --spatial_mechanism "${SPATIAL_MECHANISM}" \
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
    --proj_mechanism "${PROJ_MECHANISM}" \
    --single_stream_exit True \
    --deepspeed "${DEEPSPEED_CONFIG}" \
    --report_to "tensorboard" \
    --run_name "${RUN_NAME}" \
    --seed "${TRAIN_SEED}" \
    --use_onelogger True \
    --mlp_connector_layers 2 \
  2>&1 | tee -a "${OUTPUT_DIR}/training_log.txt"
