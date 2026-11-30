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
# 实验 B: vit+g+v (双图) —— 双进双出 (Route A) 硬编码训练脚本
# ----------------------------------------------------------------------------
# 实验矩阵:
#   融合位置 = ViT 逐层算子 (F_spatial / StereoGeoAlignment, encoder 内部
#   RGB=Q / TIR=K/V 跨模态注意力): 开启, 几何 (SPATIAL_USE_GEO_BIAS) + 真空
#   (SPATIAL_USE_VACUUM_STATE) 全开, geo_channel 开, 全层注入 (all),
#   bottleneck 144, disparity_heads 8; 投影层融合 (proj) 关闭。
#   双图 = single_stream_exit=False: TIR token 不销毁, 逐层融合后的 RGB 与
#   TIR 两路全量交付 LLM, 文本双槽位 <image-1>\n<image-2>
#   (数据 rgbt_det_rec_1x_recipe.json)。
# 对照 (唯一自由度 = 出口开关 + 配套数据):
#   V3.1 F_spatial 双进单出 (single_stream_exit=True,
#   _ss 单槽位数据), 训练协议逐项一致:
#   800 steps / bs4×ga8 / lr 1e-5 / warmup 80 / cosine / seed 42。
# 硬编码声明: 算子开关与超参直接写死在 torchrun 参数中, 不留环境变量自由度;
#   可覆写的仅运行参数 (SMOKE / OUTPUT_DIR / MAX_STEPS / MASTER_PORT)。
#
# 用法:
#   bash shell/train_mm_rgbt_dualout_vit_gv.sh         # 正式训练 (800 steps)
#   SMOKE=1 bash shell/train_mm_rgbt_dualout_vit_gv.sh   # 1-step 闭环冒烟 (需 4 卡)
# ============================================================================
set -xeuo pipefail

SMOKE="${SMOKE:-0}"

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
# 等卡阈值 25000 MiB (链式排队口径): 实验 A (dualout_proj_gv) 训练中显存 ~29GB
# > 25G → 本脚本挂起等待; A 结束后显存掉到 ~14MiB < 25G → 自动开跑。
# (与 A 串行共用 4 卡, 端口 29509 与 A 的 29508 不冲突)
VRAM_THRESHOLD_MIB=25000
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

export NCCL_DEBUG=INFO
export TOKENIZERS_PARALLELISM=true
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

NNODES=1
NODE_RANK=0
MASTER_ADDR=localhost

# ---------------- 路径 ----------------
MODEL_PATH=${REPO_ROOT}/LocateAnything-3B
# 双图 (Route A): det+rec 混合双槽位训练集 (<image-1>\n<image-2>, 1x, seed42),
# 与双进单出用的 _ss 数据逐行对应 (仅前缀多 <image-2>), 受控对比
META_PATH=${REPO_ROOT}/locany_recipe/rgbt_det_rec_1x_recipe.json

if [ "${SMOKE}" = "1" ]; then
    OUTPUT_DIR="${SMOKE_OUTPUT_DIR:-${REPO_ROOT}/outputs/dualout_vit_gv_smoke}"
    RUN_NAME="${RUN_NAME:-dualout_vit_gv_smoke}"
    GPUS="${GPUS:-4}"
    MASTER_PORT="${MASTER_PORT:-29509}"
    MAX_STEPS="${MAX_STEPS:-1}"
    SAVE_STEPS="${SAVE_STEPS:-1}"
    PER_DEVICE_BATCH_SIZE="${PER_DEVICE_BATCH_SIZE:-1}"
    GRADIENT_ACC="${GRADIENT_ACC:-1}"
    PACKING_BUFFER_SIZE="${PACKING_BUFFER_SIZE:-4}"
    DATALOADER_WORKERS="${DATALOADER_WORKERS:-0}"
else
    OUTPUT_DIR="${OUTPUT_DIR:-${REPO_ROOT}/outputs/dualout_vit_gv}"
    RUN_NAME="${RUN_NAME:-$(basename "${OUTPUT_DIR}")}"
    GPUS=4
    MASTER_PORT="${MASTER_PORT:-29509}"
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
LEARNING_RATE=1e-5
WEIGHT_DECAY=0.01
WARMUP_STEPS=80
MAX_GRAD_NORM=1
OPTIM=adamw_torch_fused
LOGGING_STEPS=1
TRAIN_SEED=42

# 分组学习率 (与 10 格交底书 §2.5 同串; 未启用侧的子键闲置无害)
LR_SCALE="vision_model: 1.0, llm: 1.0, mlp: 1.0, spatial_out_proj: 20.0, spatial_mu: 20.0, spatial_geo: 10.0, spatial_sem: 5.0, spatial_tau_head: 20.0, spatial_tau_sample: 10.0, proj_fusion: 10.0, proj_align: 10.0, proj_geo: 10.0, proj_vac: 20.0"
DEEPSPEED_CONFIG=deepspeed_configs/zero_stage2_config_grouped_lr.json

mkdir -p "${OUTPUT_DIR}"
find "${OUTPUT_DIR}" -maxdepth 1 -type d -name 'checkpoint-*' -exec rm -rf {} +

echo "==================================================="
echo "实验 B: vit+g+v (双图) —— 双进双出 Route A"
echo "  融合 = ViT 逐层算子 (g=geo_bias, v=vacuum, geo_channel, all layers), proj 关"
echo "  出口 = single_stream_exit=False (TIR token 全量交付 LLM, 双槽位)"
echo "Run Name: ${RUN_NAME}"
echo "Model: ${MODEL_PATH}"
echo "Recipe: ${META_PATH}"
echo "Output: ${OUTPUT_DIR}"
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
    --freeze_llm False \
    --freeze_mlp False \
    --freeze_backbone False \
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
    --enable_spatial_alignment True \
    --spatial_align_bottleneck 144 \
    --spatial_apply_layers all \
    --spatial_disparity_heads 8 \
    --spatial_use_geo_channel True \
    --spatial_use_vacuum_state True \
    --spatial_use_geo_bias True \
    --enable_projection_alignment False \
    --single_stream_exit False \
    --deepspeed "${DEEPSPEED_CONFIG}" \
    --report_to "tensorboard" \
    --run_name "${RUN_NAME}" \
    --seed "${TRAIN_SEED}" \
    --use_onelogger True \
    --mlp_connector_layers 2 \
  2>&1 | tee -a "${OUTPUT_DIR}/training_log.txt"
