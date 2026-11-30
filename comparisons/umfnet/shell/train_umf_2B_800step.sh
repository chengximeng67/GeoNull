#!/bin/bash
# 实验 2-B: Proj 层级  Proj + g + UMF外挂置信门控  (v 关) —— 800 步训练启动脚本
# 配方与既有消融行一致: 非冒烟分支默认 MAX_STEPS=800 / SAVE_STEPS=100 → checkpoint-100..800 共 8 个权重;
# 4 卡; LR_SCALE 默认串 (门控子档 proj_umf=10×); seed 42 与历史各期一致。
# 用法: bash shell/train_umf_2B_800step.sh
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
# 运行环境: 设置 CONDA_SH (conda.sh 路径) 与 CONDA_ENV 即可自动激活
if [ -n "${CONDA_SH:-}" ] && [ -f "${CONDA_SH}" ]; then source "${CONDA_SH}"; fi
if [ -n "${CONDA_ENV:-}" ]; then conda activate "${CONDA_ENV}"; fi
export ENABLE_SPATIAL_ALIGNMENT=False      # 2-B: ViT 侧整层关闭
export ENABLE_PROJECTION_ALIGNMENT=True
export PROJ_ALIGN_N_BLOCKS=3
export PROJ_USE_GEO_CHANNEL=True
export PROJ_USE_VACUUM_STATE=False         # PK: v 关
export PROJ_USE_UMF_GATE=True              # PK: 外挂门控开

export ABL_OUTPUT_DIR=${PWD}/outputs/ablation_2B_proj_g_umf
export ABL_RUN_NAME=ablation_2B_proj_g_umf
export TRAIN_SEED=42

bash shell/train_mm_rgbt_alignment.sh
