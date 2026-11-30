#!/bin/bash
# 实验 1B: ViT 层级  UAM + CGM (完整 UMFNet)  —— 800 步训练启动脚本 (UMFNet UAM 复现, 论文 §3.2)
# 非冒烟分支默认 MAX_STEPS=800 / SAVE_STEPS=100 → checkpoint-100..800 共 8 个权重;
# 4 卡; 门控(若开) LR 子档 spatial_umf=10×, UAM 子档 spatial_umf_uam=10×; seed 42。
# 用法: bash shell/train_umf_uam_1B_800step.sh
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
# 运行环境: 设置 CONDA_SH (conda.sh 路径) 与 CONDA_ENV 即可自动激活
if [ -n "${CONDA_SH:-}" ] && [ -f "${CONDA_SH}" ]; then source "${CONDA_SH}"; fi
if [ -n "${CONDA_ENV:-}" ]; then conda activate "${CONDA_ENV}"; fi
export ENABLE_SPATIAL_ALIGNMENT=True
export SPATIAL_ALIGN_MODE=umf_uam          # UMFNet UAM (隐式潜高斯对齐)
export SPATIAL_APPLY_LAYERS="all"   # ViT 全层 27 层注入 (与 g/v 全层对照)
export SPATIAL_USE_GEO_CHANNEL=False       # UMFNet 无几何/真空 (模式互斥)
export SPATIAL_USE_VACUUM_STATE=False
export SPATIAL_USE_GEO_BIAS=False
export SPATIAL_USE_UMF_GATE=True
export UMF_LATENT_DIM=144
export UMF_KL_WEIGHT=1e-3
export ENABLE_PROJECTION_ALIGNMENT=False

export ABL_OUTPUT_DIR=${PWD}/outputs/ablation_1B_vit_uam_cgm
export ABL_RUN_NAME=ablation_1B_vit_uam_cgm
export TRAIN_SEED=42

bash shell/train_mm_rgbt_alignment.sh
