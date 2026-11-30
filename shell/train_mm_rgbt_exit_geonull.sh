#!/usr/bin/env bash
# ============================================================================
# 论文出口满秩交互组: Exit-GeoNull
#   编码器出口串接 3 个 ProjFusionBlock (8 头 / 瓶颈 144, 语义 144 + 解析 4 + 残差 2),
#   逐层 StereoGeoAlignment 关闭。其余超参与主实验一致 (4 卡 × bs/卡 4 × GA 8 = 128,
#   800 步 / 80 warmup / AdamW+cosine / wd 0.01 / lr 1e-5 / seed 42 / FA2)。
# 用法:
#   bash shell/train_mm_rgbt_exit_geonull.sh
#   SMOKE=1 bash shell/train_mm_rgbt_exit_geonull.sh     # 1-step 冒烟
# ============================================================================
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

export ENABLE_SPATIAL_ALIGNMENT=False
export ENABLE_PROJECTION_ALIGNMENT=True
export PROJ_ALIGN_N_BLOCKS="${PROJ_ALIGN_N_BLOCKS:-3}"
export PROJ_ALIGN_BOTTLENECK="${PROJ_ALIGN_BOTTLENECK:-144}"
export PROJ_ALIGN_N_HEADS="${PROJ_ALIGN_N_HEADS:-8}"
export PROJ_DISPARITY_HEADS="${PROJ_DISPARITY_HEADS:-8}"
export PROJ_USE_GEO_CHANNEL="${PROJ_USE_GEO_CHANNEL:-True}"
export PROJ_USE_VACUUM_STATE="${PROJ_USE_VACUUM_STATE:-True}"
export PROJ_USE_GEO_BIAS="${PROJ_USE_GEO_BIAS:-True}"
export ABL_OUTPUT_DIR="${ABL_OUTPUT_DIR:-${PWD}/runs/exit_geonull}"
export ABL_RUN_NAME="${ABL_RUN_NAME:-exit_geonull}"
export TRAIN_SEED="${TRAIN_SEED:-42}"

bash shell/train_mm_rgbt_dualvision.sh
