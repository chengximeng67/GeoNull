#!/usr/bin/env bash
# ============================================================================
# 论文跨层级级联组: Cascade-GeoNull
#   编码器 27 层逐层 StereoGeoAlignment + 出口 3 个 ProjFusionBlock 顺序级联。
#   其余超参与主实验一致 (4 卡 × bs/卡 4 × GA 8 = 128, 800 步 / 80 warmup /
#   AdamW+cosine / wd 0.01 / lr 1e-5 / seed 42 / FA2)。
# 用法:
#   bash shell/train_mm_rgbt_cascade_geonull.sh
#   SMOKE=1 bash shell/train_mm_rgbt_cascade_geonull.sh   # 1-step 冒烟
# ============================================================================
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

export ENABLE_SPATIAL_ALIGNMENT=True
export SPATIAL_APPLY_LAYERS="${SPATIAL_APPLY_LAYERS:-all}"
export SPATIAL_DISPARITY_HEADS="${SPATIAL_DISPARITY_HEADS:-8}"
export ENABLE_PROJECTION_ALIGNMENT=True
export PROJ_ALIGN_N_BLOCKS="${PROJ_ALIGN_N_BLOCKS:-3}"
export PROJ_ALIGN_BOTTLENECK="${PROJ_ALIGN_BOTTLENECK:-144}"
export PROJ_ALIGN_N_HEADS="${PROJ_ALIGN_N_HEADS:-8}"
export PROJ_DISPARITY_HEADS="${PROJ_DISPARITY_HEADS:-8}"
export ABL_OUTPUT_DIR="${ABL_OUTPUT_DIR:-${PWD}/runs/cascade_geonull}"
export ABL_RUN_NAME="${ABL_RUN_NAME:-cascade_geonull}"
export TRAIN_SEED="${TRAIN_SEED:-42}"

bash shell/train_mm_rgbt_dualvision.sh
