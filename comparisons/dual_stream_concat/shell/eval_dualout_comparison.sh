#!/usr/bin/env bash
# ============================================================================
# 双图双出 24 checkpoint 全量对比评测
#   base (朴素双出) / proj_gv (实验A) / vit_gv (实验B) —— 每根 8 个 checkpoint
#   (checkpoint-100..800), 每个跑两套评测:
#     1) loc: RGB-T-REC person_only det+rec 测试集 (2988 图 + 1333 条, ×4 chunk)
#     2) rec: REC 零样本集 (2000 条, ×4 chunk)
# 自动等训练全部结束 (A/B 的训练脚本与 finetune 进程都退出) 后才开始;
# 子脚本另有 25000 MiB 等卡阈值兜底。
# 用法: setsid nohup bash shell/eval_dualout_comparison.sh > /tmp/dualout_eval_all.log 2>&1 &
# 观察: tail -f /tmp/dualout_eval_all.log ; cat /tmp/dualout_eval_all_status.txt
# 结果: ${ROOT}/eval_rgbt_{base,projgv,vitgv}/checkpoint-*.jsonl
#       ${ROOT}/eval_rec_{base,projgv,vitgv}/checkpoint-*.jsonl   (各 8 个)
# ============================================================================
set -uo pipefail

PROJ="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ROOT="${PROJ}/outputs"

DRIVER_LOG=/tmp/dualout_eval_all.log
STATUS=/tmp/dualout_eval_all_status.txt

log(){ echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a "$DRIVER_LOG"; }
set_status(){ echo "[$(date '+%m-%d %H:%M:%S')] $1" > "$STATUS"; }

log "24 checkpoint 全量对比评测看护启动 (等训练结束后执行)"
set_status "waiting_training_done"

# ---- 等训练结束 (SKIP_TRAIN_WAIT=1 可跳过, 仅由 35G 等卡阈值把关) ----
if [ "${SKIP_TRAIN_WAIT:-0}" != "1" ]; then
    while pgrep -f "train_mm_rgbt_dualout_proj_gv.sh" > /dev/null 2>&1 \
       || pgrep -f "train_mm_rgbt_dualout_vit_gv.sh" > /dev/null 2>&1 \
       || pgrep -f "locany_finetune_magi_stream.py" > /dev/null 2>&1; do
        sleep 180
    done
    log "训练进程全部退出"
    sleep 60   # 缓冲: 等 GPU 显存完全释放
else
    log "SKIP_TRAIN_WAIT=1: 跳过训练等待, 直接由等卡阈值把关"
fi

cd "$PROJ" || { log "ERROR: cd 失败"; set_status "FAILED_cd"; exit 1; }

run_pair(){  # run_pair <name> <run_root>
    local name=$1 root=$2
    local n; n=$(ls -d "${root}"/checkpoint-* 2>/dev/null | wc -l)
    log "[$name] 共 $n 个 checkpoint (期望 8)"

    set_status "eval_loc_${name}"
    log "[$name] loc det+rec 评测开始 ($n ckpt × 2 任务 × 4 chunk)"
    CKPT_ROOT="$root" ROOT_OUTPUT_DIR="${ROOT}/eval_rgbt_${name}" EVAL_TASK=both \
        bash evaluation/run_eval_rgbt_locany.sh >> "$DRIVER_LOG" 2>&1 \
        || log "WARNING: [$name] loc 评测返回非零 (继续后续)"
    log "[$name] loc 评测结束 -> ${ROOT}/eval_rgbt_${name}/checkpoint-*.jsonl"

    set_status "eval_rec_${name}"
    for ck in $(ls -d "${root}"/checkpoint-* 2>/dev/null | sort -t- -k2 -n); do
        local ckn; ckn=$(basename "$ck")
        log "[$name] rec zeroshot: $ckn"
        SGEO_CKPT_ROOT="$root" BEST_CHECKPOINT="$ckn" \
            ROOT_OUTPUT_DIR="${ROOT}/eval_rec_${name}" \
            bash evaluation/run_eval_rgbt_rec_locany.sh >> "$DRIVER_LOG" 2>&1 \
            || log "WARNING: [$name/$ckn] rec 评测返回非零 (继续)"
    done
    log "[$name] rec 评测结束 -> ${ROOT}/eval_rec_${name}/checkpoint-*.jsonl"
}

run_pair base   "${ROOT}/dualout_base"
run_pair projgv "${ROOT}/dualout_proj_gv"
run_pair vitgv  "${ROOT}/dualout_vit_gv"

log "24 checkpoint 对比评测全部完成"
log "结果: ${ROOT}/eval_rgbt_{base,projgv,vitgv}/ 与 ${ROOT}/eval_rec_{base,projgv,vitgv}/ (各 8 个 jsonl)"
set_status "ALL_EVAL_DONE"
