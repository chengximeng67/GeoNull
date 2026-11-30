#!/bin/bash
# 仓库根: 自动向上查找 pyproject.toml (可用 REPO_ROOT 覆盖)
if [ -z "${REPO_ROOT:-}" ]; then
    REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
    while [ ! -f "${REPO_ROOT}/pyproject.toml" ] && [ "${REPO_ROOT}" != "/" ]; do
        REPO_ROOT="$(dirname "${REPO_ROOT}")"
    done
    export REPO_ROOT
fi
# RGB-T LocateAnything 评测链 (Route B 数据: RGB-T-REC/All/Jsonl/{rec,det}_test_clean.jsonl)
# 用法:
#   EVAL_TASK=rec  bash evaluation/run_eval_rgbt_locany.sh     # 只跑 REC
#   EVAL_TASK=det  bash evaluation/run_eval_rgbt_locany.sh     # 只跑 DET
#   EVAL_TASK=both bash evaluation/run_eval_rgbt_locany.sh     # 依次跑 REC + DET (默认)
#   MODELS="/path/ckpt-20 /path/ckpt-40" EVAL_TASK=rec bash evaluation/run_eval_rgbt_locany.sh
set -euo pipefail

VRAM_THRESHOLD_MIB="${VRAM_THRESHOLD_MIB:-30000}"
SLEEP_BETWEEN_TASKS=5

echo "Performing a one-time check on GPU 0 VRAM usage."
echo "Waiting for it to be below ${VRAM_THRESHOLD_MIB} MiB before starting the job sequence..."

while true; do
    used_mib_str=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 0 2>/dev/null || true)
    if [[ "$used_mib_str" =~ ^[0-9]+$ ]]; then
        used_mib="$used_mib_str"
        if [ "$used_mib" -lt "$VRAM_THRESHOLD_MIB" ]; then
            echo "GPU 0 VRAM usage is ${used_mib} MiB (< ${VRAM_THRESHOLD_MIB} MiB). Starting evaluation runs..."
            break
        fi
    fi
    echo "GPU 0 not ready yet. Waiting 60 seconds..."
    sleep 60
done

# 运行环境: 设置 CONDA_SH (conda.sh 路径) 与 CONDA_ENV 即可自动激活

if [ -n "${CONDA_SH:-}" ] && [ -f "${CONDA_SH}" ]; then source "${CONDA_SH}"; fi
if [ -n "${CONDA_ENV:-}" ]; then conda activate "${CONDA_ENV}"; fi
SCRIPT_DIR=$( cd -- "$( dirname -- "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )
# 本仓代码优先 (eval worker 走 checkpoint 自带 remote code; 分析工具 import 本仓)
export PYTHONPATH="$(dirname "${SCRIPT_DIR}"):${PYTHONPATH:-}"

# ---------------- 数据 (RGB-T-REC/All) ----------------
# 评测数据为 person_only 版: det 全 person (2988 图/9384 框),
# rec 纯 person LLVIP (1333 条); 该版本同时剔除 RGBTDP 来源数据。
# 若需换回 clean 版 (det 含 vehicle 805 样本), 改回 Jsonl/{rec,det}_test_clean.jsonl
BASE_DATA_DIR="${BASE_DATA_DIR:-/path/to/RGB-T-REC/All}"
VISIBLE_FOLDER="${BASE_DATA_DIR}/Visible"
THERMAL_FOLDER="${BASE_DATA_DIR}/Thermal"
# 标注可用 env 覆写 (默认 = person_only 常规测试集; extra 扩充集示例:
#   DET_ANNOTATION=$BASE_DATA_DIR/Jsonl_person_only/det_test_extra.jsonl)
REC_ANNOTATION="${REC_ANNOTATION:-${BASE_DATA_DIR}/Jsonl_person_only/rec_test.jsonl}"
DET_ANNOTATION="${DET_ANNOTATION:-${BASE_DATA_DIR}/Jsonl_person_only/det_test.jsonl}"

for f in "$REC_ANNOTATION" "$DET_ANNOTATION"; do
    if [ ! -f "$f" ]; then echo "Error: annotation not found: $f"; exit 1; fi
done

# ---------------- 评测任务与模型 ----------------
EVAL_TASK="${EVAL_TASK:-both}"                 # rec | det | both
GPU_INDICES_STR="${GPU_INDICES:-0,1,2,3}"
# 默认=主对比格 bbase (旧名 eval_rgbt_dualvision 已废弃); 其他格必须显式传 ROOT_OUTPUT_DIR
ROOT_OUTPUT_DIR="${ROOT_OUTPUT_DIR:-${REPO_ROOT}/outputs/eval_rgbt}"  # 独立输出根
BATCH_SIZE=1
NUM_WORKERS=4
MAX_NEW_TOKENS=2048
GENERATION_MODE="hybrid"
SLEEP_INTERVAL=5

# 模型列表: 默认只评 Route B 初始基座 (管线冒烟); 训练后用 MODELS= 覆盖为 checkpoint 列表
if [ -n "${MODELS:-}" ]; then
    MODEL_PATHS_ARRAY=($MODELS)
elif [ -n "${CKPT_ROOT:-}" ] && [ -d "$CKPT_ROOT" ]; then
    MODEL_PATHS_ARRAY=($(ls -d "${CKPT_ROOT}"/checkpoint-* 2>/dev/null | sort -t- -k2 -n))
else
    MODEL_PATHS_ARRAY=(${REPO_ROOT}/LocateAnything-3B)
fi
if [ "${#MODEL_PATHS_ARRAY[@]}" -eq 0 ]; then
    echo "Error: no model checkpoints found"; exit 1
fi
echo "Models to evaluate: ${MODEL_PATHS_ARRAY[*]}"

IFS=',' read -r -a GPU_ARRAY <<< "$GPU_INDICES_STR"
NUM_GPUS=${#GPU_ARRAY[@]}
NUM_CHUNKS=$NUM_GPUS

# 任务 → (worker 脚本, 标注文件)
declare -A TASK_WORKER=(
  [rec]="${SCRIPT_DIR}/locany_rec_eval_worker_rgbt.py"
  [det]="${SCRIPT_DIR}/locany_eval_worker_rgbt.py"
)
declare -A TASK_ANNOTATION=(
  [rec]="$REC_ANNOTATION"
  [det]="$DET_ANNOTATION"
)

if [ "$EVAL_TASK" != "rec" ] && [ "$EVAL_TASK" != "det" ] && [ "$EVAL_TASK" != "both" ]; then
    echo "Error: EVAL_TASK must be rec|det|both"; exit 1
fi
TASK_LIST=()
if [ "$EVAL_TASK" == "rec" ] || [ "$EVAL_TASK" == "both" ]; then TASK_LIST+=(rec); fi
if [ "$EVAL_TASK" == "det" ] || [ "$EVAL_TASK" == "both" ]; then TASK_LIST+=(det); fi

mkdir -p "$ROOT_OUTPUT_DIR"

merge_task_output() {
    local task=$1; local f_name=$2
    local base_dir="${ROOT_OUTPUT_DIR}/${task}/${f_name}"
    local pattern="${base_dir}/${f_name}_chunk_*_of_${NUM_CHUNKS}.jsonl"
    local target="${base_dir}/${f_name}.jsonl"

    echo "Merging completed chunks for [${task}] ${f_name} ..."
    ls ${pattern} 2>/dev/null | sort -V | xargs cat > "${target}" 2>/dev/null || true
    if [ -s "${target}" ]; then
        rm -f ${pattern}
        rm -f "${base_dir}"/*_log_chunk_*.log
        echo "Merged file saved to ${target}"
    else
        echo "Merge failed or empty target for [${task}] ${f_name}"
    fi
}

# ---------------- 任务队列: task × model × chunk ----------------
declare -a Q_TASK Q_MODEL_PATH Q_FINAL_NAME Q_CHUNK Q_BASE_DIR Q_MODEL_IDX
declare -A M_CHUNKS_DONE      # 键: "${task}__${m_idx}" — 分任务计数
for task in "${TASK_LIST[@]}"; do
    for m_idx in "${!MODEL_PATHS_ARRAY[@]}"; do M_CHUNKS_DONE["${task}__${m_idx}"]=0; done
done

task_id=0
for task in "${TASK_LIST[@]}"; do
    for m_idx in "${!MODEL_PATHS_ARRAY[@]}"; do
        mp="${MODEL_PATHS_ARRAY[$m_idx]}"
        fn="task_${task}__$(basename "$(dirname "$mp")")__$(basename "$mp")"
        base_dir="${ROOT_OUTPUT_DIR}/${task}/${fn}"
        mkdir -p "$base_dir"
        for (( c=0; c<NUM_CHUNKS; c++ )); do
            Q_TASK[$task_id]=$task
            Q_MODEL_PATH[$task_id]="$mp"
            Q_FINAL_NAME[$task_id]="$fn"
            Q_CHUNK[$task_id]=$c
            Q_BASE_DIR[$task_id]="$base_dir"
            Q_MODEL_IDX[$task_id]=$m_idx
            ((task_id+=1))
        done
    done
done
TOTAL_TASKS=$task_id
echo "Total tasks: ${TOTAL_TASKS} (${#TASK_LIST[@]} task(s) × ${#MODEL_PATHS_ARRAY[@]} model(s) × ${NUM_CHUNKS} chunk(s))"

# ---------------- GPU 工作池调度 ----------------
declare -a GPU_PIDS
declare -A PID_TO_TASK_ID
for (( i=0; i<NUM_GPUS; i++ )); do GPU_PIDS[$i]=0; done
completed=0
next=0

while (( completed < TOTAL_TASKS )); do
    for gpu_idx in "${!GPU_PIDS[@]}"; do
        pid="${GPU_PIDS[$gpu_idx]}"
        if [[ "$pid" -ne 0 ]] && ! kill -0 "$pid" 2>/dev/null; then
            t="${PID_TO_TASK_ID[$pid]}"
            m_idx="${Q_MODEL_IDX[$t]}"
            done_key="${Q_TASK[$t]}__${m_idx}"
            GPU_PIDS[$gpu_idx]=0
            unset "PID_TO_TASK_ID[$pid]"
            ((completed+=1))
            ((M_CHUNKS_DONE["$done_key"]+=1))
            if [ "${M_CHUNKS_DONE[$done_key]}" -eq "${NUM_CHUNKS}" ]; then
                merge_task_output "${Q_TASK[$t]}" "${Q_FINAL_NAME[$t]}"
            fi
        fi
    done

    if (( next < TOTAL_TASKS )); then
        for gpu_idx in "${!GPU_PIDS[@]}"; do
            [[ "${GPU_PIDS[$gpu_idx]}" -ne 0 ]] && continue
            (( next >= TOTAL_TASKS )) && break

            t=$next
            task="${Q_TASK[$t]}"; mp="${Q_MODEL_PATH[$t]}"; fn="${Q_FINAL_NAME[$t]}"
            c="${Q_CHUNK[$t]}"; base_dir="${Q_BASE_DIR[$t]}"
            gpu_id="${GPU_ARRAY[$gpu_idx]}"
            worker="${TASK_WORKER[$task]}"
            log_file="${base_dir}/${fn}_log_chunk_${c}_gpu_${gpu_id}.log"

            extra_args=(--annotation-file "${TASK_ANNOTATION[$task]}")

            echo "Launching [${task}] ${fn} chunk ${c} on GPU ${gpu_id}"
            CUDA_VISIBLE_DEVICES="$gpu_id" python "$worker" \
                --cuda-devices "$gpu_id" \
                --model-path "$mp" \
                --visible-folder "$VISIBLE_FOLDER" \
                --thermal-folder "$THERMAL_FOLDER" \
                "${extra_args[@]}" \
                --num-chunks "$NUM_CHUNKS" \
                --chunk-index "$c" \
                --base-output-dir "$base_dir" \
                --final-name "$fn" \
                --batch-size "$BATCH_SIZE" \
                --num-workers "$NUM_WORKERS" \
                --max-new-tokens "$MAX_NEW_TOKENS" \
                --generation-mode "$GENERATION_MODE" > "$log_file" 2>&1 &

            new_pid=$!
            GPU_PIDS[$gpu_idx]=$new_pid
            PID_TO_TASK_ID[$new_pid]=$t
            ((next+=1))
        done
    fi

    if (( completed < TOTAL_TASKS )); then
        sleep "$SLEEP_INTERVAL"
    fi
done

echo "All LocateAnything RGB-T evaluation tasks completed (tasks: ${TASK_LIST[*]})."
