#!/bin/bash
set -euo pipefail

VRAM_THRESHOLD_MIB=30000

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
REPO_ROOT="$(dirname "${SCRIPT_DIR}")"
# 本仓代码优先 (eval worker 走 checkpoint 自带 remote code; 分析工具 import 本仓)
export PYTHONPATH="$(dirname "${SCRIPT_DIR}"):${PYTHONPATH:-}"
PYTHON_SCRIPT_PATH="${SCRIPT_DIR}/locany_rec_eval_worker_rgbt.py"

GPU_INDICES_STR="${GPU_INDICES_STR:-0,1,2,3}"
VISIBLE_FOLDER="${VISIBLE_FOLDER:-/path/to/REC/Visible}"
THERMAL_FOLDER="${THERMAL_FOLDER:-/path/to/REC/Thermal}"
ANNOTATION_FILE="${ANNOTATION_FILE:-/path/to/REC/LLVIP-REC-zeroshot-2000-en.jsonl}"

RESULTS_JSON="${RESULTS_JSON:-}"
METHOD_NAME="std-lvlm"
ROOT_OUTPUT_DIR="${ROOT_OUTPUT_DIR:-${REPO_ROOT}/outputs/eval_rec}"
BATCH_SIZE=1
NUM_WORKERS=4
MAX_NEW_TOKENS=4096
GENERATION_MODE="hybrid"
SLEEP_INTERVAL=5

CHECKPOINT_ROOT="${FEAFUSION_CKPT_ROOT:-${REPO_ROOT}/outputs/train_mm_rgbt_alignment}"
BEST_CHECKPOINT=$(RESULTS_JSON="${RESULTS_JSON:-}" CHECKPOINT_ROOT="${CHECKPOINT_ROOT}" python3 - <<'PY'
import json, os
path = os.environ.get("RESULTS_JSON", "")
if path and os.path.isfile(path):
    for item in json.load(open(path, "r", encoding="utf-8"))["results"]:
        if item["method"] == "std-lvlm":
            print(item["best_checkpoint"])
            break
    else:
        raise SystemExit("best checkpoint not found for method: std-lvlm")
else:
    ckpts = [c for c in os.listdir(os.environ["CHECKPOINT_ROOT"])
             if c.startswith("checkpoint-")]
    ckpts.sort(key=lambda c: int(c.split("-")[1]))
    if not ckpts:
        raise SystemExit("no checkpoint found under CHECKPOINT_ROOT")
    print(ckpts[-1])
PY
)
MODEL_PATHS_ARRAY=("${CHECKPOINT_ROOT}/${BEST_CHECKPOINT}")

if [ ! -f "$PYTHON_SCRIPT_PATH" ]; then
  echo "Error: Python script not found: $PYTHON_SCRIPT_PATH"; exit 1
fi
if [ ! -d "${MODEL_PATHS_ARRAY[0]}" ]; then
  echo "Error: checkpoint not found: ${MODEL_PATHS_ARRAY[0]}"; exit 1
fi
if [ ! -f "$ANNOTATION_FILE" ]; then
  echo "Error: annotation file not found: $ANNOTATION_FILE"; exit 1
fi
if [ ! -d "$VISIBLE_FOLDER" ]; then
  echo "Error: visible folder not found: $VISIBLE_FOLDER"; exit 1
fi
if [ ! -d "$THERMAL_FOLDER" ]; then
  echo "Error: thermal folder not found: $THERMAL_FOLDER"; exit 1
fi

IFS=',' read -r -a GPU_ARRAY <<< "$GPU_INDICES_STR"
NUM_GPUS=${#GPU_ARRAY[@]}
NUM_CHUNKS=$NUM_GPUS

mkdir -p "$ROOT_OUTPUT_DIR"

declare -a ALL_TASKS_MODEL_PATH
declare -a ALL_TASKS_FINAL_NAME
declare -a ALL_TASKS_CHUNK_INDEX
declare -a ALL_TASKS_BASE_OUTPUT_DIR
declare -a ALL_TASKS_MODEL_IDX
declare -a GENERATED_FINAL_NAMES
declare -a MODEL_CHUNKS_COMPLETED_COUNT

for idx in "${!MODEL_PATHS_ARRAY[@]}"; do
    MODEL_CHUNKS_COMPLETED_COUNT[$idx]=0
done

task_id_counter=0
for model_idx in "${!MODEL_PATHS_ARRAY[@]}"; do
    current_model_path="${MODEL_PATHS_ARRAY[$model_idx]}"
    current_final_name="$(basename "$current_model_path")"
    GENERATED_FINAL_NAMES[$model_idx]="$current_final_name"
    current_base_output_dir="${ROOT_OUTPUT_DIR}"

    for (( chunk_idx=0; chunk_idx<NUM_CHUNKS; chunk_idx++ )); do
        ALL_TASKS_MODEL_PATH[$task_id_counter]="$current_model_path"
        ALL_TASKS_FINAL_NAME[$task_id_counter]="$current_final_name"
        ALL_TASKS_CHUNK_INDEX[$task_id_counter]=$chunk_idx
        ALL_TASKS_BASE_OUTPUT_DIR[$task_id_counter]="$current_base_output_dir"
        ALL_TASKS_MODEL_IDX[$task_id_counter]=$model_idx
        ((task_id_counter+=1))
    done
done
TOTAL_TASKS=$task_id_counter

merge_model_output() {
    local m_idx=$1
    local f_name="${GENERATED_FINAL_NAMES[$m_idx]}"
    local base_dir="${ROOT_OUTPUT_DIR}"
    local pattern="${base_dir}/${f_name}_chunk_*_of_${NUM_CHUNKS}.jsonl"
    local target="${base_dir}/${f_name}.jsonl"

    echo "Merging completed chunks for ${f_name} ..."
    ls ${pattern} 2>/dev/null | sort -V | xargs cat > "${target}" 2>/dev/null || true
    if [ -s "${target}" ]; then
        rm -f ${pattern}
        rm -f "${base_dir}/${f_name}_log_chunk_"*".log"
        echo "Merged file saved to ${target}"
    else
        echo "Merge failed or empty target for ${f_name}"
    fi
}

declare -a GPU_PIDS
declare -A PID_TO_TASK_ID

for (( i=0; i<NUM_GPUS; i++ )); do GPU_PIDS[$i]=0; done

completed_tasks_count=0
next_task_to_launch_idx=0

while (( completed_tasks_count < TOTAL_TASKS )); do
    for gpu_idx in "${!GPU_PIDS[@]}"; do
        pid="${GPU_PIDS[$gpu_idx]}"
        if [[ "$pid" -ne 0 ]] && ! kill -0 "$pid" 2>/dev/null; then
            finished_task_id="${PID_TO_TASK_ID[$pid]}"
            finished_model_idx="${ALL_TASKS_MODEL_IDX[$finished_task_id]}"
            GPU_PIDS[$gpu_idx]=0
            unset 'PID_TO_TASK_ID[$pid]'
            ((completed_tasks_count+=1))
            ((MODEL_CHUNKS_COMPLETED_COUNT[$finished_model_idx]+=1))
            if [ "${MODEL_CHUNKS_COMPLETED_COUNT[$finished_model_idx]}" -eq "${NUM_CHUNKS}" ]; then
                merge_model_output "$finished_model_idx"
            fi
        fi
    done

    if (( next_task_to_launch_idx < TOTAL_TASKS )); then
        for gpu_idx in "${!GPU_PIDS[@]}"; do
            if [[ "${GPU_PIDS[$gpu_idx]}" -eq 0 ]]; then
                if (( next_task_to_launch_idx >= TOTAL_TASKS )); then
                    break
                fi

                task_model_path="${ALL_TASKS_MODEL_PATH[$next_task_to_launch_idx]}"
                task_final_name="${ALL_TASKS_FINAL_NAME[$next_task_to_launch_idx]}"
                task_chunk_index="${ALL_TASKS_CHUNK_INDEX[$next_task_to_launch_idx]}"
                task_base_output_dir="${ALL_TASKS_BASE_OUTPUT_DIR[$next_task_to_launch_idx]}"
                assigned_gpu_id="${GPU_ARRAY[$gpu_idx]}"
                log_file="${task_base_output_dir}/${task_final_name}_log_chunk_${task_chunk_index}_gpu_${assigned_gpu_id}.log"

                echo "Launching ${task_final_name} chunk ${task_chunk_index} on GPU ${assigned_gpu_id}"

                CUDA_VISIBLE_DEVICES="$assigned_gpu_id" python "$PYTHON_SCRIPT_PATH" \
                    --cuda-devices "$assigned_gpu_id" \
                    --model-path "$task_model_path" \
                    --visible-folder "$VISIBLE_FOLDER" \
                    --thermal-folder "$THERMAL_FOLDER" \
                    --annotation-file "$ANNOTATION_FILE" \
                    --num-chunks "$NUM_CHUNKS" \
                    --chunk-index "$task_chunk_index" \
                    --base-output-dir "$task_base_output_dir" \
                    --final-name "$task_final_name" \
                    --batch-size "$BATCH_SIZE" \
                    --num-workers "$NUM_WORKERS" \
                    --max-new-tokens "$MAX_NEW_TOKENS" \
                    --generation-mode "$GENERATION_MODE" > "$log_file" 2>&1 &

                new_pid=$!
                GPU_PIDS[$gpu_idx]=$new_pid
                PID_TO_TASK_ID[$new_pid]=$next_task_to_launch_idx
                ((next_task_to_launch_idx+=1))
            fi
        done
    fi

    if (( completed_tasks_count < TOTAL_TASKS )); then
        sleep "$SLEEP_INTERVAL"
    fi
done

echo "All LocateAnything RGB-T REC evaluation tasks completed."
