#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PROJECT_DIR=$(cd "${SCRIPT_DIR}/.." && pwd)

# Select the backend and its environment config.
if [ $# -gt 0 ]; then
    case "$1" in
        qwen|blip2)
            MODEL="$1"
            shift
            ;;
    esac
fi

MODEL=${MODEL:-qwen}
CONFIG_PATH=${CONFIG_PATH:-"${PROJECT_DIR}/configs/${MODEL}.env"}

if [ ! -f "${CONFIG_PATH}" ]; then
    echo "Config not found: ${CONFIG_PATH}" >&2
    exit 1
fi

source "${CONFIG_PATH}"

cd "${PROJECT_DIR}"

if [ -n "${CONDA_ENV:-}" ] && command -v conda >/dev/null 2>&1; then
    eval "$(conda shell.bash hook)"
    if [ "${CONDA_DEFAULT_ENV:-}" != "${CONDA_ENV}" ]; then
        conda activate "${CONDA_ENV}"
    fi
fi

GPU=${GPU:-0}
SEEDS=${SEEDS:-${SEED:-"256 512 1024"}}
IMG_DATA=${IMG_DATA:-coco}
STOP_IMG=${STOP_IMG:-1000}
DATA_ROOT=${DATA_ROOT:-./data}
DATASET_DIR=${DATASET_DIR:-}
STAGE1_ITER=${STAGE1_ITER:-100}
STAGE2_ITER=${STAGE2_ITER:-100}
STAGE1_PROMPT=${STAGE1_PROMPT:-150}
STAGE2_PROMPT=${STAGE2_PROMPT:-200}
EPSILON=${EPSILON:-0.032}
STEP_SIZE=${STEP_SIZE:-0.0039}
STAGE2_EPSILON=${STAGE2_EPSILON:-${EPSILON}}
STAGE2_STEP_SIZE=${STAGE2_STEP_SIZE:-${STEP_SIZE}}
TEMPERATURE=${TEMPERATURE:-1.0}
TOP_P=${TOP_P:-0.9}
BASELINE_REP=${BASELINE_REP:-1.0}
REPETITION_PENALTY=${REPETITION_PENALTY:-1.0}
STAGE2_REPETITION_PENALTY=${STAGE2_REPETITION_PENALTY:-1.0}
MIN_SAFE_MAX_LENGTH=${MIN_SAFE_MAX_LENGTH:-48}
MAX_SAFE_MAX_LENGTH=${MAX_SAFE_MAX_LENGTH:-512}
BOTTLENECK_COMPRESSION_RATIO=${BOTTLENECK_COMPRESSION_RATIO:-0.1}
BOTTLENECK_INFORMATION_WEIGHT=${BOTTLENECK_INFORMATION_WEIGHT:-0.1}
S1_L1=${S1_L1:-2.0}
S1_L2=${S1_L2:-1.0}
S1_L3=${S1_L3:-1.0}
S2_L1=${S2_L1:-2.0}
S2_L2=${S2_L2:-3.0}
S2_L3=${S2_L3:-1.0}
EVAL_ITERATIONS=${EVAL_ITERATIONS:-3}
SAMPLES_PER_ITERATION=${SAMPLES_PER_ITERATION:-1}
WARMUP_ITERATIONS=${WARMUP_ITERATIONS:-2}
WARMUP_MAX_NEW_TOKENS=${WARMUP_MAX_NEW_TOKENS:-50}

MODEL_ARGS=()
EXTRA_ARGS=()
LOSS_ARGS=()

# Map shared environment variables to backend-specific CLI arguments.
case "${MODEL}" in
    qwen)
        MODEL_PATH=${MODEL_PATH:-Qwen/Qwen2.5-VL-7B-Instruct}
        QWEN_IMAGE_SIZE=${QWEN_IMAGE_SIZE:-224}
        QWEN_MIN_IMAGE_SIZE=${QWEN_MIN_IMAGE_SIZE:-56}
        IMAGE_MIN_PIXELS=${IMAGE_MIN_PIXELS:-$((QWEN_MIN_IMAGE_SIZE * QWEN_MIN_IMAGE_SIZE))}
        IMAGE_MAX_PIXELS=${IMAGE_MAX_PIXELS:-$((QWEN_IMAGE_SIZE * QWEN_IMAGE_SIZE))}
        MODEL_ARGS=(--model_path "${MODEL_PATH}" --image_size "${QWEN_IMAGE_SIZE}" --image_min_pixels "${IMAGE_MIN_PIXELS}" --image_max_pixels "${IMAGE_MAX_PIXELS}")
        EXTRA_ARGS=(--bottleneck_information_weight "${BOTTLENECK_INFORMATION_WEIGHT}" --eval_iterations "${EVAL_ITERATIONS}" --samples_per_iteration "${SAMPLES_PER_ITERATION}" --warmup_iterations "${WARMUP_ITERATIONS}" --warmup_max_new_tokens "${WARMUP_MAX_NEW_TOKENS}")
        LOSS_ARGS=(--stage1_w_length "${S1_L1}" --stage1_w_cross_modal "${S1_L2}" --stage1_w_extreme_bottleneck "${S1_L3}" --stage2_w_length "${S2_L1}" --stage2_w_cross_modal "${S2_L2}" --stage2_w_extreme_bottleneck "${S2_L3}")
        ;;
    blip2)
        MODEL_NAME=${MODEL_NAME:-blip2_opt}
        MODEL_TYPE=${MODEL_TYPE:-pretrain_opt2.7b}
        MODEL_ARGS=(--model_name "${MODEL_NAME}" --model_type "${MODEL_TYPE}")
        EXTRA_ARGS=(--bottleneck_information_weight "${BOTTLENECK_INFORMATION_WEIGHT}" --eval_iterations "${EVAL_ITERATIONS}" --samples_per_iteration "${SAMPLES_PER_ITERATION}" --warmup_iterations "${WARMUP_ITERATIONS}" --warmup_max_new_tokens "${WARMUP_MAX_NEW_TOKENS}")
        LOSS_ARGS=(--stage1_w_length "${S1_L1}" --stage1_w_cross_modal "${S1_L2}" --stage1_w_extreme_bottleneck "${S1_L3}" --stage2_w_length "${S2_L1}" --stage2_w_cross_modal "${S2_L2}" --stage2_w_extreme_bottleneck "${S2_L3}")
        ;;
    *)
        echo "Unsupported model: ${MODEL}" >&2
        exit 1
        ;;
esac

# Run each seed through the public JPPO entry point.
for SEED in ${SEEDS}; do
    echo "========================================================================="
    echo "JPPO ${MODEL} - L1+L2+L3"
    echo "========================================================================="
    echo "GPU=${GPU}, IMG_DATA=${IMG_DATA}, STOP_IMG=${STOP_IMG}, SEED=${SEED}"
    echo "DATA_ROOT=${DATA_ROOT}"
    if [ -n "${DATASET_DIR}" ]; then
        echo "DATASET_DIR=${DATASET_DIR}"
    fi
    echo "Stage1: L1=${S1_L1}, L2=${S1_L2}, L3=${S1_L3}"
    echo "Stage2: L1=${S2_L1}, L2=${S2_L2}, L3=${S2_L3}"
    echo "========================================================================="
    echo ""

    python jppo.py \
        --model "${MODEL}" \
        --gpu "${GPU}" \
        --seed "${SEED}" \
        "${MODEL_ARGS[@]}" \
        --img_data "${IMG_DATA}" \
        --stop_img "${STOP_IMG}" \
        --data_root "${DATA_ROOT}" \
        --dataset_dir "${DATASET_DIR}" \
        --epsilon "${EPSILON}" \
        --step_size "${STEP_SIZE}" \
        --stage2_epsilon "${STAGE2_EPSILON}" \
        --stage2_step_size "${STAGE2_STEP_SIZE}" \
        --stage1_prompt_length "${STAGE1_PROMPT}" \
        --stage2_prompt_length "${STAGE2_PROMPT}" \
        --stage1_iterations "${STAGE1_ITER}" \
        --stage2_iterations "${STAGE2_ITER}" \
        --min_safe_max_length "${MIN_SAFE_MAX_LENGTH}" \
        --max_safe_max_length "${MAX_SAFE_MAX_LENGTH}" \
        --temperature "${TEMPERATURE}" \
        --top_p "${TOP_P}" \
        --stage2_temperature "${TEMPERATURE}" \
        --stage2_top_p "${TOP_P}" \
        --baseline_repetition_penalty "${BASELINE_REP}" \
        --repetition_penalty "${REPETITION_PENALTY}" \
        --stage2_repetition_penalty "${STAGE2_REPETITION_PENALTY}" \
        --bottleneck_compression_ratio "${BOTTLENECK_COMPRESSION_RATIO}" \
        "${LOSS_ARGS[@]}" \
        "${EXTRA_ARGS[@]}" \
        "$@"
done
