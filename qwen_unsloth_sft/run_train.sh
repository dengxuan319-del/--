#!/usr/bin/env bash
set -euo pipefail

BASE_DIR="${BASE_DIR:-/vepfs/group03/dsy}"
PROJECT_DIR="${PROJECT_DIR:-${BASE_DIR}/qwen_unsloth_sft}"
VENV_DIR="${VENV_DIR:-${BASE_DIR}/venvs/qwen-unsloth}"
DATASET_PATH="${1:-${DATASET_PATH:-${BASE_DIR}/data/train.jsonl}}"
OUTPUT_DIR="${2:-${OUTPUT_DIR:-${BASE_DIR}/outputs/qwen-unsloth-lora}}"
MODEL_NAME="${3:-${BASE_MODEL_NAME:-Qwen/Qwen3-4B}}"

shift $(( $# > 3 ? 3 : $# ))

if [[ ! -f "${PROJECT_DIR}/env.sh" ]]; then
  echo "Missing ${PROJECT_DIR}/env.sh"
  echo "Run setup_env.sh first."
  exit 1
fi

# shellcheck disable=SC1091
source "${PROJECT_DIR}/env.sh"
# shellcheck disable=SC1091
source "${VENV_DIR}/bin/activate"

python "${PROJECT_DIR}/train_sft.py" \
  --dataset-path "${DATASET_PATH}" \
  --output-dir "${OUTPUT_DIR}" \
  --model-name "${MODEL_NAME}" \
  "$@"
