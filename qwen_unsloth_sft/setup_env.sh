#!/usr/bin/env bash
set -euo pipefail

BASE_DIR="${BASE_DIR:-/vepfs/group03/dsy}"
PROJECT_DIR="${PROJECT_DIR:-${BASE_DIR}/qwen_unsloth_sft}"
VENV_DIR="${VENV_DIR:-${BASE_DIR}/venvs/qwen-unsloth}"
CACHE_DIR="${CACHE_DIR:-${BASE_DIR}/.cache}"
TMP_DIR="${TMP_DIR:-${BASE_DIR}/tmp}"

DEFAULT_PIP_INDEX_URL="https://pkg.geely.com/artifactory/api/pypi/pypi/simple"
DEFAULT_PIP_EXTRA_INDEX_URL="https://pkg.geely.com/artifactory/api/pypi/nvidia-pypi-remote-hz/simple"

PARENT_DIR="$(dirname "${BASE_DIR}")"
if [[ ! -d "${PARENT_DIR}" ]]; then
  echo "Parent directory does not exist: ${PARENT_DIR}"
  echo "Please confirm your mounted personal path before running this script."
  exit 1
fi

mkdir -p \
  "${PROJECT_DIR}" \
  "${VENV_DIR}" \
  "${CACHE_DIR}/pip" \
  "${CACHE_DIR}/huggingface" \
  "${CACHE_DIR}/huggingface/hub" \
  "${CACHE_DIR}/huggingface/datasets" \
  "${CACHE_DIR}/torch_extensions" \
  "${CACHE_DIR}/triton" \
  "${BASE_DIR}/models" \
  "${BASE_DIR}/data" \
  "${BASE_DIR}/outputs" \
  "${TMP_DIR}"

cat > "${PROJECT_DIR}/env.sh" <<EOF
#!/usr/bin/env bash
export BASE_DIR="${BASE_DIR}"
export PROJECT_DIR="${PROJECT_DIR}"
export VENV_DIR="${VENV_DIR}"
export CACHE_DIR="${CACHE_DIR}"
export TMPDIR="${TMP_DIR}"

export PIP_INDEX_URL="\${PIP_INDEX_URL:-${DEFAULT_PIP_INDEX_URL}}"
export PIP_EXTRA_INDEX_URL="\${PIP_EXTRA_INDEX_URL:-${DEFAULT_PIP_EXTRA_INDEX_URL}}"
export PIP_CACHE_DIR="${CACHE_DIR}/pip"

export HF_HOME="${CACHE_DIR}/huggingface"
export HF_HUB_CACHE="${CACHE_DIR}/huggingface/hub"
export HF_DATASETS_CACHE="${CACHE_DIR}/huggingface/datasets"
export TRANSFORMERS_CACHE="${CACHE_DIR}/huggingface/hub"
export TORCH_HOME="${CACHE_DIR}/torch"
export TORCH_EXTENSIONS_DIR="${CACHE_DIR}/torch_extensions"
export TRITON_CACHE_DIR="${CACHE_DIR}/triton"

export CUDA_DEVICE_MAX_CONNECTIONS=1
EOF
chmod +x "${PROJECT_DIR}/env.sh"

export PIP_INDEX_URL="${PIP_INDEX_URL:-${DEFAULT_PIP_INDEX_URL}}"
export PIP_EXTRA_INDEX_URL="${PIP_EXTRA_INDEX_URL:-${DEFAULT_PIP_EXTRA_INDEX_URL}}"
export PIP_CACHE_DIR="${CACHE_DIR}/pip"
export HF_HOME="${CACHE_DIR}/huggingface"
export HF_HUB_CACHE="${CACHE_DIR}/huggingface/hub"
export HF_DATASETS_CACHE="${CACHE_DIR}/huggingface/datasets"
export TRANSFORMERS_CACHE="${CACHE_DIR}/huggingface/hub"
export TORCH_HOME="${CACHE_DIR}/torch"
export TORCH_EXTENSIONS_DIR="${CACHE_DIR}/torch_extensions"
export TRITON_CACHE_DIR="${CACHE_DIR}/triton"
export TMPDIR="${TMP_DIR}"
export CUDA_DEVICE_MAX_CONNECTIONS=1

python3 -m venv "${VENV_DIR}"
# shellcheck disable=SC1091
source "${VENV_DIR}/bin/activate"

python -m pip install --upgrade pip setuptools wheel
python -m pip install --upgrade torch torchvision torchaudio
python -m pip install --upgrade transformers datasets trl accelerate peft sentencepiece protobuf huggingface_hub modelscope
python -m pip install --upgrade --force-reinstall --no-cache-dir unsloth unsloth_zoo

python - <<'PY'
import sys

try:
    import torch
except Exception as exc:  # pragma: no cover - setup validation only
    print(f"Failed to import torch: {exc}")
    sys.exit(1)

print(f"torch={torch.__version__}")
print(f"cuda_available={torch.cuda.is_available()}")
print(f"device_count={torch.cuda.device_count()}")

if not torch.cuda.is_available():
    print("ERROR: CUDA is not available. This environment cannot start GPU training.")
    sys.exit(2)

for idx in range(torch.cuda.device_count()):
    print(f"gpu[{idx}]={torch.cuda.get_device_name(idx)}")
PY

echo
echo "Environment setup completed."
echo "Activate it with:"
echo "  source \"${PROJECT_DIR}/env.sh\""
echo "  source \"${VENV_DIR}/bin/activate\""
