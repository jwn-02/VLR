#!/usr/bin/env bash
set -euo pipefail
repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$repo_root"
lvr_env="${1:-.venv-lvr-gpu}"
if [[ -e "$lvr_env" ]]; then
  echo "Refusing to modify an existing environment: $lvr_env" >&2
  exit 1
fi
python3.11 -m venv "$lvr_env"
"$lvr_env/bin/python" -m pip install --upgrade pip
"$lvr_env/bin/python" -m pip install torch==2.6.0 torchvision==0.21.0 \
  --index-url "${LVR_TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu124}"
"$lvr_env/bin/python" -m pip install -r experiments/attention_vqa/requirements-gpu.txt
"$lvr_env/bin/python" -m pip check
echo "Environment ready: $lvr_env (no checkpoint was downloaded)"
