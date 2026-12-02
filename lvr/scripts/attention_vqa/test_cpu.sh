#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
python_bin="${1:-python3.11}"
cd "$repo_root"
export CUDA_VISIBLE_DEVICES=""
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTHONDONTWRITEBYTECODE=1
"$python_bin" -m pytest tests/attention_vqa -q -p no:cacheprovider
"$python_bin" - <<'PY'
import ast
from pathlib import Path

files = [Path('experiments/__init__.py')]
for directory in ('experiments/attention_vqa', 'tests/attention_vqa'):
    files.extend(Path(directory).rglob('*.py'))
for path in files:
    ast.parse(path.read_text(), filename=str(path))
print(f'Syntax OK: {len(files)} new Python files')
PY
