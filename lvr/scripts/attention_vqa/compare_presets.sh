#!/usr/bin/env bash
set -euo pipefail
repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$repo_root"
python -m experiments.attention_vqa.run \
  --presets baseline lv_boost tl_boost dual_boost "$@"
