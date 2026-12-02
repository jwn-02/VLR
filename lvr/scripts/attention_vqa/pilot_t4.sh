#!/usr/bin/env bash
set -euo pipefail
repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$repo_root"
"${LVR_PYTHON:-python}" -m experiments.attention_vqa.server_run --stage pilot "$@"
