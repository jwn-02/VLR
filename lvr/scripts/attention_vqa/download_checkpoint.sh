#!/usr/bin/env bash
set -euo pipefail
if [[ $# -lt 2 || $# -gt 3 ]]; then
  echo "Usage: bash $0 MODEL_ID NEW_LOCAL_DIRECTORY [REVISION]" >&2
  exit 1
fi
python - "$@" <<'PY'
import json
import sys
from pathlib import Path
from huggingface_hub import HfApi, snapshot_download

repo, destination = sys.argv[1:3]
revision = sys.argv[3] if len(sys.argv) > 3 else 'main'
directory = Path(destination).expanduser().resolve()
if directory.exists():
    raise SystemExit(f'Refusing to overwrite checkpoint directory: {directory}')
commit = HfApi().model_info(repo, revision=revision).sha
snapshot_download(repo_id=repo, revision=commit, local_dir=str(directory))
(directory / 'lvr_source.json').write_text(json.dumps({
    'repo_id': repo, 'requested_revision': revision, 'resolved_revision': commit,
}, indent=2))
print(f'Checkpoint: {directory}\nRevision: {commit}')
PY
