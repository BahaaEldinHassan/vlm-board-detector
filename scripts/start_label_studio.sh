#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

export LABEL_STUDIO_LOCAL_FILES_SERVING_ENABLED=true
export LABEL_STUDIO_LOCAL_FILES_DOCUMENT_ROOT="$ROOT"

if command -v label-studio >/dev/null 2>&1; then
  RUNNER=(label-studio start --data-dir "$ROOT/.label-studio")
else
  if ! command -v uvx >/dev/null 2>&1; then
    if [ -x "$HOME/.local/bin/uvx" ]; then
      UVX="$HOME/.local/bin/uvx"
    else
      echo "Neither label-studio nor uvx was found. Install Label Studio with: pip install label-studio"
      exit 1
    fi
  else
    UVX="$(command -v uvx)"
  fi
  RUNNER=("$UVX" label-studio start --data-dir "$ROOT/.label-studio")
fi

echo "Starting Label Studio with local file serving enabled."
echo "Document root: $ROOT"
echo "Import tasks from: label_studio/tasks/board_tasks.json"
echo "Use labeling config: label_studio/board_bbox_config.xml"

"${RUNNER[@]}"
