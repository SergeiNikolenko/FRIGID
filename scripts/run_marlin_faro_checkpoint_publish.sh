#!/bin/bash

set -euo pipefail


PUBLISH_ARGS=(
  --checkpoint "${MARLIN_PUBLISH_CHECKPOINT:?MARLIN_PUBLISH_CHECKPOINT is required}" \
  --artifact-name "${MARLIN_PUBLISH_ARTIFACT_NAME:?MARLIN_PUBLISH_ARTIFACT_NAME is required}"
)
if [[ -n "${MARLIN_PUBLISH_CHECKPOINT_SHA256:-}" ]]; then
  PUBLISH_ARGS+=(--expected-sha256 "$MARLIN_PUBLISH_CHECKPOINT_SHA256")
fi

python scripts/publish_marlin_checkpoint.py "${PUBLISH_ARGS[@]}"
