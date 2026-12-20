#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUNDLE_DIR="$ROOT_DIR/remote_bundle"
STAGE_DIR="$BUNDLE_DIR/jetarm_vla_baseline_remote"
ARCHIVE_PATH="$BUNDLE_DIR/jetarm_vla_baseline_remote.tar.gz"

rm -rf "$STAGE_DIR"
mkdir -p "$STAGE_DIR/training_exports"

cp "$ROOT_DIR/action_vector.py" "$STAGE_DIR/"
cp "$ROOT_DIR/vla_dataset.py" "$STAGE_DIR/"
cp "$ROOT_DIR/train_vla_baseline.py" "$STAGE_DIR/"
cp "$ROOT_DIR/infer_vla_baseline.py" "$STAGE_DIR/"
cp "$ROOT_DIR/requirements-vla-baseline.txt" "$STAGE_DIR/"
cp "$ROOT_DIR/REMOTE_TRAINING.md" "$STAGE_DIR/"
cp -r "$ROOT_DIR/training_exports/balanced_v1_portable" "$STAGE_DIR/training_exports/"

mkdir -p "$BUNDLE_DIR"
tar -czf "$ARCHIVE_PATH" -C "$BUNDLE_DIR" "jetarm_vla_baseline_remote"

echo "Created: $ARCHIVE_PATH"
