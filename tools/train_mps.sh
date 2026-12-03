#!/usr/bin/env bash
# Convenience wrapper for tools/train_mps.py (Apple Silicon / CPU).
set -euo pipefail

export PYTORCH_ENABLE_MPS_FALLBACK="${PYTORCH_ENABLE_MPS_FALLBACK:-1}"
# Uncomment only if the default MPS watermark causes a spurious OOM:
# export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0

python tools/train_mps.py "$@"
