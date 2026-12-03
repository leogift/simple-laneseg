#!/usr/bin/env bash
# Run the MPS checks on the Mac (module fwd/bwd, full-model forward, cost parity).
set -euo pipefail

export PYTORCH_ENABLE_MPS_FALLBACK=1

CONFIG="${1:-projects/configs/lanesegnet_regx800m_olv2_subset_A.py}"

echo "== module forward/backward (MPS) =="
python tools/check_mps_modules.py

echo "== full-model forward (MPS) =="
python tools/check_mps_model.py "$CONFIG" --height 256 --width 704 --stride 16

echo "== MPS match-cost parity (CPU) =="
python tools/verify_mps_costs.py
