#!/usr/bin/env bash
# Build the LaneSegNet CPU environment (mmcv-full 1.7.x + mmdet 2.28 + mmdet3d 1.0.0rc6).
#
# Verified on: Linux aarch64, Python 3.10.12, torch 2.4.1 (CPU), gcc 11.4.
# On macOS the same pins work with the macOS torch wheel; mmcv-full builds
# against the local torch, so run this in the same interpreter you will train with.
#
# Usage:
#   bash tools/setup_env.sh            # install/refresh everything
#   bash tools/setup_env.sh --check    # only print versions
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${PYTHON:-python3}"
JOBS="${MAX_JOBS:-4}"
WORK="${WORK:-/tmp/lanesegnet_env}"
mkdir -p "$WORK"

if [[ "${1:-}" == "--check" ]]; then
  "$PY" - <<'PY'
import importlib
for name in ('torch', 'torchvision', 'mmcv', 'mmdet', 'mmdet3d', 'mmseg',
             'numpy', 'shapely', 'numba', 'openlanev2', 'ortools'):
    try:
        m = importlib.import_module(name)
        print('%-12s %s' % (name, getattr(m, '__version__', 'ok')))
    except Exception as e:
        print('%-12s MISSING (%s)' % (name, type(e).__name__))
PY
  exit 0
fi

echo "== torch / torchvision =="
"$PY" -m pip install -q "torch==2.4.1" "torchvision==0.19.1"

echo "== build helpers =="
# mmcv 1.7.2's setup.py still does `import pkg_resources`, which setuptools>=81
# no longer ships; pin a release that has it or metadata generation fails.
"$PY" -m pip install -q ninja packaging "setuptools==69.5.1" wheel

echo "== build mmcv-full 1.7.2 against the local torch =="
# 1.7.0 does not pass -std=c++17 and fails on torch >= 2.1; 1.7.2 does.
# mmdet3d 1.0.0rc6 nominally caps mmcv at 1.7.0, but 1.7.1/1.7.2 are patch
# releases; the cap is relaxed below and the full-model smoke test is the check.
if ! "$PY" -c 'import mmcv, mmcv.ops' 2>/dev/null; then
  cd "$WORK"
  "$PY" -m pip download --no-deps --no-binary=:all: --no-build-isolation \
      --dest "$WORK" "mmcv-full==1.7.2"
  tar xzf "$WORK"/mmcv-full-1.7.2.tar.gz -C "$WORK"
  cd "$WORK/mmcv-full-1.7.2"
  MAX_JOBS="$JOBS" FORCE_CUDA=0 MMCV_WITH_OPS=1 \
      "$PY" -m pip wheel . --no-build-isolation --no-deps -w "$WORK/wheels"
  "$PY" -m pip install "$WORK"/wheels/mmcv_full-1.7.2-*.whl
fi

echo "== mmdet 2.28.2 =="
"$PY" -m pip install -q "mmdet==2.28.2"

echo "== mmsegmentation 0.30.0 (imported by mmdet3d) =="
"$PY" -m pip install -q --no-deps "mmsegmentation==0.30.0"

echo "== mmdet3d 1.0.0rc6 =="
if ! "$PY" -c 'import mmdet3d' 2>/dev/null; then
  cd "$WORK"
  if [[ ! -d mmdetection3d ]]; then
    git clone --depth 1 --branch v1.0.0rc6 \
        https://github.com/open-mmlab/mmdetection3d.git mmdetection3d
  fi
  # mmcv 1.7.2 is a patch release above the rc6 cap; allow it.
  "$PY" - "$WORK/mmdetection3d/mmdet3d/__init__.py" <<'PY'
import sys
p = sys.argv[1]
s = open(p).read()
s = s.replace("mmcv_maximum_version = '1.7.0'",
              "mmcv_maximum_version = '1.7.2'")
open(p, 'w').write(s)
PY
  cd mmdetection3d
  "$PY" -m pip install -q --no-build-isolation . --no-deps
fi

echo "== runtime deps (LaneSegNet dataset / OpenLane-V2 eval) =="
"$PY" -m pip install -q \
    shapely numba matplotlib plyfile trimesh tensorboard prettytable \
    scikit-image scikit-learn tqdm pandas similaritymeasures iso3166 \
    cachetools pyquaternion descartes gdown onnx onnxruntime
"$PY" -m pip install -q --no-deps lyft_dataset_sdk nuscenes-devkit openlanev2==2.1.0

# OpenLane-V2 2.1.0 pins ortools==9.2.9972, which has no aarch64 wheel and
# whose pywrapgraph API was removed in 9.5. Install a modern ortools and add the
# tiny old-API shim used by openlanev2/centerline/evaluation/f_score.py.
"$PY" -m pip install -q "ortools>=9.5"
SITE="$("$PY" -c 'import site; print(site.getsitepackages()[0])')"
cat > "$SITE/ortools/graph/pywrapgraph.py" <<'PY'
"""Old ``pywrapgraph.SimpleMinCostFlow`` API on the modern ortools graph API."""
from ortools.graph.python import min_cost_flow as _m


class SimpleMinCostFlow(object):
    OPTIMAL = _m.SimpleMinCostFlow.OPTIMAL

    def __init__(self):
        self._s = _m.SimpleMinCostFlow()

    def AddArcWithCapacityAndUnitCost(self, tail, head, capacity, unit_cost):
        return self._s.add_arc_with_capacity_and_unit_cost(
            int(tail), int(head), int(capacity), int(unit_cost))

    def SetNodeSupply(self, node, supply):
        return self._s.set_node_supply(int(node), int(supply))

    def Solve(self):
        return self._s.solve()

    def OptimalCost(self):
        return self._s.optimal_cost()

    def NumArcs(self):
        return self._s.num_arcs()

    def Tail(self, arc):
        return self._s.tail(arc)

    def Head(self, arc):
        return self._s.head(arc)

    def Flow(self, arc):
        return self._s.flow(arc)

    def UnitCost(self, arc):
        return self._s.unit_cost(arc)
PY

echo
echo "Done. Smoke test:"
echo "  $PY tools/check_env.py --config projects/configs/lanesegnet_regx800m_olv2_subset_A.py"
