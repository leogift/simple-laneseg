#!/usr/bin/env python
"""Run ONNX shape inference and enforce a maximum tensor rank.

This is the deployment-side "static shape consolidation" step:

* ``onnx.shape_inference.infer_shapes(..., check_type=True,
  strict_mode=True)`` writes inferred shapes/types into ``graph.value_info``;
* every graph input, output and inferred value is checked for rank <= 4;
* the consolidated model is saved for hb_mapper / qnn-onnx-converter.

Strict inference can reject a graph with a non-standard/unknown op even when
the deployable path is fine. ``--warn-only`` keeps the graph and reports the
offending tensors instead of failing; use it as a diagnostic first.

Run::

    python tools/consolidate_onnx.py --input work_dirs/hw_onnx/img2bev.onnx \
        --output work_dirs/hw_onnx/img2bev_shaped.onnx --warn-only
"""

import argparse
import os
import sys

import onnx
from onnx import shape_inference


def _rank(value_info):
    tensor = value_info.type.tensor_type
    if not tensor.HasField('shape'):
        return None
    return len(tensor.shape.dim)


def _iter_values(model):
    graph = model.graph
    for vi in list(graph.input) + list(graph.output):
        yield vi
    for vi in graph.value_info:
        yield vi


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True)
    parser.add_argument('--output', default=None)
    parser.add_argument('--max-rank', type=int, default=4)
    parser.add_argument('--warn-only', action='store_true')
    args = parser.parse_args()

    model = onnx.load(args.input)
    inference_ok = True
    try:
        inferred = shape_inference.infer_shapes(
            model, check_type=True, strict_mode=True)
    except Exception as e:  # noqa: BLE001
        inference_ok = False
        print('strict shape inference failed: %s: %s'
              % (type(e).__name__, e))
        inferred = shape_inference.infer_shapes(
            model, check_type=True, strict_mode=False)
        print('fallback non-strict inference completed')

    try:
        onnx.checker.check_model(inferred)
    except Exception as e:  # noqa: BLE001
        print('onnx.checker warning: %s: %s' % (type(e).__name__, e))

    bad = []
    unranked = []
    for vi in _iter_values(inferred):
        r = _rank(vi)
        if r is None:
            unranked.append(vi.name)
        elif r > args.max_rank:
            bad.append((vi.name, r))

    print('value_info: %d tensors; rank>%d: %d; unranked: %d'
          % (len(inferred.graph.value_info), args.max_rank, len(bad),
             len(unranked)))
    for name, rank in bad[:40]:
        print('  rank %d: %s' % (rank, name))
    for name in unranked[:10]:
        print('  unranked: %s' % name)

    out = args.output or args.input
    if os.path.abspath(out) == os.path.abspath(args.input):
        out = out.replace('.onnx', '_shaped.onnx')
    onnx.save(inferred, out)
    print('wrote %s' % out)

    # Rank > max is the hard deployment violation. Unranked tensors mean the
    # ONNX inferencer could not propagate a shape (often a dynamic Reshape);
    # report them, but do not fail the rank guard on them.
    ok = inference_ok and not bad
    if not ok and args.warn_only:
        print('WARN-ONLY: rank/inference issues reported, graph kept')
        return 0
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
