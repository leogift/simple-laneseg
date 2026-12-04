#!/usr/bin/env python
"""Audit an exported ONNX graph for operations that commonly fall back on NPU.

The hard-fail set is deliberately about control/data-dependent structure:
comparisons, logical selection and dynamic sparse ops.  Reported-but-allowed
ops (Ceil/Cast/ReduceMin/Clip/Div/Resize/GridSample) still need a target-board
profile before being considered zero-fallback.
"""

import argparse
import collections
import sys

import onnx

FORBIDDEN = {
    'Greater', 'GreaterOrEqual', 'Less', 'LessOrEqual', 'Equal',
    'Not', 'And', 'Or', 'Where', 'If', 'NonZero', 'ScatterND',
    'ScatterElements', 'GatherElements', 'TopK', 'Pow',
}
WATCH = {
    'Ceil', 'Cast', 'ReduceMin', 'Clip', 'Div', 'Resize', 'GridSample',
    'Gather', 'Split', 'Slice',
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', nargs='?',
                        default='work_dirs/full_onnx/'
                                'lanesegnet_r18_random_end2end.onnx')
    args = parser.parse_args()
    model = onnx.load(args.model)
    hist = collections.Counter(n.op_type for n in model.graph.node)
    bad = {op: hist[op] for op in FORBIDDEN if hist.get(op, 0)}
    print('nodes=%d' % len(model.graph.node))
    print('forbidden: %s' % (bad or 'none'))
    print('watch: %s' % {
        op: hist[op] for op in sorted(WATCH) if hist.get(op, 0)})
    if bad:
        for op, count in sorted(bad.items()):
            print('FAIL: %s x%d' % (op, count))
        return 1
    print('PASS: no forbidden control/sparse op')
    return 0


if __name__ == '__main__':
    sys.exit(main())
