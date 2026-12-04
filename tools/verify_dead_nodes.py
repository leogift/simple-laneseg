#!/usr/bin/env python
"""Fail if an ONNX graph contains a node that cannot reach a graph output.

This is the regression for exporter leftovers such as an unused query-position
Mul or a last-layer offset head whose result is never consumed.

Run::

    python tools/verify_dead_nodes.py work_dirs/full_onnx/lanesegnet_r18_random_end2end.onnx
"""

import argparse
import sys

import onnx


def dead_nodes(model):
    graph = model.graph
    producer = {}
    for idx, node in enumerate(graph.node):
        for out in node.output:
            producer[out] = idx
    live = {out.name for out in graph.output}
    live_nodes = set()
    stack = list(live)
    while stack:
        value = stack.pop()
        idx = producer.get(value)
        if idx is None or idx in live_nodes:
            continue
        live_nodes.add(idx)
        for inp in graph.node[idx].input:
            if inp not in live:
                live.add(inp)
                stack.append(inp)
    return [node for idx, node in enumerate(graph.node)
            if idx not in live_nodes]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', nargs='?',
                        default='work_dirs/full_onnx/'
                                'lanesegnet_r18_random_end2end.onnx')
    args = parser.parse_args()
    model = onnx.load(args.model)
    bad = dead_nodes(model)
    print('nodes=%d dead=%d' % (len(model.graph.node), len(bad)))
    for node in bad:
        print('  %s %s -> %s'
              % (node.op_type, node.name, list(node.output)))
    if bad:
        return 1
    print('PASS: every node reaches a graph output')
    return 0


if __name__ == '__main__':
    sys.exit(main())
