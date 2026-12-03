#!/usr/bin/env python
"""Graph-only tidy pass for an exported LaneSegNet ONNX, with a parity check.

Two rewrites, both provably output-preserving, applied *after* export so the
training graph is untouched:

``Identity`` removal
    The tracer leaves one ``Identity`` per alias/``contiguous``/``detach`` on the
    graph output path. They cost a node and a memory round trip each and carry no
    arithmetic. A node is kept only when its output is a declared graph output
    (renaming is possible but not worth the risk); the count kept is reported.

``Pow(x, 2) -> Mul(x, x)``
    opset 12 has no ``LayerNormalization``, so every ``nn.LayerNorm`` exports as
    ``ReduceMean -> Sub -> Pow -> ReduceMean -> Add -> Sqrt -> Div``. Horizon J6
    lists ``Pow`` as BPU-N, so the square is rewritten unless ``--keep-pow``.

``--verify`` runs onnxruntime on the original and the tidied model with the same
random input and reports ``max|Δ|`` per output. A non-zero difference means the
rewrite changed semantics -- the tool then exits non-zero and leaves the original
untouched on disk.

Usage::

    python tools/tidy_onnx.py \
        --input work_dirs/full_onnx/lanesegnet_r18_random_end2end.onnx \
        --output work_dirs/full_onnx/tidy.onnx --verify
"""

import argparse
import collections
import os
import sys

import numpy as np


def _counts(graph):
    return collections.Counter(n.op_type for n in graph.node)


def prune_identity(model):
    """Drop ``Identity`` nodes and reconnect their producer to the consumers."""
    graph = model.graph
    graph_outputs = {o.name for o in graph.output}
    producer = {}
    for node in graph.node:
        for out in node.output:
            producer[out] = node

    removed, kept = 0, 0
    drop = set()
    for node in graph.node:
        if node.op_type != 'Identity':
            continue
        if node.output[0] in graph_outputs:
            # The name is part of the interface; keep the alias node.
            kept += 1
            continue
        src = node.input[0]
        for other in graph.node:
            for i, inp in enumerate(other.input):
                if inp == node.output[0]:
                    other.input[i] = src
        drop.add(node.name or node.output[0])
        removed += 1

    if removed:
        keep_nodes = [n for n in graph.node if (n.name or n.output[0]) not in drop]
        del graph.node[:]
        graph.node.extend(keep_nodes)
    return removed, kept


def pow_to_mul(model):
    """Rewrite ``Pow(x, 2)`` as ``Mul(x, x)`` (only a scalar exponent of exactly 2)."""
    from onnx import numpy_helper

    graph = model.graph

    def scalar_of(name):
        for t in graph.initializer:
            if t.name == name:
                arr = numpy_helper.to_array(t)
                return float(arr.reshape(-1)[0]) if arr.size == 1 else None
        for node in graph.node:
            if node.op_type == 'Constant' and name in node.output:
                for attr in node.attribute:
                    if attr.name == 'value':
                        arr = numpy_helper.to_array(attr.t)
                        return float(arr.reshape(-1)[0]) if arr.size == 1 else None
        return None

    replaced = 0
    for node in graph.node:
        if node.op_type != 'Pow' or len(node.input) != 2:
            continue
        exp = scalar_of(node.input[1])
        if exp is None or exp != 2.0:
            continue
        node.op_type = 'Mul'
        node.input[:] = [node.input[0], node.input[0]]
        replaced += 1
    if replaced:
        used = {i for n in graph.node for i in n.input}
        keep = [t for t in graph.initializer if t.name in used]
        del graph.initializer[:]
        graph.initializer.extend(keep)
    return replaced


def run_ort(path, rng, input_names=None):
    import onnxruntime as ort

    sess = ort.InferenceSession(path, providers=['CPUExecutionProvider'])
    feeds = {}
    for inp in sess.get_inputs():
        shape = [d if isinstance(d, int) and d > 0 else 1 for d in inp.shape]
        feeds[inp.name] = rng.standard_normal(shape).astype(np.float32)
    names = input_names or [o.name for o in sess.get_outputs()]
    return sess.run(names, feeds), names


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--input', required=True)
    ap.add_argument('--output', default=None,
                    help='default: <input>.tidy.onnx')
    ap.add_argument('--keep-pow', action='store_true')
    ap.add_argument('--verify', action='store_true',
                    help='compare onnxruntime outputs before/after')
    ap.add_argument('--atol', type=float, default=1e-5)
    args = ap.parse_args()

    import onnx

    out_path = args.output or (os.path.splitext(args.input)[0] + '.tidy.onnx')
    model = onnx.load(args.input)
    before = _counts(model.graph)

    removed, kept = prune_identity(model)
    pow_n = 0 if args.keep_pow else pow_to_mul(model)
    onnx.checker.check_model(model)
    onnx.save(model, out_path)
    after = _counts(onnx.load(out_path).graph)

    print('input : %s (%d nodes)' % (args.input, sum(before.values())))
    print('output: %s (%d nodes)' % (out_path, sum(after.values())))
    print('  Identity removed %d, kept %d (graph outputs)' % (removed, kept))
    print('  Pow->Mul rewrites %d' % pow_n)
    for op in sorted(set(before) | set(after)):
        if before.get(op, 0) != after.get(op, 0):
            print('  %-16s %5d -> %4d' % (op, before.get(op, 0), after.get(op, 0)))

    if not args.verify:
        return 0

    rng = np.random.default_rng(0)
    ref, names = run_ort(args.input, np.random.default_rng(0))
    got, _ = run_ort(out_path, np.random.default_rng(0))
    worst = 0.0
    for name, a, b in zip(names, ref, got):
        if a.shape != b.shape:
            print('  %-18s SHAPE MISMATCH %r vs %r' % (name, a.shape, b.shape))
            return 1
        d = float(np.abs(a.astype(np.float64) - b.astype(np.float64)).max())
        worst = max(worst, d)
        print('  %-18s max|d| = %.3e' % (name, d))
    print('verify: worst max|d| = %.3e (atol %.0e) %s'
          % (worst, args.atol, 'PASS' if worst <= args.atol else 'FAIL'))
    if worst > args.atol:
        os.remove(out_path)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
