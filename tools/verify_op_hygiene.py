#!/usr/bin/env python
"""Audit the hardware-friendly decoder for the operator rewrites.

Exports a 1-layer NPULaneDecoder (and its transformer wrapper) and
checks that the coordinate/query rewrites removed the target operators:

* no ``ScatterND`` (the old ``init_offset[..., 1] = 1.75``),
* no ``Where`` / ``Expand`` from ``expand(-1)``,
* no ``Pow``,
* no ``Gather`` with ``axis == 2`` for ``sample_idx`` (strided ``Slice`` instead),
* ``Elu`` absent; the linear attention is fixed to ReLU+1/Native GridSample.

``Div`` is reported but not required to be zero: the linear-attention
denominator is a genuine division; the 8 coordinate ``Div`` are gone.

Run::

    python tools/verify_op_hygiene.py
"""

import os
import sys
import tempfile

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def gather_axes(path):
    import onnx
    model = onnx.load(path)
    axes = {}
    for n in model.graph.node:
        if n.op_type != 'Gather':
            continue
        axis = 0
        for a in n.attribute:
            if a.name == 'axis':
                axis = a.i
        axes[axis] = axes.get(axis, 0) + 1
    return axes


def main():
    from projects.lanesegnet.models.modules.anchor_decoder import (
        NPULaneDecoder)
    from projects.lanesegnet.models.modules.laneseg_transformer import (
        NPULaneSegTransformer)
    from tools.export_edge_onnx import audit_onnx

    torch.manual_seed(0)
    pc = [-51.2, -25.6, -2.3, 51.2, 25.6, 1.7]
    decoder = NPULaneDecoder(
        num_layers=1, embed_dims=16, sample_idx=[0, 2, 4, 6],
        low_rank_dim=4, max_delta=0.2, pc_range=pc, pts_dim=3).eval()

    q = torch.randn(40, 1, 16)
    pos = torch.randn(40, 1, 16)
    bev = torch.randn(24 * 48, 1, 16)
    ref = torch.rand(1, 40, 10, 3)

    class DecWrap(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, query, pos, value, ref):
            a, b = self.m(query, value=value, query_pos=pos,
                          reference_points=ref, reg_branches=None,
                          spatial_shapes=torch.tensor([[24, 48]]))
            return a, b

    tmp = tempfile.mkdtemp(prefix='op_hygiene_')
    dpath = os.path.join(tmp, 'decoder.onnx')
    with torch.no_grad():
        torch.onnx.export(DecWrap(decoder).eval(), (q, pos, bev, ref), dpath,
                          input_names=['query', 'pos', 'value', 'ref'],
                          output_names=['states', 'refs'], opset_version=16,
                          do_constant_folding=True, dynamic_axes=None)
    rep = audit_onnx(dpath, target='qc8775', verbose=False)
    hist = rep['hist']
    axes = gather_axes(dpath)
    bad = [op for op in ('ScatterND', 'Where', 'Expand', 'Pow', 'Elu')
           if hist.get(op, 0)]
    gather_axis2 = axes.get(2, 0)
    print('decoder: nodes=%d blocks=%r bad=%r gather_axes=%r div=%d slice=%d'
          % (sum(hist.values()), rep['blocked'], bad, axes,
             hist.get('Div', 0), hist.get('Slice', 0)))
    ok = not bad and not rep['blocked'] and gather_axis2 == 0

    # Transformer wrapper: exercises pts_expand_zeros instead of expand(-1).
    trans = NPULaneSegTransformer(
        decoder=dict(
            type='NPULaneDecoder',
            num_layers=1, embed_dims=16, sample_idx=[0, 2, 4, 6],
            low_rank_dim=4, max_delta=0.2,
            pc_range=pc, pts_dim=3),
        embed_dims=16, points_num=10, pts_dim=3).eval()
    oq = torch.randn(40, 32)

    class TransWrap(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, mlvl, bev, query_embed):
            a, b, c = self.m([mlvl], bev, query_embed, 24, 48,
                             reg_branches=None)
            return a, b, c

    tpath = os.path.join(tmp, 'transformer.onnx')
    with torch.no_grad():
        bev_t = bev.permute(1, 0, 2).contiguous()   # transformer takes (B, HW, C)
        torch.onnx.export(TransWrap(trans).eval(),
                          (torch.zeros(1, 7, 16, 24, 48), bev_t, oq), tpath,
                          input_names=['mlvl', 'bev', 'query_embed'],
                          output_names=['states', 'init_ref', 'refs'],
                          opset_version=16, do_constant_folding=True,
                          dynamic_axes=None)
    trep = audit_onnx(tpath, target='qc8775', verbose=False)
    thist = trep['hist']
    taxes = gather_axes(tpath)
    tbad = [op for op in ('ScatterND', 'Where', 'Expand', 'Pow', 'Elu')
            if thist.get(op, 0)]
    print('transformer: nodes=%d blocks=%r bad=%r gather_axes=%r div=%d slice=%d'
          % (sum(thist.values()), trep['blocked'], tbad, taxes,
             thist.get('Div', 0), thist.get('Slice', 0)))
    ok = ok and not tbad and not trep['blocked'] and taxes.get(2, 0) == 0

    print('\n%s' % ('PASS' if ok else 'FAIL'))
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
