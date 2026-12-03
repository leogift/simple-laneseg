#!/usr/bin/env python
"""Export/audit the hardware-friendly pieces added for the NPU proposal.

Three graphs:

* ``pre_linear_layer.onnx`` -- a fused ``PreLinearNormDecoderLayer``. After
  ``deploy_fuse`` there must be no ``LayerNormalization`` / ``ReduceMean`` /
  ``Sqrt`` / ``Pow``. Sampling is target-specific: native ``GridSample`` on
  J6B/M57/QC8775 texture units.
* ``single_scale_pafpn.onnx`` -- three levels in, one stride-16 level out.
* ``gated_topology.onnx`` -- the dense gated topology head, no ``Pow``/``Sqrt``
  (the squared-distance gate).

Run::

    python tools/export_hw_onnx.py --out work_dirs/hw_onnx
"""

import argparse
import os
import shutil
import sys
import tempfile
import time

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from tools.export_edge_onnx import (audit_onnx, export_topology_head,
                                    infer_and_enforce_shapes,
                                    load_edge_modules, optimize_onnx,
                                    ort_compare, replace_pow_square)
from projects.lanesegnet.models.modules.pre_linear_norm import (
    PreLinearNormDecoderLayer)
from projects.lanesegnet.models.necks.single_scale_pafpn import SingleScalePAFPN


class _LayerWrap(torch.nn.Module):
    def __init__(self, layer):
        super().__init__()
        self.layer = layer

    def forward(self, query, bev, loc, pos):
        return self.layer(query, bev, loc, pos)


class _NeckWrap(torch.nn.Module):
    def __init__(self, neck):
        super().__init__()
        self.neck = neck

    def forward(self, p1, p2, p3):
        return self.neck([p1, p2, p3])[0]


def export_layer(path, embed_dims=32, num_anchor=12, low_rank=4):
    torch.manual_seed(0)
    layer = PreLinearNormDecoderLayer(
        embed_dims=embed_dims, num_anchor=num_anchor, low_rank=low_rank,
        ffn_channels=2 * embed_dims, dropout=0.0)
    # give the norms non-default statistics so fusion is not a no-op
    for m in (layer.norm_cross, layer.norm_self, layer.norm_ffn):
        m.running_mean.normal_()
        m.running_var.uniform_(0.5, 2.0)
        m.weight.data.normal_(1.0, 0.1)
        m.bias.data.normal_()
    layer.eval()
    with torch.no_grad():
        for _ in range(2):
            layer(torch.randn(7, 1, embed_dims),
                  torch.randn(1, embed_dims, 8, 12),
                  torch.rand(1, 7, num_anchor, 2),
                  torch.randn(7, 1, embed_dims))
    layer.deploy_fuse()
    wrapper = _LayerWrap(layer).eval()
    q = torch.randn(7, 1, embed_dims)
    bev = torch.randn(1, embed_dims, 8, 12)
    loc = torch.rand(1, 7, num_anchor, 2)
    pos = torch.randn(7, 1, embed_dims)
    with torch.no_grad():
        torch.onnx.export(wrapper, (q, bev, loc, pos), path,
                          input_names=['query', 'bev_feat', 'anchor_loc',
                                       'query_pos'],
                          output_names=['out'], opset_version=16,
                          do_constant_folding=True, dynamic_axes=None)
    _wait_file(path)
    return path, wrapper, (q, bev, loc, pos)


def _wait_file(path, timeout=10.0):
    end = time.time() + timeout
    while time.time() < end:
        if os.path.exists(path) and os.path.getsize(path) > 0:
            return path
        time.sleep(0.1)
    raise RuntimeError('ONNX export did not produce %s' % path)


def export_neck(path, out_channels=32):
    torch.manual_seed(0)
    neck = SingleScalePAFPN(in_channels=(16, 32, 64),
                            out_channels=out_channels, num_outs=1).eval()
    wrapper = _NeckWrap(neck).eval()
    p1 = torch.randn(1, 16, 16, 20)
    p2 = torch.randn(1, 32, 8, 10)
    p3 = torch.randn(1, 64, 4, 5)
    with torch.no_grad():
        torch.onnx.export(wrapper, (p1, p2, p3), path,
                          input_names=['p1', 'p2', 'p3'],
                          output_names=['out'], opset_version=16,
                          do_constant_folding=True, dynamic_axes=None)
    _wait_file(path)
    return path, wrapper, (p1, p2, p3)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', default='work_dirs/hw_onnx')
    parser.add_argument('--target', default='qc8775',
                        choices=['j6b', 'm57', 'qc8775'])
    parser.add_argument('--skip-check', action='store_true')
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    tmp = tempfile.mkdtemp(prefix='hw_onnx_')
    ok = True

    layer_path, layer, feeds = export_layer(
        os.path.join(tmp, 'pre_linear_layer.onnx'))
    optimize_onnx(layer_path)
    infer_and_enforce_shapes(layer_path, max_rank=4, fail_on_unranked=True)
    rep = audit_onnx(layer_path, target=args.target)
    hist = rep['hist']
    unexpected = [op for op in ('LayerNormalization', 'ReduceMean', 'Sqrt',
                                'Pow', 'GatherElements', 'NonZero', 'ScatterND')
                  if hist.get(op, 0)]
    print('[pre_linear_layer] nodes=%d blocked=%r unexpected=%r'
          % (sum(rep['hist'].values()), rep['blocked'], unexpected))
    if hist.get('Elu'):
        print('  note: graph contains %d Elu nodes; the current config uses ReLU+1.'
              % hist['Elu'])
    ok = ok and not rep['blocked'] and not unexpected
    if not args.skip_check:
        o, _ = ort_compare(layer_path, dict(zip(
            ('query', 'bev_feat', 'anchor_loc', 'query_pos'), feeds)),
            lambda: layer(*feeds), atol=2e-4, tag='pre_linear_layer ')
        ok = ok and o

    neck_path, neck, nfeeds = export_neck(
        os.path.join(tmp, 'single_scale_pafpn.onnx'))
    optimize_onnx(neck_path)
    infer_and_enforce_shapes(neck_path, max_rank=4, fail_on_unranked=True)
    nrep = audit_onnx(neck_path, target=args.target)
    print('[single_scale_pafpn] nodes=%d blocked=%r inputs=%r'
          % (sum(nrep['hist'].values()), nrep['blocked'], len(nrep['inputs'])))
    ok = ok and not nrep['blocked']
    if not args.skip_check:
        o, _ = ort_compare(neck_path, dict(zip(('p1', 'p2', 'p3'), nfeeds)),
                           lambda: neck(*nfeeds), atol=1e-5,
                           tag='single_scale_pafpn ')
        ok = ok and o

    mods = load_edge_modules()
    topo_path, head = export_topology_head(
        mods, os.path.join(tmp, 'gated_topology.onnx'),
        embed_dims=32,
        head=mods.gated_relationship_head.GatedRelationshipHead(
            in_channels_o1=32, in_channels_o2=32, rank=8,
            dist_threshold=16.0))
    optimize_onnx(topo_path)
    infer_and_enforce_shapes(topo_path, max_rank=4, fail_on_unranked=True)
    trep = audit_onnx(topo_path, target=args.target)
    thist = trep['hist']
    tbad = [op for op in ('Pow', 'Sqrt', 'ReduceL2', 'NonZero')
            if thist.get(op, 0)]
    print('[gated_topology] nodes=%d blocked=%r pow/sqrt=%r'
          % (sum(trep['hist'].values()), trep['blocked'], tbad))
    ok = ok and not trep['blocked'] and not tbad

    for src in (layer_path, neck_path, topo_path):
        shutil.copy(src, os.path.join(args.out, os.path.basename(src)))
    print('\n%s' % ('PASS' if ok else 'FAIL'))
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
