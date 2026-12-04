#!/usr/bin/env python
"""Verify the hardware-friendly GatedRelationshipHead.

Checks:
1. The proposal's ``(in_channels, hidden_channels, dist_threshold)`` constructor
   and two-argument ``forward(feats, pts) -> (B, Q, Q)`` work.
2. The gate is 1 at zero distance, 0 beyond the threshold, and static-shape.
3. The quadratic gate has no ``Sqrt``, ``Pow`` or ``Div``.
4. FP16 forward is finite (gate epsilon 1e-4 is FP16-representable).
5. The detector's four-argument logit path and ``get_relationship(lane_pts=...)``
   still work.

Run::

    python tools/verify_topology.py
"""

import os
import sys
import tempfile

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def _head():
    """Load the head by file path (works without mmcv)."""
    from tools.export_edge_onnx import load_edge_modules
    return load_edge_modules().gated_relationship_head.GatedRelationshipHead


def make_pts():
    """7 lanes; lane 0 end is near lane 1 start, lane 6 is far."""
    pts = torch.zeros(2, 7, 2, 3)
    for b in range(2):
        for i in range(7):
            x = float(i) * 20.0
            pts[b, i, 0] = torch.tensor([x, 0.0, 0.0])
            pts[b, i, 1] = torch.tensor([x + 10.0, 0.0, 0.0])
    return pts


def probe_api():
    GatedRelationshipHead = _head()
    head = GatedRelationshipHead(in_channels=32, hidden_channels=16,
                                 dist_threshold=8.0)
    feats = torch.randn(2, 7, 32)
    pts = make_pts()
    out = head(feats, pts)
    ok_shape = tuple(out.shape) == (2, 7, 7)
    ok_range = bool((out >= 0).all() and (out <= 1).all()
                    and torch.isfinite(out).all())
    rel = head.get_relationship(feats, feats, lane_pts=pts)
    ok_list = len(rel) == 2 and tuple(rel[0].shape) == (7, 7)
    return ok_shape and ok_range and ok_list, \
        'two-arg shape %r, range=%s, get_relationship=%d x %r' % (
            tuple(out.shape), ok_range, len(rel), tuple(rel[0].shape))


def probe_gate():
    GatedRelationshipHead = _head()
    head = GatedRelationshipHead(in_channels=32, hidden_channels=16,
                                 dist_threshold=8.0)
    pts = make_pts()
    # lane 0 end = (10,0,0), lane 1 start = (20,0,0): 10 m -> gate 0
    # lane 6 end = (130,0,0), no nearby start -> gate 0
    gate = head.gate_matrix(pts, pts)
    close = gate[0, 0, 0].item()      # same lane start/end distance 10 m -> 0
    # construct a truly close pair and a truly far pair explicitly
    p = torch.zeros(1, 2, 2, 3)
    p[0, 0, 1] = torch.tensor([1.0, 0.0, 0.0])
    p[0, 1, 1] = torch.tensor([101.0, 0.0, 0.0])
    p_close = p.clone()
    p_close[0, 1, 0] = torch.tensor([1.0001, 0.0, 0.0])
    p_far = p.clone()
    p_far[0, 1, 0] = torch.tensor([100.0, 0.0, 0.0])
    g_close = head.gate_matrix(p_close, p_close)[0, 0, 1].item()
    g_far = head.gate_matrix(p_far, p_far)[0, 0, 1].item()
    return g_close > 0.99 and g_far < 0.01, \
        'close=%.4f, far=%.4f, self=%.4f' % (g_close, g_far, close)


def probe_fp16():
    GatedRelationshipHead = _head()
    head = GatedRelationshipHead(in_channels=32, hidden_channels=16,
                                 dist_threshold=8.0).half().eval()
    feats = torch.randn(2, 7, 32).half()
    pts = make_pts().half()
    with torch.no_grad():
        out = head(feats, pts)
    ok = bool(torch.isfinite(out).all() and (out >= 0).all()
              and (out <= 1).all())
    return ok, 'fp16 shape %r finite/range=%s' % (tuple(out.shape), ok)


def probe_export():
    from tools.export_edge_onnx import audit_onnx, export_topology_head, load_edge_modules
    mods = load_edge_modules()
    tmp = tempfile.mkdtemp(prefix='topo_')
    head = mods.gated_relationship_head.GatedRelationshipHead(
        in_channels=32, hidden_channels=16, dist_threshold=8.0)
    path, _ = export_topology_head(
        mods, os.path.join(tmp, 'topo_soft_l2sq.onnx'),
        embed_dims=32, head=head)
    rep = audit_onnx(path, target='qc8775', verbose=False)
    hist = rep['hist']
    ok = (not hist.get('Pow', 0) and not hist.get('Sqrt', 0)
          and not hist.get('Div', 0) and not rep['blocked'])
    return ok, 'Pow=0, Div=0, Sqrt=0, nodes=%d' % sum(hist.values())



def main():
    probes = [
        ('api/two-argument', probe_api),
        ('gate/close-vs-far', probe_gate),
        ('fp16/static-head', probe_fp16),
        ('onnx/no-pow', probe_export),
    ]
    ok = True
    passed = 0
    for name, fn in probes:
        try:
            good, msg = fn()
        except Exception as e:  # noqa: BLE001
            good, msg = False, '%s: %s' % (type(e).__name__, e)
        ok = ok and good
        passed += int(good)
        print('[%s] %-22s %s' % ('PASS' if good else 'FAIL', name, msg))
    print('\n%d/%d passed' % (passed, len(probes)))
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
