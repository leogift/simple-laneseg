#!/usr/bin/env python
"""Export a stateful 25-current + 15-temporal LaneSegNet inference graph.

The graph accepts the previous 15 temporal query features/references and the
4x4 ego-motion transform.  Cold start is represented by ``temporal_valid=0``
plus zero state, so one graph covers both first frame and hot tracking.

This is an optional companion to ``export_end2end_onnx.py``; the main
stateless deployment export remains the default.  The output is a single
self-contained file (the current random-weight model, not a trained checkpoint).
"""

import argparse
import os
import shutil
import sys
import tempfile

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config')
    parser.add_argument('--grid', required=True)
    parser.add_argument('--out', default='work_dirs/full_onnx/'
                                        'simplelaneseg_temporal_streaming.onnx')
    parser.add_argument('--img-h', type=int, default=256)
    parser.add_argument('--img-w', type=int, default=704)
    parser.add_argument('--bev-h', type=int, default=64)
    parser.add_argument('--bev-w', type=int, default=128)
    parser.add_argument('--num-z', type=int, default=2)
    parser.add_argument('--stride', type=int, default=8)
    parser.add_argument('--opset', type=int, default=16)
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()

    from mmcv import Config
    import projects  # noqa: F401
    import projects.lanesegnet  # noqa: F401
    from mmdet3d.models import build_model
    from tools.export_end2end_onnx import _load_export_grid
    import onnx

    cfg = Config.fromfile(args.config)
    grid = torch.from_numpy(_load_export_grid(args, 7)).float()
    model = build_model(cfg.model, train_cfg=cfg.get('train_cfg'),
                        test_cfg=cfg.get('test_cfg')).eval()
    torch.manual_seed(args.seed)
    with torch.no_grad():
        for p in model.parameters():
            p.normal_(0.0, 0.02)
    head = model.pts_bbox_head
    head.deploy_flat = True
    head.transformer.decoder.deploy_flat = True

    class _TemporalEnd2End(torch.nn.Module):
        def __init__(self, detector):
            super().__init__()
            self.detector = detector

        def forward(self, img, bev_grid, prev_temp_queries, prev_temp_refs,
                    ego_motion_mat, temporal_valid):
            feats = self.detector.img_backbone(img)
            if isinstance(feats, dict):
                feats = list(feats.values())
            if self.detector.with_img_neck:
                feats = self.detector.img_neck(feats)
            bev = self.detector.bev_constructor(
                feats, None, None, bev_grid=bev_grid)
            head = self.detector.pts_bbox_head
            outs = head(
                feats, bev, None,
                prev_temp_queries=prev_temp_queries,
                prev_temp_refs=prev_temp_refs,
                ego_motion_mat=ego_motion_mat,
                temporal_valid=temporal_valid)
            cls_prob = outs['all_cls_scores'].sigmoid()
            lane_coords = outs['all_lanes_preds']
            # Keep the explicit 8x3 centreline alongside the 3-line 72-dim
            # tensor so downstream can consume either contract.
            lane_centerline = lane_coords[:, :, :24]
            mask_prob = head._forward_mask_head(
                outs['history_states'], bev, -1).sigmoid()
            left_prob = outs['all_lanes_left_type'].sigmoid()
            right_prob = outs['all_lanes_right_type'].sigmoid()
            lclc = self.detector.lclc_head
            lane_pts = lclc.endpoints_from_preds(lane_coords)
            lsls_adj = lclc.forward_adjacency(outs['history_states'], lane_pts)
            # Return the next temporal state. 25 current / 15 temporal is the
            # selected config; keep the slice explicit for the export contract.
            mgr = head.transformer.temporal_manager
            next_temp_q, next_temp_ref = mgr.extract_next_temporal_cache(
                outs['history_states'], outs['history_refs'],
                cls_scores=outs['all_cls_scores'])
            next_temp_ref_center = next_temp_ref[:, :, 0, :]
            return (cls_prob, lane_centerline, lane_coords, mask_prob,
                    left_prob, right_prob, lsls_adj, next_temp_q,
                    next_temp_ref, next_temp_ref_center)

    wrapper = _TemporalEnd2End(model).eval()
    img = torch.randn(7, 3, args.img_h, args.img_w)
    q = torch.zeros(1, 15, 128)
    ref = torch.zeros(1, 15, 8, 3)
    ego = torch.eye(4).unsqueeze(0)
    valid = torch.zeros(1, 15, 1)
    out_abs = os.path.abspath(args.out)
    os.makedirs(os.path.dirname(out_abs) or '.', exist_ok=True)
    tmp = tempfile.mktemp(suffix='.onnx')
    with torch.no_grad():
        torch.onnx.export(
            wrapper, (img, grid, q, ref, ego, valid), tmp,
            input_names=['img', 'bev_grid', 'prev_temp_queries',
                         'prev_temp_refs', 'ego_motion_mat', 'temporal_valid'],
            output_names=['cls_prob', 'lane_centerline', 'lane_coords',
                          'mask_prob', 'left_type_prob', 'right_type_prob',
                          'lsls_adj', 'next_temp_queries', 'next_temp_refs',
                          'next_temp_refs_center'],
            opset_version=args.opset, do_constant_folding=True,
            dynamic_axes=None)
    onnx.checker.check_model(onnx.load(tmp))
    shutil.copyfile(tmp, out_abs)
    try:
        os.unlink(tmp)
    except OSError:
        pass
    print('wrote %s (%.2f MB)' % (out_abs, os.path.getsize(out_abs) / 1e6))
    return 0


if __name__ == '__main__':
    sys.exit(main())
