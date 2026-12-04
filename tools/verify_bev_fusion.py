#!/usr/bin/env python
"""Numerical probe for SimpleBEV cross-camera fusion modes and caching."""

import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def main():
    from tools.export_edge_onnx import load_edge_modules
    mods = load_edge_modules()
    torch.manual_seed(0)
    n, c, p, w, mid = 3, 4, 2, 3, 2
    # Include out-of-range and exactly-boundary values.
    grid = torch.tensor([
        [[[-2.0, -2.0], [0.0, 0.0], [1.0, 1.0]],
         [[0.2, 0.2], [-0.5, 0.5], [0.9, -0.9]]],
        [[[-1.2, 0.2], [0.0, 0.0], [0.2, 0.2]],
         [[0.5, -0.5], [-0.9, 0.9], [2.0, 2.0]]],
        [[[0.0, 0.0], [0.2, 0.2], [0.4, 0.4]],
         [[-0.2, -0.2], [0.1, 0.1], [0.3, 0.3]]],
    ], dtype=torch.float32)
    feats = torch.randn(n, c, 6, 7)

    def expected(mode):
        bev = mods.constant_bev.ConstantSimpleBEV(
            in_channels=c, out_channels=2, num_z=1, bev_h=p, bev_w=w,
            mid_channels=mid, num_cams=n, fusion_mode=mode).eval()
        with torch.no_grad():
            t = bev.trans_net(feats)
            sampled = F.grid_sample(t, grid, mode='bilinear',
                                    padding_mode='zeros', align_corners=False)
            if mode == 'max':
                fused = sampled.max(0).values.unsqueeze(0)
            elif mode == 'sum':
                fused = sampled.sum(0, keepdim=True)
            else:
                feat_h, feat_w = t.shape[-2], t.shape[-1]
                valid = ((grid[..., 0] >= -1.0 + 1.0 / feat_w)
                         & (grid[..., 0] <= 1.0 - 1.0 / feat_w)
                         & (grid[..., 1] >= -1.0 + 1.0 / feat_h)
                         & (grid[..., 1] <= 1.0 - 1.0 / feat_h))
                mask = valid.to(sampled.dtype)
                fused = (sampled * mask.unsqueeze(1)).sum(
                    0, keepdim=True) / (mask.sum(0, keepdim=True) + 1e-4)
            ref = bev.post_conv(bev.height_reduction(fused))
            got = bev(feats, grid=grid)
        diff = float((got - ref).abs().max())
        if diff > 1e-6:
            raise SystemExit('%s mismatch %.3e' % (mode, diff))
        print('%-12s shape=%r max|diff|=%.3e' % (mode, tuple(got.shape), diff))
    for mode in ('sum', 'max', 'masked_mean'):
        expected(mode)
    print('PASS: fusion modes match explicit GridSample')
    return 0


if __name__ == '__main__':
    sys.exit(main())
