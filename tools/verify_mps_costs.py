#!/usr/bin/env python
#---------------------------------------------------------------------------------------#
# LaneSegNet: Map Learning with Lane Segment Perception for Autonomous Driving          #
# Source code: https://github.com/OpenDriveLab/LaneSegNet                               #
# Copyright (c) OpenDriveLab. All rights reserved.                                      #
#---------------------------------------------------------------------------------------#
"""Compare the MPS-safe match costs with mmdet's originals (CPU).

`train_mps.py` swaps mmdet's `CrossEntropyLossCost` / `DiceCost` for the
matmul-based classes in `projects/lanesegnet/core/lane/match_cost.py` because
some MPS torch builds do not implement the `einsum` path. This script checks
that the replacement is numerically the same on CPU, where mmdet is available.

Run on the Mac::

    python tools/verify_mps_costs.py
"""

import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

try:
    from mmdet.core.bbox.match_costs import build_match_cost
    from projects.lanesegnet.core.lane.match_cost import (
        LaneL1Cost, MpsCrossEntropyLossCost, MpsDiceCost,
        MpsFocalLossCost)
except Exception as exc:  # pragma: no cover - the Mac env has mmdet
    print('[skip] needs mmdet/mmcv: %s: %s' % (type(exc).__name__, exc))
    sys.exit(0)


def main():
    torch.manual_seed(0)
    Q, C, G, H, W = 32, 8, 5, 12, 16

    ce_ref = build_match_cost(dict(
        type='CrossEntropyLossCost', weight=3.0, use_sigmoid=True))
    ce_new = MpsCrossEntropyLossCost(weight=3.0, use_sigmoid=True)
    cls_pred = torch.randn(Q, H, W)
    gt_mask = (torch.rand(G, H, W) > 0.8).float()
    d1 = (ce_ref(cls_pred, gt_mask) - ce_new(cls_pred, gt_mask)).abs().max().item()

    dice_ref = build_match_cost(dict(
        type='DiceCost', weight=3.0, pred_act=False, eps=1.0))
    dice_new = MpsDiceCost(weight=3.0, pred_act=False, eps=1.0)
    d2 = (dice_ref(cls_pred, gt_mask) - dice_new(cls_pred, gt_mask)).abs().max().item()

    focal_ref = build_match_cost(dict(
        type='FocalLossCost', weight=1.5, alpha=0.25, gamma=2.0))
    focal_new = MpsFocalLossCost(weight=1.5, alpha=0.25, gamma=2.0)
    cls_logits = torch.randn(Q, C)
    gt_labels = torch.randint(0, C, (G,))
    d0 = (focal_ref(cls_logits, gt_labels)
          - focal_new(cls_logits, gt_labels)).abs().max().item()

    lane_pred = torch.randn(Q, 90)
    gt_lanes = torch.randn(G, 90)
    l1_new = LaneL1Cost(weight=0.025)
    d3 = (torch.cdist(lane_pred, gt_lanes, p=1) * 0.025
          - l1_new(lane_pred, gt_lanes)).abs().max().item()

    ok = d0 < 1e-5 and d1 < 1e-5 and d2 < 1e-5 and d3 < 1e-3
    print('[%s] Focal %.2e  CE %.2e  Dice %.2e  L1 %.2e'
          % ('PASS' if ok else 'FAIL', d0, d1, d2, d3))
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
