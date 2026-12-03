#!/usr/bin/env python
"""One-step training smoke on synthetic GT (no OpenLane-V2 data needed).

This exercises the full training path that ``forward_test`` does not:
``LaneSegNet.forward_train`` -> BEV constructor -> decoder -> LaneSegHead.loss
-> Hungarian assigner -> lclc head -> backward.

The GT is two straight lanes in metric coordinates, rendered into 64x128
instance masks. It is not a real sample; it only proves the loss graph and the
gradients are wired.

Run::

    python tools/smoke_train.py \
        --config projects/configs/lanesegnet_regx800m_olv2_subset_A.py
"""

import argparse
import copy
import os
import sys

import numpy as np
import torch
from shapely.geometry import LineString

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def make_gt(num_lanes=2, bev_h=100, bev_w=200, num_points=10):
    """Return parameterised GT and masks; point count follows the config."""
    pc = [-51.2, -25.6, -2.3, 51.2, 25.6, 1.7]
    lane_rows, masks = [], []
    for k in range(num_lanes):
        y0 = -1.75 + 3.5 * k
        pts = np.stack([np.linspace(0.0, 40.0, num_points),
                        np.full(num_points, y0), np.zeros(num_points)], axis=-1)
        left = pts + np.array([0.0, 1.75, 0.0])
        right = pts - np.array([0.0, 1.75, 0.0])
        lane_rows.append(np.concatenate(
            [pts.flatten(), left.flatten(), right.flatten()]))

        # polygon fill between left and right, like GenerateLaneSegmentMask
        boundary = np.concatenate([left[:, :2], right[::-1, :2],
                                   left[:1, :2]], axis=0)
        origin = np.array([bev_w // 2, bev_h // 2])
        scale = np.array([bev_w / (pc[3] - pc[0]), bev_h / (pc[4] - pc[1])])
        draw = (boundary * scale + origin).astype(np.int32)
        mask = np.zeros((bev_h, bev_w), dtype=np.uint8)
        import cv2
        cv2.fillPoly(mask, [draw], 255)
        masks.append(mask.astype(np.float32) / 255.0)
    return (torch.from_numpy(np.stack(lane_rows).astype(np.float32)),
            torch.from_numpy(np.stack(masks)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='projects/configs/'
                        'lanesegnet_regx800m_olv2_subset_A.py')
    # 默认值与基线配置（256x704、stride 16、num_z=2）一致。
    parser.add_argument('--grid', default='work_dirs/bev_grid_hw_256x704_s8_nz2_64x128.npz')
    parser.add_argument('--img-h', type=int, default=256)
    parser.add_argument('--img-w', type=int, default=704)
    parser.add_argument('--steps', type=int, default=1)
    parser.add_argument('--device', default=None,
                        help="cpu / cuda / cuda:N; default: cuda when available")
    args = parser.parse_args()

    import torch
    dev = args.device or ('cuda' if torch.cuda.is_available() else 'cpu')

    from mmcv import Config
    import projects  # noqa: F401
    import projects.lanesegnet  # noqa: F401
    from mmdet3d.models import build_model

    cfg = Config.fromfile(args.config)
    grid_t = torch.from_numpy(np.load(args.grid)['grid'].astype(np.float32)).to(dev)
    model = build_model(cfg.model, train_cfg=cfg.get('train_cfg'),
                        test_cfg=cfg.get('test_cfg'))
    model = model.to(dev).train()
    print('device: %s' % dev)

    H, W = args.img_h, args.img_w
    meta = dict(
        scene_token='smoke', can_bus=np.zeros(18, dtype=np.float32),
        img_shape=(H, W, 3), pad_shape=(H, W, 3),
        filename=['/tmp/cam%d.jpg' % i for i in range(7)],
        lidar2img=np.eye(4, dtype=np.float32)[None].repeat(7, 0))
    # Dataset layout: img is (B, queue, N, C, H, W); img_metas is a list of
    # {queue_index: meta} dicts.
    img = torch.randn(1, 1, 7, 3, H, W, device=dev)

    n_points = int(cfg.model.lane_head.code_size // (3 * cfg.model.lane_head.pts_dim))
    lanes, masks = make_gt(bev_h=cfg.model.lane_head.bev_h, bev_w=cfg.model.lane_head.bev_w, num_points=n_points)
    gt = dict(
        img=img,
        bev_grid=grid_t,
        img_metas=[{0: meta}],
        gt_lanes_3d=[lanes],
        gt_lane_labels_3d=[torch.tensor([0, 0], dtype=torch.long)],
        gt_instance_masks=[masks],
        gt_lane_left_type=[torch.tensor([1, 1], dtype=torch.long)],
        gt_lane_right_type=[torch.tensor([1, 1], dtype=torch.long)],
        gt_lane_adj=[torch.tensor([[0, 1], [1, 0]], dtype=torch.float32)],
    )
    # The head runs on `dev`, so every GT tensor has to follow it.
    for _k, _v in gt.items():
        if isinstance(_v, torch.Tensor):
            gt[_k] = _v.to(dev)
        elif isinstance(_v, list):
            gt[_k] = [_x.to(dev) if isinstance(_x, torch.Tensor) else _x
                      for _x in _v]

    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad],
                           lr=1e-4)
    for step in range(args.steps):
        opt.zero_grad()
        losses = model.forward_train(**gt)
        total = sum(v for v in losses.values() if torch.is_tensor(v))
        print('step %d: %d losses, total %.4f' % (step, len(losses), total.item()))
        for k, v in sorted(losses.items())[:6]:
            print('   %-24s %.4f' % (k, float(v)))
        total.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 35.0)
        opt.step()
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        finite = all(torch.isfinite(g).all() for g in grads)
        print('   grads: %d tensors, finite=%s' % (len(grads), finite))
        if not finite:
            return 1
    print('PASS')
    return 0


if __name__ == '__main__':
    sys.exit(main())
