#!/usr/bin/env python
#---------------------------------------------------------------------------------------#
# LaneSegNet: Map Learning with Lane Segment Perception for Autonomous Driving          #
# Source code: https://github.com/OpenDriveLab/LaneSegNet                               #
# Copyright (c) OpenDriveLab. All rights reserved.                                      #
#---------------------------------------------------------------------------------------#
"""End-to-end MPS forward smoke test for the configured LaneSegNet model.

``tools/check_mps_modules.py`` tests the edge modules in isolation. This script
builds the *whole* detector (backbone, FPN, BEV constructor, decoder, heads) and
runs ``forward_test`` on random inputs, so MPS gaps in Conv/BN/interpolate or in
the head post-processing show up before a real training run.

It needs the same environment as ``tools/train_mps.py`` (mmcv/mmdet/mmdet3d).
For the edge config it bakes a small synthetic LUT in memory, so no annotation
pickle is required.

Example (on the Mac)::

    export PYTORCH_ENABLE_MPS_FALLBACK=1
    python tools/check_mps_model.py \
        projects/configs/lanesegnet_regx800m_olv2_subset_A.py \
        --height 256 --width 704 --stride 16
"""

import os

os.environ.setdefault('PYTORCH_ENABLE_MPS_FALLBACK', '1')

import argparse
import sys
import time

import numpy as np
import torch
from mmcv import Config
from mmdet3d.models import build_model

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

try:
    from mps_utils import DeviceDataParallel, resolve_device
except ImportError:  # `python -m tools.check_mps_model`
    from tools.mps_utils import DeviceDataParallel, resolve_device

from tools.bake_bev_grid import synthetic_rig
from tools.export_edge_onnx import load_edge_modules


def _synthetic_grid(cfg, height, width, stride):
    mods = load_edge_modules()
    lidar2img, names, camera_hw = synthetic_rig((height, width))
    bev = cfg.model.lane_head
    payload = mods.bev_grid.build_constant_grid(
        pc_range=list(bev.pc_range),
        bev_h=int(bev.bev_h),
        bev_w=int(bev.bev_w),
        num_z=int(cfg.model.bev_constructor.get('num_z', 4)),
        lidar2img=lidar2img,
        input_size=(height, width),
        stride=stride,
        cam_names=names,
        camera_hw=camera_hw,
    )
    return torch.from_numpy(payload['grid'].astype(np.float32))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config')
    parser.add_argument('--device', default=None)
    parser.add_argument('--height', type=int, default=256)
    parser.add_argument('--width', type=int, default=704)
    parser.add_argument('--stride', type=int, default=16,
                        help='FPN level-0 stride (see check_edge_assumptions.py; '
                             'mmdet R50 out_indices=(1,2,3) gives 8)')
    args = parser.parse_args()

    cfg = Config.fromfile(args.config)
    device = resolve_device(args.device)
    if device.type == 'mps' and not torch.backends.mps.is_available():
        print('[skip] MPS is not available on this machine')
        return 0

    grid_t = None
    if getattr(cfg.model, 'bev_constructor', None) is not None \
            and cfg.model.bev_constructor.get('type') == 'SimpleBEVConstructer':
        grid_t = _synthetic_grid(cfg, args.height, args.width, args.stride)

    print('torch %s, device %s, input %dx%d, stride %d'
          % (torch.__version__, device, args.height, args.width, args.stride))
    model = build_model(cfg.model,
                        train_cfg=cfg.get('train_cfg'),
                        test_cfg=cfg.get('test_cfg'))
    model.to(device)
    model.eval()
    wrapped = DeviceDataParallel(model, device)

    num_cams = 7
    img = torch.randn(1, num_cams, 3, args.height, args.width)
    metas = [dict(
        scene_token='mps-smoke',
        can_bus=np.zeros(18, dtype=np.float32),
        img_shape=[(args.height, args.width, 3)] * num_cams,
        pad_shape=[(args.height, args.width, 3)] * num_cams,
        ori_shape=[(args.height, args.width, 3)] * num_cams,
        filename=['cam%d.jpg' % i for i in range(num_cams)],
        lidar2img=[np.eye(4, dtype=np.float32) for _ in range(num_cams)],
        cam_intrinsic=[np.eye(4, dtype=np.float32) for _ in range(num_cams)],
        lidar2cam=[np.eye(4, dtype=np.float32) for _ in range(num_cams)],
    )]

    t0 = time.time()
    with torch.no_grad():
        kwargs = dict(return_loss=False, img=img, img_metas=metas)
        if grid_t is not None:
            kwargs['bev_grid'] = grid_t
        results = wrapped(**kwargs)
    if device.type == 'mps':
        torch.mps.synchronize()
    dt = time.time() - t0
    if not isinstance(results, (list, tuple)) or not results:
        raise RuntimeError('forward_test returned %r' % (type(results),))
    first = results[0]
    keys = sorted(first.keys()) if isinstance(first, dict) else type(first).__name__
    print('[PASS] forward_test %.1f ms, batch=%d, result keys=%s'
          % (dt * 1000, len(results), keys))
    return 0


if __name__ == '__main__':
    sys.exit(main())
