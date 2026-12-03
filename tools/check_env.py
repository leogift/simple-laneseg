#!/usr/bin/env python
"""Environment smoke test: build the real LaneSegNet model and run the BEV path.

This is the check that the mmcv/mmdet/mmdet3d stack is actually usable, not just
importable. It

1. prints the versions that matter,
2. builds the edge config from the model registry (catches registration bugs),
3. builds the current model and runs the BEV path (native GridSample),
4. optionally runs ``forward_test`` on a synthetic 7-camera batch.

The bake is synthetic and is only valid for this smoke test; a real run needs
``tools/bake_bev_grid.py --meta`` on the user's pipeline.

Run::

    python tools/check_env.py \
        --config projects/configs/lanesegnet_regx800m_olv2_subset_A.py
"""

import argparse

import numpy as np
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def versions():
    import importlib
    for name in ('torch', 'torchvision', 'mmcv', 'mmdet', 'mmdet3d', 'mmseg',
                 'numpy', 'shapely', 'numba', 'openlanev2', 'ortools'):
        try:
            m = importlib.import_module(name)
            print('%-12s %s' % (name, getattr(m, '__version__', 'ok')))
        except Exception as e:
            print('%-12s MISSING (%s: %s)' % (name, type(e).__name__, e))


def ensure_bake(path, h, w, stride=8, num_z=4, bev_h=64, bev_w=128):
    path = os.path.abspath(path)
    expected = (7, int(bev_h) * int(num_z), int(bev_w), 2)
    if os.path.exists(path):
        grid = np.load(path)['grid']
        if tuple(grid.shape) == expected:
            return path
        # A stale grid from a previous BEV resolution is worse than a rebuild.
        print('rebuilding stale grid %r: %r != %r'
              % (path, tuple(grid.shape), expected))
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    cmd = [sys.executable, os.path.join(ROOT, 'tools/bake_bev_grid.py'),
           '--synthetic', '--out', path, '--bev-h', str(bev_h),
           '--bev-w', str(bev_w), '--num-z', str(num_z), '--stride', str(stride),
           '--input-size', str(h), str(w)]
    subprocess.run(cmd, check=True)
    if not os.path.exists(path):
        raise RuntimeError('bake did not produce %s' % path)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--config',
        default='projects/configs/'
                'lanesegnet_regx800m_olv2_subset_A.py')
    parser.add_argument('--img-h', type=int, default=256)
    parser.add_argument('--img-w', type=int, default=704)
    parser.add_argument('--grid', default='work_dirs/bev_grid_hw_256x704_s8_nz2_64x128.npz')
    parser.add_argument('--stride', type=int, default=8)
    parser.add_argument('--num-z', type=int, default=2)
    parser.add_argument('--forward-test', action='store_true',
                        help='also run forward_test (decoder + heads, slower)')
    args = parser.parse_args()

    print('== versions ==')
    versions()

    import numpy as np
    import torch
    from mmcv import Config

    import projects  # noqa: F401
    import projects.lanesegnet  # noqa: F401
    from mmdet3d.models import build_model

    cfg = Config.fromfile(args.config)
    grid = ensure_bake(args.grid, args.img_h, args.img_w,
                       args.stride, args.num_z,
                       bev_h=cfg.model.bev_constructor.bev_h,
                       bev_w=cfg.model.bev_constructor.bev_w)
    grid_arr = np.load(grid)['grid'].astype(np.float32)
    grid_t = torch.from_numpy(grid_arr)

    print('\n== build ==')
    model = build_model(cfg.model, train_cfg=cfg.get('train_cfg'),
                       test_cfg=cfg.get('test_cfg')).eval()
    n = sum(p.numel() for p in model.parameters())
    print('model %s, %.2f M params' % (type(model).__name__, n / 1e6))

    H, W = args.img_h, args.img_w
    meta = dict(
        scene_token='smoke', can_bus=np.zeros(18, dtype=np.float32),
        img_shape=(H, W, 3), pad_shape=(H, W, 3),
        filename=['/tmp/cam%d.jpg' % i for i in range(7)],
        lidar2img=np.eye(4, dtype=np.float32)[None].repeat(7, 0))
    torch.manual_seed(0)
    img = torch.randn(1, 7, 3, H, W)

    print('\n== BEV path (native GridSample) ==')
    with torch.no_grad():
        bev = model.bev_constructor(
            model.extract_feat(img=img, img_metas=[meta]), [meta], None,
            bev_grid=grid_t)
    print('bev %r' % (tuple(bev.shape),))

    if args.forward_test:
        print('\n== forward_test (decoder + heads) ==')
        with torch.no_grad():
            out = model.forward_test(img_metas=[meta], img=img,
                                       bev_grid=grid_t)
        print('forward_test returned %d batch item(s)' % len(out))
        print('lane_results:', type(out[0]['lane_results']).__name__)

    print('\nPASS')
    return 0


if __name__ == '__main__':
    sys.exit(main())
