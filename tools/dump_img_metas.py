#!/usr/bin/env python
#---------------------------------------------------------------------------------------#
# LaneSegNet: Map Learning with Lane Segment Perception for Autonomous Driving          #
# Source code: https://github.com/OpenDriveLab/LaneSegNet                               #
# Copyright (c) OpenDriveLab. All rights reserved.                                      #
#---------------------------------------------------------------------------------------#
"""Dump one real ``img_metas`` entry so the BEV grid can be baked from it.

``tools/bake_bev_grid.py --meta`` needs the ``lidar2img`` and ``pad_shape`` the
network will actually see. Recomputing those from the annotation pickle would
mean a second copy of the pipeline's crop / scale / pad logic, and the two
copies would drift the first time somebody edits a pipeline entry. This script
instead runs the real test pipeline for one sample and writes the resulting
``img_metas`` dict out verbatim.

Also checks a handful of samples for calibration drift: if ``lidar2img`` moves
between frames, a constant grid is invalid and the bake must be abandoned
(``bake_bev_grid.py --pkl`` does the same check over many more frames without
loading any image).

Example:

    python tools/dump_img_metas.py \
        --config projects/configs/lanesegnet_regx800m_olv2_subset_A.py \
        --out work_dirs/img_metas_sample.pkl --check 5
"""

import argparse
import os
import pickle
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def _unwrap(value):
    """Strip mmcv ``DataContainer`` / list-of-list / tensor wrappers."""
    if hasattr(value, 'data'):
        value = value.data
    while isinstance(value, (list, tuple)) and len(value) == 1:
        value = value[0]
    if hasattr(value, 'data') and not isinstance(value, (np.ndarray, dict)):
        value = value.data
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--out', default='work_dirs/img_metas_sample.pkl')
    parser.add_argument('--index', type=int, default=0)
    parser.add_argument('--check', type=int, default=5,
                        help='how many samples to compare calibration over')
    parser.add_argument('--drift-tol', type=float, default=1e-9,
                        help='max |lidar2img difference| allowed between samples')
    parser.add_argument('--allow-drift', action='store_true',
                        help='write the pickle even if calibration drifts '
                             '(not valid for a constant LUT)')
    parser.add_argument('--ann', default=None,
                        help='override cfg.data.test.ann_file')
    parser.add_argument('--data-root', default=None,
                        help='override cfg.data.test.data_root (fixture/partial shard)')
    args = parser.parse_args()

    import mmcv
    from mmdet3d.datasets import build_dataset

    cfg = mmcv.Config.fromfile(args.config)
    if args.ann is not None:
        cfg.data.test.ann_file = args.ann
    if args.data_root is not None:
        cfg.data.test.data_root = args.data_root
    cfg.data.test.test_mode = True

    dataset = build_dataset(cfg.data.test)

    def meta_of(idx):
        data = dataset[idx]
        meta = _unwrap(data['img_metas'])
        if not isinstance(meta, dict):
            raise RuntimeError(
                'expected a dict of meta keys, got %r -- is CustomCollect3D '
                'collecting img_metas?' % (type(meta),))
        return meta

    meta = meta_of(args.index)
    for key in ('lidar2img', 'pad_shape', 'img_shape'):
        if key not in meta:
            raise RuntimeError('the pipeline did not produce %r' % (key,))

    lidar2img = np.asarray(meta['lidar2img'], dtype=np.float64)
    pad_shape = np.asarray(meta['pad_shape'])
    print('sample          : %d' % args.index)
    print('cameras         : %d' % len(lidar2img))
    print('padded input    : %s' % (tuple(int(v) for v in pad_shape[0][:2]),))
    print('unpadded shapes : %s'
          % (np.asarray(meta['img_shape'])[:, :2].tolist(),))

    n = max(1, min(args.check, len(dataset)))
    ref = lidar2img
    worst = 0.0
    for i in range(n):
        other = np.asarray(meta_of(i)['lidar2img'], dtype=np.float64)
        if other.shape != ref.shape:
            raise RuntimeError('camera count changes between samples')
        worst = max(worst, float(np.abs(other - ref).max()))
    print('calibration drift over %d samples: %.3e (tol %.1e)'
          % (n, worst, args.drift_tol))
    if worst > args.drift_tol:
        print('ERROR: lidar2img is NOT constant -> a constant BEV grid is '
              'invalid for this pipeline')
        if not args.allow_drift:
            print('refusing to write the bake input; re-run with '
                  '--allow-drift only for a diagnostic sample')
            return 3
        print('WARNING: --allow-drift set; writing a diagnostic sample anyway')
    else:
        print('calibration is constant -> baking is valid')

    # Plain python/numpy only, so the bake tool does not need mmcv to read it.
    serialisable = {}
    for key, value in meta.items():
        if isinstance(value, np.ndarray):
            serialisable[key] = value
        elif isinstance(value, (list, tuple)):
            serialisable[key] = np.asarray(value, dtype=object) \
                if any(isinstance(v, (list, tuple, np.ndarray)) for v in value) \
                else list(value)
        else:
            serialisable[key] = value

    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or '.', exist_ok=True)
    with open(args.out, 'wb') as f:
        pickle.dump(serialisable, f)
    print('wrote %s' % args.out)
    print('next: python tools/bake_bev_grid.py --meta %s --out '
          'work_dirs/bev_grid_olv2_nz2_256x704_s8.npz' % args.out)
    return 0


if __name__ == '__main__':
    sys.exit(main())
