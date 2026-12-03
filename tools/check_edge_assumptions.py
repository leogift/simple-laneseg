#!/usr/bin/env python
#---------------------------------------------------------------------------------------#
# LaneSegNet: Map Learning with Lane Segment Perception for Autonomous Driving          #
# Source code: https://github.com/OpenDriveLab/LaneSegNet                               #
# Copyright (c) OpenDriveLab. All rights reserved.                                      #
#---------------------------------------------------------------------------------------#
"""Check the assumptions behind the constant BEV grid.

The bake is only valid if the sampled FPN level and the padded input size are
what the module expects. Both are easy to get wrong by one stage: in mmdet's
ResNet, ``out_indices=(1, 2, 3)`` returns layer2/3/4 (strides 8/16/32), so FPN
level 0 is stride 8, not 4. This script prints the real shapes instead of
trusting a comment.

It also inspects a dumped ``img_metas`` and a baked ``.npz``:

* per-camera camera order (parent directory of each filename),
* per-camera ``img_shape`` and ``pad_shape`` (they are not necessarily equal),
* the bake's recorded ``stride`` / ``input_size`` / ``cam_names``,

and returns 1 if the bake disagrees with the model. It does not need the
dataset or a checkpoint; only the config, and optionally the meta/grid files.

Examples::

    # real stride of the configured backbone + FPN
    python tools/check_edge_assumptions.py \
        --config projects/configs/lanesegnet_regx800m_olv2_subset_A.py

    # plus the actual image metas and the bake
    python tools/check_edge_assumptions.py \
        --config projects/configs/lanesegnet_regx800m_olv2_subset_A.py \
        --meta work_dirs/img_metas_sample.pkl \
        --grid work_dirs/bev_grid_olv2.npz
"""

import argparse
import os
import pickle
import sys

import numpy as np


# --------------------------------------------------------------------------- #
# Config / model
# --------------------------------------------------------------------------- #
def check_backbone_neck(config_path, hw_list):
    """Build backbone+neck and print the real output shapes/strides."""
    try:
        import torch
        from mmcv import Config
        from mmdet.models import build_backbone, build_neck
    except Exception as exc:  # pragma: no cover - depends on the user's env
        print('[skip] backbone/neck check: %s: %s'
              % (type(exc).__name__, exc))
        return None

    cfg = Config.fromfile(config_path)
    backbone = build_backbone(cfg.model.img_backbone).eval()
    neck = build_neck(cfg.model.img_neck).eval()
    print('backbone out_indices : %s'
          % (getattr(backbone, 'out_indices', None),))

    inferred = None
    for hw in hw_list:
        h, w = int(hw[0]), int(hw[1])
        x = torch.zeros(7, 3, h, w)
        with torch.no_grad():
            feats = backbone(x)
            outs = neck(feats)
        print('input %4d x %4d' % (h, w))
        print('  backbone: %s' % ([tuple(f.shape) for f in feats],))
        print('  fpn     : %s' % ([tuple(f.shape) for f in outs],))
        fh, fw = int(outs[0].shape[-2]), int(outs[0].shape[-1])
        if h % fh == 0 and w % fw == 0:
            inferred = (h // fh, w // fw)
            print('  level-0 stride: %d (H) x %d (W)' % inferred)
        else:
            print('  level-0 stride: non-integer (%d/%d, %d/%d)'
                  % (h, fh, w, fw))
        print('  level-0 shape : %s' % (tuple(outs[0].shape),))

    return inferred


# --------------------------------------------------------------------------- #
# img_metas
# --------------------------------------------------------------------------- #
def _as_list(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    return list(value)


def _camera_name(path):
    """AV2 filenames are ``.../<camera>/<timestamp>.jpg``; fall back to the
    basename if there is no parent directory."""
    path = str(path)
    parent = os.path.basename(os.path.dirname(path))
    return parent if parent and parent not in ('.', '/') else os.path.basename(path)


def check_meta(path):
    """Print camera order and per-camera image/pad shapes."""
    with open(path, 'rb') as f:
        meta = pickle.load(f)
    for key in ('filename', 'img_shape', 'pad_shape'):
        if key not in meta:
            print('[skip] meta has no %r' % key)
            return None

    names = [_camera_name(p) for p in _as_list(meta['filename'])]
    img_shapes = _as_list(meta['img_shape'])
    pad_shapes = _as_list(meta['pad_shape'])

    print('camera order   : %s' % (names,))
    print('img_shape      : %s' % (img_shapes,))
    print('pad_shape      : %s' % (pad_shapes,))

    img_hw = [(int(s[0]), int(s[1])) for s in img_shapes]
    pad_hw = [(int(s[0]), int(s[1])) for s in pad_shapes]

    if len(set(img_hw)) != 1:
        print('[warn] unpadded per-camera sizes differ: %s' % (img_hw,))
        print('       BEVFormer point_sampling divides every camera by '
              'img_shape[0]; the constant grid normalises by pad_shape and '
              'rejects pad per camera. The two are then NOT the same sampling '
              'geometry, and an A/B also measures a baseline normalisation '
              'difference.')
    if len(set(pad_hw)) != 1:
        print('[warn] padded per-camera sizes differ: %s' % (pad_hw,))

    return dict(names=names, img_hw=img_hw, pad_hw=pad_hw)


# --------------------------------------------------------------------------- #
# Baked grid
# --------------------------------------------------------------------------- #
def check_grid(path):
    """Print the bake's geometry and return it."""
    with np.load(path, allow_pickle=True) as data:
        payload = {k: data[k] for k in data.files}
    stride = int(payload['stride'])
    input_size = tuple(int(v) for v in payload['input_size'])
    bev_h, bev_w, num_z = (int(payload['bev_h']), int(payload['bev_w']),
                           int(payload['num_z']))
    names = [str(n) for n in payload.get('cam_names', [])]
    print('bake stride    : %d' % stride)
    print('bake input_size: %s' % (input_size,))
    print('bake BEV       : %d x %d x %d (z x h x w)' % (num_z, bev_h, bev_w))
    print('bake cam_names : %s' % (names,))
    return dict(stride=stride, input_size=input_size, names=names,
                bev_h=bev_h, bev_w=bev_w, num_z=num_z)


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--config', required=True,
                        help='edge config (backbone + FPN are read from it)')
    parser.add_argument('--meta', default=None,
                        help='dumped img_metas pickle (tools/dump_img_metas.py)')
    parser.add_argument('--grid', default=None,
                        help='baked .npz (tools/bake_bev_grid.py)')
    parser.add_argument('--hw', type=int, nargs=2, default=None,
                        help='override the dummy input size (H W); default '
                             'tries 800x1024, 1024x800 and the meta pad_shape')
    args = parser.parse_args()

    ok = True

    meta_info = check_meta(args.meta) if args.meta else None
    if meta_info is not None and len(set(meta_info['pad_hw'])) == 1:
        default_hw = list(meta_info['pad_hw'][0])
    else:
        default_hw = [800, 1024]
    hw_list = [tuple(args.hw)] if args.hw else [
        tuple(default_hw), (1024, 800), (800, 800)]
    # de-duplicate while keeping order
    seen, unique = set(), []
    for hw in hw_list:
        if hw not in seen:
            seen.add(hw)
            unique.append(hw)

    inferred = check_backbone_neck(args.config, unique)

    grid_info = check_grid(args.grid) if args.grid else None

    print('\n--- verdict ---')
    if inferred is not None and grid_info is not None:
        if tuple(grid_info['input_size']) != tuple(unique[0]):
            print('[FAIL] bake input_size %s != measured pad_shape %s'
                  % (grid_info['input_size'], unique[0]))
            ok = False
        if inferred[0] != inferred[1]:
            print('[WARN] level-0 stride is anisotropic (%d x %d); a square '
                  'feature map is assumed in some cost comments' % inferred)
        if grid_info['stride'] != inferred[0]:
            print('[FAIL] bake stride %d != measured level-0 stride %d '
                  '(re-bake with --stride %d)'
                  % (grid_info['stride'], inferred[0], inferred[0]))
            ok = False
        else:
            print('[ok] bake stride matches the measured level-0 stride')
    elif inferred is None:
        print('[unknown] install mmcv/mmdet to check the stride')
    else:
        print('[info] measured level-0 stride: %s' % (inferred,))
        print('       use this as --stride if it is not 4')

    if meta_info is not None and len(set(meta_info['img_hw'])) != 1:
        print('[warn] per-camera img_shape differs; see the note above')
    if grid_info is not None and meta_info is not None:
        if list(grid_info['names']) != list(meta_info['names']):
            print('[warn] bake cam_names %s != meta camera order %s'
                  % (grid_info['names'], meta_info['names']))

    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
