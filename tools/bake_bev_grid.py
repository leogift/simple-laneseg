#!/usr/bin/env python
#---------------------------------------------------------------------------------------#
# LaneSegNet: Map Learning with Lane Segment Perception for Autonomous Driving          #
# Source code: https://github.com/OpenDriveLab/LaneSegNet                               #
# Copyright (c) OpenDriveLab. All rights reserved.                                      #
#---------------------------------------------------------------------------------------#
"""Bake the constant BEV sampling grid for ``SimpleBEVConstructer``.

The SimpleBEV view transform samples image features at the projection of a
fixed BEV voxel lattice. On OpenLane-V2 the intrinsics/extrinsics are constant
and the pipeline's crop/scale/pad are constant, so that projection is a
constant too -- it can be computed once and shipped as an ONNX initializer
instead of being rebuilt from ``lidar2img`` every frame.

This tool produces ``<out>.npz`` with

* ``grid``  ``(num_cams, num_z * bev_h, bev_w, 2)`` -- normalised sampling
  coordinates, ``align_corners=False`` convention, and
* ``valid`` ``(num_cams, num_z * bev_h, bev_w)`` -- the constant mask (behind
  the camera, outside the image, outside ``min/max_depth``, inside the black
  pad), which the module multiplies in instead of relying on zero padding.

Three input modes, in decreasing order of trust:

``--meta``   A ``img_metas[0][0]`` dict dumped from the real test pipeline by
             ``tools/dump_img_metas.py``. This is the authoritative source:
             its ``lidar2img`` already carries the crop/scale/pad the backbone
             will actually see, and ``pad_shape`` gives the exact input size.
``--pkl``    The raw OpenLane-V2 annotation pickle. Used only to *check* that
             the calibration is constant across frames (which is the premise
             of baking) and to print the sensor order. It deliberately does
             NOT bake, because reproducing the pipeline's crop/scale/pad here
             would be a second copy of pipeline logic that can drift.
``--synthetic``
             A nuScenes-like 7-camera rig, for smoke tests and for CI where
             the dataset is absent. Never use its output for a real model.

Examples
--------
    # 1) dump one real sample (needs the mm stack)
    python tools/dump_img_metas.py \\
        --config projects/configs/lanesegnet_regx800m_olv2_subset_A.py \\
        --ann data/OpenLane-V2/data_dict_subset_A_val_lanesegnet.pkl \\
        --out work_dirs/img_metas_sample.pkl

    # 2) verify the calibration is constant over 200 frames (no bake)
    python tools/bake_bev_grid.py --pkl \\
        data/OpenLane-V2/data_dict_subset_A_val_lanesegnet.pkl --check-frames 200

    # 3) bake
    python tools/bake_bev_grid.py --meta work_dirs/img_metas_sample.pkl \\
        --out work_dirs/bev_grid_olv2.npz --bev-h 64 --bev-w 128 --num-z 4
"""

import argparse
import os
import pickle
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tools.export_edge_onnx import load_edge_modules  # noqa: E402


# --------------------------------------------------------------------------- #
# Synthetic rig (smoke tests only)
# --------------------------------------------------------------------------- #
def synthetic_rig(input_hw=(800, 800), fov_deg=55.0):
    """A 7-camera ring resembling nuScenes' sensor set.

    Returns:
        tuple: ``lidar2img`` ``(7, 4, 4)``, ``cam_names``, ``camera_hw``.
    """
    h, w = input_hw
    f = 0.5 * w / np.tan(np.deg2rad(fov_deg) * 0.5)
    k = np.array([[f, 0, w / 2.0], [0, f, h / 2.0], [0, 0, 1.0]])
    k4 = np.eye(4)
    k4[:3, :3] = k

    # yaw (deg) around z, ego frame is x forward / y left / z up.
    setup = [
        # Keep this order identical to bev_grid.DEFAULT_CAM_ORDER and the
        # OpenLane-V2/LaneSegNet dataset; the LUT is camera-order sensitive.
        ('ring_front_center', 0.0, 1.5),
        ('ring_front_left', 55.0, 1.5),
        ('ring_front_right', -55.0, 1.5),
        ('ring_rear_left', 150.0, 1.5),
        ('ring_rear_right', -150.0, 1.5),
        ('ring_side_left', 90.0, 1.5),
        ('ring_side_right', -90.0, 1.5),
    ]
    lidar2img = []
    names = []
    for name, yaw_deg, height in setup:
        yaw = np.deg2rad(yaw_deg)
        # Camera optical axis = ego +x rotated by yaw; camera frame is
        # x right, y down, z forward.
        c, s = np.cos(yaw), np.sin(yaw)
        fwd = np.array([c, s, 0.0])
        right = np.array([s, -c, 0.0])
        down = np.array([0.0, 0.0, -1.0])
        cam2ego = np.eye(4)
        cam2ego[:3, 0] = right
        cam2ego[:3, 1] = down
        cam2ego[:3, 2] = fwd
        cam2ego[:3, 3] = [0.0, 0.0, height]
        ego2cam = np.linalg.inv(cam2ego)
        lidar2img.append(k4 @ ego2cam)
        names.append(name)
    lidar2img = np.stack(lidar2img).astype(np.float64)
    camera_hw = np.tile(np.array([[h, w]], dtype=np.float64), (len(names), 1))
    return lidar2img, names, camera_hw


# --------------------------------------------------------------------------- #
# Calibration helpers
# --------------------------------------------------------------------------- #
def lidar2img_from_sensor(sensor):
    """Recompute ``lidar2img`` for one frame exactly as the dataset does.

    Mirrors ``OpenLaneV2_subset_A_LaneSegNet_Dataset.get_data_info``; the odd
    transposed extrinsic storage is upstream's format, not a typo here.
    """
    mats = []
    for cam_name, cam_info in sensor.items():
        lidar2cam_r = np.linalg.inv(cam_info['extrinsic']['rotation'])
        lidar2cam_t = cam_info['extrinsic']['translation'] @ lidar2cam_r.T
        lidar2cam_rt = np.eye(4)
        lidar2cam_rt[:3, :3] = lidar2cam_r.T
        lidar2cam_rt[3, :3] = -lidar2cam_t
        intrinsic = np.array(cam_info['intrinsic']['K'])
        viewpad = np.eye(4)
        viewpad[:intrinsic.shape[0], :intrinsic.shape[1]] = intrinsic
        mats.append(viewpad @ lidar2cam_rt.T)
    return np.stack(mats)


def check_calibration_constant(pkl_path, num_frames=200, atol=1e-9):
    """Prove that ``lidar2img`` does not move across frames.

    This is the premise of baking: if the calibration changed per frame, a
    constant grid would be wrong for every frame but the one it was baked from.

    Returns:
        dict: ``constant`` bool, ``max_dev`` float (metres/pixels of matrix
        entry), ``frames`` int, ``cam_names`` list, ``mismatches`` list.
    """
    data = pickle.load(open(pkl_path, 'rb'))
    frames = list(data.values()) if isinstance(data, dict) else list(data)
    if not frames:
        raise RuntimeError('%r contains no frames' % (pkl_path,))

    ref = None
    ref_names = None
    max_dev = 0.0
    mismatches = []
    checked = 0
    for idx, frame in enumerate(frames[:num_frames]):
        sensor = frame.get('sensor', None)
        if not sensor:
            continue
        names = list(sensor.keys())
        if ref_names is None:
            ref_names = names
            ref = lidar2img_from_sensor(sensor)
        if names != ref_names:
            mismatches.append((idx, 'sensor order %r != %r'
                               % (names, ref_names)))
            continue
        cur = lidar2img_from_sensor(sensor)
        dev = float(np.abs(cur - ref).max())
        max_dev = max(max_dev, dev)
        if dev > atol:
            mismatches.append((idx, 'deviation %.3e' % dev))
        checked += 1

    return dict(constant=not mismatches, max_dev=max_dev, frames=checked,
                cam_names=ref_names, mismatches=mismatches[:5])


# --------------------------------------------------------------------------- #
# Meta helpers
# --------------------------------------------------------------------------- #
def load_meta(path):
    """Load a dumped ``img_metas`` entry (pickle or npz)."""
    if path.endswith('.npz'):
        with np.load(path, allow_pickle=True) as data:
            return {k: data[k] for k in data.files}
    with open(path, 'rb') as f:
        return pickle.load(f)


def meta_fields(meta):
    """Pull ``lidar2img`` / padded size / unpadded per-camera size out of a meta.

    ``img_metas`` entries arrive with numpy or list values depending on whether
    the pipeline was serialised through ``DataContainer``, so both are accepted.
    """
    if 'lidar2img' not in meta:
        raise RuntimeError(
            'the meta dump has no "lidar2img"; was it taken from img_metas?')
    lidar2img = np.asarray(meta['lidar2img'], dtype=np.float64)
    if lidar2img.ndim == 4 and lidar2img.shape[0] == 1:
        lidar2img = lidar2img[0]
    if lidar2img.shape[-2:] != (4, 4):
        raise RuntimeError('lidar2img must be (N, 4, 4), got %r'
                           % (lidar2img.shape,))

    pad_shape = meta.get('pad_shape', None)
    if pad_shape is None:
        raise RuntimeError(
            'the meta dump has no "pad_shape"; the baked grid needs the exact '
            'padded input size the backbone consumes')
    pad_shape = np.asarray(pad_shape)
    if pad_shape.ndim == 4:  # (1, N, H, W[, 3])
        pad_shape = pad_shape[0]
    pad_h, pad_w = int(pad_shape[0][0]), int(pad_shape[0][1])

    camera_hw = None
    img_shape = meta.get('img_shape', None)
    if img_shape is not None:
        img_shape = np.asarray(img_shape)
        if img_shape.ndim == 4:
            img_shape = img_shape[0]
        # img_shape keeps the *pre-pad* size (the pad op only writes pad_shape),
        # which is exactly the unpadded extent needed to reject the black border.
        camera_hw = np.array([[float(s[0]), float(s[1])] for s in img_shape])
        if camera_hw.shape[0] != lidar2img.shape[0]:
            camera_hw = None
    return lidar2img, (pad_h, pad_w), camera_hw


def meta_cam_names(meta):
    """Camera order from the dumped ``filename`` paths, if recognisable.

    AV2 stores ``.../<camera>/<timestamp>.jpg``. If the parent directory is
    absent or is a timestamp, return None and let the caller fall back.
    """
    filenames = meta.get('filename', None) if isinstance(meta, dict) else None
    if filenames is None:
        return None
    names = []
    for path in filenames:
        parent = os.path.basename(os.path.dirname(str(path)))
        if not parent:
            return None
        names.append(parent)
    return names or None


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument('--meta', help='dumped img_metas entry (pickle/npz)')
    src.add_argument('--pkl', help='raw OpenLane-V2 annotation pkl (check only)')
    src.add_argument('--synthetic', action='store_true',
                     help='nuScenes-like 7-camera rig, for smoke tests')

    parser.add_argument('--out', default=None, help='output .npz')
    parser.add_argument('--bev-h', type=int, default=100)
    parser.add_argument('--bev-w', type=int, default=200)
    parser.add_argument('--num-z', type=int, default=4)
    parser.add_argument('--pc-range', type=float, nargs=6,
                        default=[-51.2, -25.6, -2.3, 51.2, 25.6, 1.7])
    parser.add_argument('--z-range', type=float, nargs=2, default=None,
                        help='override the height span (metres)')
    parser.add_argument('--stride', type=int, default=8,
                        help='FPN stride of the sampled level. mmdet R50 with '
                             'out_indices=(1,2,3) gives level 0 stride 8; use '
                             '4 only if you tap C2 (out_indices=(0,1,2))')
    parser.add_argument('--input-size', type=int, nargs=2, default=None,
                        help='override (H, W) of the network input')
    parser.add_argument('--cam-names', default=None,
                        help='comma-separated, must match the dataset sensor '
                             'order; print it with --pkl')
    parser.add_argument('--half-pixel', default='exact',
                        choices=['exact', 'simpleocc'])
    parser.add_argument('--min-depth', type=float, default=1e-3)
    parser.add_argument('--max-depth', type=float, default=None)
    parser.add_argument('--check-frames', type=int, default=200)
    args = parser.parse_args()

    if args.pkl:
        report = check_calibration_constant(args.pkl, args.check_frames)
        print('frames checked : %d' % report['frames'])
        print('sensor order   : %s' % (report['cam_names'],))
        print('max |d lidar2img| across frames: %.3e' % report['max_dev'])
        if report['constant']:
            print('VERDICT: calibration is constant -> baking is valid')
            print('Re-bake only if the pipeline crop/scale/pad or the '
                  'feature level changes.')
            return 0
        print('VERDICT: calibration MOVES (%r) -> a constant grid would be '
              'wrong; keep a per-frame projection instead.'
              % (report['mismatches'],))
        return 1

    mods = load_edge_modules()
    bev_grid = mods.bev_grid

    if args.synthetic:
        # The synthetic intrinsics must match the requested input shape; using
        # a stale 800x800 rig with a 256x704 override gives 0% coverage.
        base_hw = (tuple(int(v) for v in args.input_size)
                   if args.input_size is not None else (800, 800))
        lidar2img, default_names, camera_hw = synthetic_rig(base_hw)
        input_size = base_hw
        print('using the SYNTHETIC 7-camera rig (smoke test only), input=%r'
              % (input_size,))
    else:
        meta = load_meta(args.meta)
        lidar2img, input_size, camera_hw = meta_fields(meta)
        default_names = meta_cam_names(meta) or bev_grid.DEFAULT_CAM_ORDER
        print('loaded %s: %d cameras, padded input %r'
              % (args.meta, lidar2img.shape[0], input_size))

    if args.input_size is not None:
        input_size = (int(args.input_size[0]), int(args.input_size[1]))
        if not args.synthetic:
            print('input size overridden to %r' % (input_size,))

    cam_names = (args.cam_names.split(',') if args.cam_names
                 else list(default_names)[:lidar2img.shape[0]])
    if len(cam_names) != lidar2img.shape[0]:
        raise SystemExit('%d cam names for %d cameras'
                         % (len(cam_names), lidar2img.shape[0]))

    payload = bev_grid.build_constant_grid(
        pc_range=args.pc_range,
        bev_h=args.bev_h,
        bev_w=args.bev_w,
        num_z=args.num_z,
        lidar2img=lidar2img,
        input_size=input_size,
        stride=args.stride,
        cam_names=cam_names,
        camera_hw=camera_hw,
        z_range=args.z_range,
        half_pixel=args.half_pixel,
        min_depth=args.min_depth,
        max_depth=args.max_depth,
    )

    cov = bev_grid.grid_coverage(payload)
    grid_mb = payload['grid'].nbytes / 2**20
    print('\nBEV lattice   : %d x %d x %d (num_z x bev_h x bev_w)'
          % (args.num_z, args.bev_h, args.bev_w))
    print('samples       : %d per camera, grid %.2f MB fp32 (%.2f MB int16)'
          % (payload['grid'].shape[1] * payload['grid'].shape[2], grid_mb,
             grid_mb / 2))
    print('metric cell   : %.3f m (x) x %.3f m (y)'
          % ((args.pc_range[3] - args.pc_range[0]) / args.bev_w,
             (args.pc_range[4] - args.pc_range[1]) / args.bev_h))
    print('\ncoverage (fraction of this camera\'s samples that are valid):')
    for name, frac in cov['per_cam']:
        print('  %-20s %6.2f%%' % (name, 100.0 * frac))
    print('cells seen by >=1 camera: %.2f%% (ground layer %.2f%%)'
          % (100.0 * cov['total'], 100.0 * cov['layers'][0]))
    print('per height layer        : %s'
          % ' '.join('%.2f%%' % (100.0 * v) for v in cov['layers']))

    if args.out is None:
        print('\nno --out given: nothing written')
        return 0
    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or '.', exist_ok=True)
    bev_grid.save_grid(args.out, payload)
    print('\nwrote %s' % args.out)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
