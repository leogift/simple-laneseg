#!/usr/bin/env python
"""Regression probe for per-camera resize projection.

This catches the P0 bug where `ResizeMultiViewImage` used camera 0's scale
matrix for all cameras. CropFrontViewImageForAv2 makes the front camera a
different height, so a single scale matrix silently mis-projects the other six
cameras and poisons the baked BEV LUT.

Run::

    python tools/verify_resize_projection.py
"""

import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def main():
    import projects  # noqa: F401
    import projects.lanesegnet  # noqa: F401
    from projects.lanesegnet.datasets.pipelines.transform_3d import (
        CropFrontViewImageForAv2, ResizeMultiViewImage)

    # All cameras start at 800x1024; the front camera is cropped to 444 rows.
    imgs = [np.zeros((800, 1024, 3), dtype=np.uint8) for _ in range(7)]
    res = dict(
        img=imgs,
        ori_shape=[img.shape for img in imgs],
        img_shape=[img.shape for img in imgs],
        crop_shape=[np.array([0, 0]) for _ in range(7)],
        lidar2img=[np.eye(4, dtype=np.float32) for _ in range(7)],
        cam_intrinsic=[np.eye(4, dtype=np.float32) for _ in range(7)],
        lidar2cam=[np.eye(4, dtype=np.float32) for _ in range(7)],
    )
    CropFrontViewImageForAv2()(res)
    before = [img.shape[:2] for img in res['img']]
    ResizeMultiViewImage(256, 704)(res)

    for i, ((old_h, old_w), img) in enumerate(zip(before, res['img'])):
        scale = 704.0 / old_w
        resized_h = int(round(old_h * scale))
        crop_top = max(0, resized_h - 256)
        expected = (scale, scale)
        got = tuple(float(v) for v in res['scale_factor'][i])
        if not np.allclose(got, expected, rtol=1e-6, atol=1e-6):
            raise SystemExit(
                'camera %d scale %r != letterbox scale %r'
                % (i, got, expected))
        if img.shape[:2] != (256, 704):
            raise SystemExit('camera %d output shape %r != (256,704)'
                             % (i, img.shape[:2]))
        l2i = np.asarray(res['lidar2img'][i], dtype=np.float64)
        if not np.allclose((l2i[0, 0], l2i[1, 1]), expected,
                           rtol=1e-6, atol=1e-6):
            raise SystemExit('camera %d lidar2img was not letterbox-scaled'
                             % i)
        if not np.isclose(l2i[1, 3], -float(crop_top), atol=1e-5):
            raise SystemExit('camera %d lidar2img crop offset %r != %r'
                             % (i, l2i[1, 3], -crop_top))

    front = tuple(float(v) for v in res['scale_factor'][0])
    side = tuple(float(v) for v in res['scale_factor'][1])
    if front[1] != front[0] or side[1] != side[0]:
        raise SystemExit('letterbox must use a uniform x/y scale')
    print('front scale : (%.6f, %.6f)' % front)
    print('side scale  : (%.6f, %.6f)' % side)
    print('PASS: per-camera letterbox projection')
    return 0


if __name__ == '__main__':
    sys.exit(main())
