#!/usr/bin/env python
"""Probe that a loader-side grid really depends on each sample's calibration."""

import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def _result(shift):
    lidar2img = []
    for _ in range(7):
        m = np.eye(4, dtype=np.float32)
        m[0, 3] = float(shift)
        lidar2img.append(m)
    return dict(
        img=[np.zeros((256, 704, 3), dtype=np.float32) for _ in range(7)],
        pad_shape=[np.array([256, 704, 3]) for _ in range(7)],
        lidar2img=lidar2img,
    )


def main():
    import projects  # noqa: F401
    import projects.lanesegnet  # noqa: F401
    from projects.lanesegnet.datasets.pipelines.transform_3d import BuildBEVGrid

    pc = [-51.2, -25.6, -2.3, 51.2, 25.6, 1.7]
    build = BuildBEVGrid(pc, 64, 128, num_z=2, stride=8)
    a = build(_result(0.0))['bev_grid']
    b = build(_result(1.0))['bev_grid']
    if a.shape != (7, 128, 128, 2):
        raise SystemExit('unexpected grid shape %r' % (a.shape,))
    if np.allclose(a, b):
        raise SystemExit('grid did not depend on per-sample calibration')
    print('grid A shape:', a.shape)
    print('grid B shape:', b.shape)
    print('max |A-B|:', float(np.abs(a - b).max()))
    print('PASS: per-sample BEV grid follows sample calibration')
    return 0


if __name__ == '__main__':
    sys.exit(main())
