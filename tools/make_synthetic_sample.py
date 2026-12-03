#!/usr/bin/env python
"""Create a tiny OpenLane-V2-format sample for pipeline smoke tests.

The 300 MB official sample is on Google Drive, which the sandbox proxy blocks.
This script writes the same on-disk layout (info/*-ls.json + 7 camera images)
for 2 frames of 1 segment, plus a data_dict_example.json, so that
``tools/data_process.py`` and the dataset/pipeline can be exercised offline.

It is synthetic: identity calibration, two straight lanes, one traffic light.
Never train a real model on it.

Run::

    python tools/make_synthetic_sample.py
    python tools/data_process.py --data-dict data_dict_example.json --subset example
"""

import json
import os

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, 'data', 'OpenLane-V2')
CAMS = ('ring_front_center', 'ring_front_left', 'ring_front_right',
        'ring_rear_left', 'ring_rear_right', 'ring_side_left', 'ring_side_right')
H, W = 800, 1024
SEGMENT = 'synthetic_0001'
TIMESTAMPS = ['1000', '2000']


def camera_info(ts, cam):
    return dict(
        image_path='train/%s/image/%s/%s.jpg' % (SEGMENT, cam, ts),
        extrinsic=dict(rotation=np.eye(3).tolist(),
                       translation=[0.0, 0.0, 0.0]),
        intrinsic=dict(K=[[800.0, 0.0, W / 2.0],
                          [0.0, 800.0, H / 2.0],
                          [0.0, 0.0, 1.0]]))


def frame(ts):
    lanes = []
    for k, y0 in enumerate((-1.75, 1.75)):
        xs = np.linspace(0.0, 40.0, 10)
        pts = np.stack([xs, np.full_like(xs, y0), np.zeros_like(xs)], axis=-1)
        lanes.append(dict(
            id=k,
            centerline=pts.tolist(),
            left_laneline=(pts + [0.0, 1.75, 0.0]).tolist(),
            right_laneline=(pts - [0.0, 1.75, 0.0]).tolist(),
            left_laneline_type=1,
            right_laneline_type=1,
            is_intersection_or_connector=False,
        ))
    n = len(lanes)
    return dict(
        version='synthetic',
        segment_id=SEGMENT,
        meta_data=dict(source='synthetic', source_id=SEGMENT),
        timestamp=ts,
        sensor={cam: camera_info(ts, cam) for cam in CAMS},
        pose=dict(rotation=np.eye(3).tolist(), translation=[0.0, 0.0, 0.0]),
        annotation=dict(
            lane_segment=lanes,
            traffic_element=[dict(id=0, category=1, attribute=1,
                                  points=[[500, 300], [540, 340]])],
            area=[],
            topology_lsls=np.eye(n, dtype=np.int8).tolist(),
            topology_lste=np.zeros((n, 1), dtype=np.int8).tolist(),
        ),
    )


def main():
    for ts in TIMESTAMPS:
        frame_dir = os.path.join(DATA, 'train', SEGMENT)
        info_dir = os.path.join(frame_dir, 'info')
        os.makedirs(info_dir, exist_ok=True)
        with open(os.path.join(info_dir, '%s-ls.json' % ts), 'w') as f:
            json.dump(frame(ts), f)

        # smooth image so JPEG is small and the backbone has something to read
        yy, xx = np.mgrid[0:H, 0:W]
        base = ((xx / W + yy / H) * 127.5).astype(np.uint8)
        for cam in CAMS:
            img_dir = os.path.join(frame_dir, 'image', cam)
            os.makedirs(img_dir, exist_ok=True)
            img = np.stack([base, base, base], axis=-1)
            cv2.imwrite(os.path.join(img_dir, '%s.jpg' % ts), img)

    data_dict = dict(train={SEGMENT: ['%s.json' % ts for ts in TIMESTAMPS]})
    with open(os.path.join(DATA, 'data_dict_example.json'), 'w') as f:
        json.dump(data_dict, f)
    print('wrote %s (%d frames, %d cameras)' % (
        os.path.join(DATA, 'data_dict_example.json'), len(TIMESTAMPS), len(CAMS)))


if __name__ == '__main__':
    main()
