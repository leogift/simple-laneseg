#!/usr/bin/env python
"""Lock the selected architecture contract against accidental drift.

The current baseline is intentionally:
  RegNet_X_800MF + SingleScalePAFPN(stride-8) + SimpleBEV(per-sample LUT)
  + 3-layer NPULaneDecoder(40 queries, 12 anchors) + LaneSegHead
  + GatedRelationshipHead.

Run::

    python tools/verify_architecture_contract.py
"""

import os
import sys

from mmcv import Config

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

CONFIG = os.path.join(
    ROOT, 'projects/configs/lanesegnet_regx800m_olv2_subset_A.py')


def main():
    cfg = Config.fromfile(CONFIG)
    model = cfg.model
    decoder = model.lane_head.transformer.decoder

    checks = [
        ('backbone', model.img_backbone.type, 'TorchvisionRegNet'),
        ('backbone.arch', model.img_backbone.arch, 'regnet_x_800mf'),
        ('backbone.pretrained', model.img_backbone.pretrained, True),
        ('neck', model.img_neck.type, 'SingleScalePAFPN'),
        ('view transform', model.bev_constructor.type,
         'SimpleBEVConstructer'),
        ('bev_h', model.bev_constructor.bev_h, 64),
        ('bev_w', model.bev_constructor.bev_w, 128),
        ('num_z', model.bev_constructor.num_z, 2),
        ('stride', model.bev_constructor.stride, 8),
        ('fusion_mode', model.bev_constructor.fusion_mode, 'max'),
        ('num_query', model.lane_head.num_query, 40),
        ('decoder layers', decoder.num_layers, 3),
        ('temporal current', model.lane_head.transformer.temporal.num_current, 25),
        ('temporal temporal', model.lane_head.transformer.temporal.num_temporal, 15),
        ('n_points', model.lane_head.transformer.points_num, 8),
        ('code_size', model.lane_head.code_size, 72),
        ('topology head', model.lclc_head.type,
         'GatedRelationshipHead'),
        ('topology dist_threshold',
         model.lclc_head.dist_threshold, 8.0),
    ]
    failures = []
    for name, got, want in checks:
        if got != want:
            failures.append('%s: got %r, want %r' % (name, got, want))
        print('%-28s %r' % (name, got))

    if 'grid_path' in model.bev_constructor:
        failures.append('bev_constructor must not contain grid_path')
    if model.bev_constructor.get('cache_static_grid', None) is not None:
        failures.append('cache_static_grid must not be present')
    if failures:
        for item in failures:
            print('FAIL: ' + item)
        return 1
    print('PASS: architecture contract matches the selected baseline')
    return 0


if __name__ == '__main__':
    sys.exit(main())
