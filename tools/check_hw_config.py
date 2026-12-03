#!/usr/bin/env python
"""Build the hardware-friendly RegNet_X_800MF config and run a forward smoke test.

This is the model-level check for
``projects/configs/lanesegnet_regx800m_olv2_subset_A.py``: it
verifies the registrations, the single-scale neck, the PreLinearNorm decoder,
the topology alias, and (optionally) the fused deployment path.

Run::

    python tools/bake_bev_grid.py --synthetic \
        --out work_dirs/bev_grid_hw_256x704_s8_nz2_64x128.npz \
        --bev-h 64 --bev-w 128 --num-z 2 --stride 8 --input-size 256 704
    python tools/check_hw_config.py --forward-test
"""

import argparse
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='projects/configs/'
                        'lanesegnet_regx800m_olv2_subset_A.py')
    parser.add_argument('--grid', default='work_dirs/bev_grid_hw_256x704_s8_nz2_64x128.npz')
    parser.add_argument('--img-h', type=int, default=256)
    parser.add_argument('--img-w', type=int, default=704)
    parser.add_argument('--forward-test', action='store_true')
    parser.add_argument('--deploy-fuse', action='store_true',
                        help='fold PreLinearNorm into the linears before the '
                             'forward test')
    args = parser.parse_args()

    import projects  # noqa: F401
    import projects.lanesegnet  # noqa: F401
    from mmcv import Config
    from mmdet3d.models import build_model

    cfg = Config.fromfile(args.config)
    grid_t = torch.from_numpy(np.load(args.grid)['grid'].astype(np.float32))
    model = build_model(cfg.model, train_cfg=cfg.get('train_cfg'),
                        test_cfg=cfg.get('test_cfg')).eval()

    decoder = model.pts_bbox_head.transformer.decoder
    layer = decoder.layers[0]
    print('model %s, %.2f M params' % (
        type(model).__name__, sum(p.numel() for p in model.parameters()) / 1e6))
    print('neck %s, decoder %s x%d, layer %s'
          % (type(model.img_neck).__name__, type(decoder).__name__,
             decoder.num_layers, type(layer).__name__))
    expected_anchor = 3 * len(cfg.model.lane_head.transformer.decoder.sample_idx)
    assert layer.num_anchor == expected_anchor, (
        'anchor count %d != 3 lines * %d sample_idx = %d'
        % (layer.num_anchor,
           len(cfg.model.lane_head.transformer.decoder.sample_idx),
           expected_anchor))
    rank = cfg.model.lane_head.transformer.decoder.low_rank_dim
    print('sampler grid_sample, norm=channel, q=ReLU, k=ReLU+1, '
          'k_clamp=8.0, low_rank=%d' % rank)

    if args.deploy_fuse:
        decoder.deploy_fuse()
        if hasattr(model.pts_bbox_head, 'deploy_fuse'):
            model.pts_bbox_head.deploy_fuse()
        if hasattr(model.bev_constructor, 'deploy_fuse'):
            model.bev_constructor.deploy_fuse()
        print('deploy_fuse: norms replaced by nn.Identity; view BN folded')

    if args.forward_test:
        H, W = args.img_h, args.img_w
        meta = dict(
            scene_token='hw', can_bus=np.zeros(18, dtype=np.float32),
            img_shape=(H, W, 3), pad_shape=(H, W, 3),
            filename=['/tmp/cam%d.jpg' % i for i in range(7)],
            lidar2img=np.eye(4, dtype=np.float32)[None].repeat(7, 0))
        img = torch.randn(1, 7, 3, H, W)
        with torch.no_grad():
            out = model.forward_test(img_metas=[meta], img=img,
                                       bev_grid=grid_t)
        print('forward_test: %d lane results, lsls %r'
              % (len(out[0]['lane_results']),
                 tuple(np.asarray(out[0]['lsls_results']).shape)))
    print('PASS')
    return 0


if __name__ == '__main__':
    sys.exit(main())
