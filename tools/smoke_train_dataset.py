#!/usr/bin/env python
"""One-step training smoke through the real dataset + pipeline.

Uses the synthetic OpenLane-V2 sample written by
``tools/make_synthetic_sample.py`` and the pickles from
``tools/data_process.py``, so it exercises:

    dataset -> pipeline -> DataLoader -> model.forward_train -> losses -> backward

It is the last layer below a full ``tools/train.py`` run. The dataset is not real
data; the point is to prove the wiring, shapes and gradients.

Run::

    python tools/make_synthetic_sample.py
    python tools/data_process.py --data-dict data_dict_example.json --subset example
    python tools/smoke_train_dataset.py
"""

import argparse
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def unwrap(value):
    from mmcv.parallel import DataContainer
    return value.data if isinstance(value, DataContainer) else value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='projects/configs/'
                        'lanesegnet_regx800m_olv2_subset_A.py')
    parser.add_argument('--ann', default='data/OpenLane-V2/example_train_lanesegnet.pkl')
    parser.add_argument('--data-root', default='data/OpenLane-V2/',
                        help='image root; override for a fixture/partial shard')
    # 合成样本经过 crop -> 固定 resize 256x704 -> pad(32)；
    # 基线 neck 输出 stride 8，因此必须用同名 s8 网格。
    parser.add_argument('--grid', default='work_dirs/bev_grid_hw_256x704_s8_nz2_64x128.npz')
    parser.add_argument('--steps', type=int, default=1)
    parser.add_argument('--scale', type=float, default=None,
                        help='override RandomScaleImageMultiViewImage scales')
    parser.add_argument('--tiny', action='store_true',
                        help='shrink channels/queries/layers so one CPU step '
                             'finishes in a few seconds')
    args = parser.parse_args()

    from mmcv import Config
    from mmcv.parallel import collate
    import projects  # noqa: F401
    import projects.lanesegnet  # noqa: F401
    from mmdet3d.datasets import build_dataset
    from mmdet3d.models import build_model
    from torch.utils.data import DataLoader

    cfg = Config.fromfile(args.config)
    cfg.data.train.ann_file = args.ann
    cfg.data.train.data_root = 'data/OpenLane-V2/'
    cfg.data.train.filter_map_change = False
    if args.scale is not None:
        for t in cfg.data.train.pipeline:
            if t['type'] == 'RandomScaleImageMultiViewImage':
                t['scales'] = [args.scale]
    if args.tiny:
        # Same code path, smaller tensors: this is the dataset -> loss wiring
        # test, not a representative model.
        d = 64
        cfg.model.bev_constructor.embed_dims = d
        cfg.model.bev_constructor.mid_channels = d
        cfg.model.lane_head.in_channels = d
        cfg.model.lane_head.num_query = 32
        temporal = cfg.model.lane_head.transformer.get('temporal')
        if temporal is not None:
            # 20 current + 12 temporal keeps Q=32 in the tiny smoke path.
            temporal.num_current = 20
            temporal.num_temporal = 12
        cfg.model.lane_head.transformer.embed_dims = d
        cfg.model.lane_head.transformer.decoder.num_layers = 3
        cfg.model.lane_head.transformer.decoder.embed_dims = d
        cfg.model.lane_head.transformer.decoder.low_rank_dim = 4
        cfg.model.lclc_head.in_channels_o1 = d
        cfg.model.lclc_head.in_channels_o2 = d

    dataset = build_dataset(cfg.data.train)
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0,
                        collate_fn=collate)
    model = build_model(cfg.model, train_cfg=cfg.get('train_cfg'),
                        test_cfg=cfg.get('test_cfg')).train()
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad],
                           lr=1e-4)

    for step, data in enumerate(loader):
        data = {k: unwrap(v) for k, v in data.items()}
        # collate keeps a batch of 1 as a list for every DataContainer. The img
        # element is already (B, queue, N, C, H, W); do not stack another dim.
        if isinstance(data.get('img'), list):
            data['img'] = data['img'][0]
        # collate wraps each per-image payload once more: [[tensor]] -> [tensor]
        for key in list(data):
            if key == 'img_metas' or key.startswith('gt_'):
                v = data[key]
                if isinstance(v, list) and len(v) == 1 and isinstance(v[0], list):
                    data[key] = v[0]
        print('img', tuple(data['img'].shape), flush=True)
        opt.zero_grad()
        print('forward...', flush=True)
        losses = model.forward_train(**data)
        print('forward done', flush=True)
        total = sum(v for v in losses.values() if torch.is_tensor(v))
        print('step %d: %d losses, total %.4f' % (step, len(losses), total.item()))
        print('backward...', flush=True)
        total.backward()
        print('backward done', flush=True)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 35.0)
        opt.step()
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        finite = all(torch.isfinite(g).all() for g in grads)
        print('   %d grad tensors, finite=%s' % (len(grads), finite))
        if step + 1 >= args.steps:
            break
    print('PASS')
    return 0


if __name__ == '__main__':
    sys.exit(main())
