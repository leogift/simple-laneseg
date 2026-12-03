#!/usr/bin/env python
#---------------------------------------------------------------------------------------#
# LaneSegNet: Map Learning with Lane Segment Perception for Autonomous Driving          #
# Source code: https://github.com/OpenDriveLab/LaneSegNet                               #
# Copyright (c) OpenDriveLab. All rights reserved.                                      #
#---------------------------------------------------------------------------------------#
"""Evaluate a LaneSegNet checkpoint on Apple Silicon (MPS) or CPU.

``tools/test.py`` uses ``MMDataParallel``/``.cuda()``. This entry runs the same
model and dataset on a single MPS/CPU device through
``tools.mps_utils.DeviceDataParallel`` and calls the dataset's own
``evaluate`` (OpenLane-V2 mAP / TOP_lsls).

Example::

    export PYTORCH_ENABLE_MPS_FALLBACK=1
    python tools/test_mps.py \
        projects/configs/lanesegnet_regx800m_olv2_subset_A.py \
        work_dirs/mps_lanesegnet/latest.pth \
        --workers 2
"""

import os

os.environ.setdefault('PYTORCH_ENABLE_MPS_FALLBACK', '1')

import argparse

import mmcv
import torch
from mmcv import Config, DictAction
from mmcv.runner import get_root_logger
from mmdet.datasets import build_dataloader
from mmdet3d.datasets import build_dataset
from mmdet3d.models import build_model

try:
    from mps_utils import DeviceDataParallel, inference, resolve_device
except ImportError:  # `python -m tools.test_mps`
    from tools.mps_utils import DeviceDataParallel, inference, resolve_device


def parse_args():
    parser = argparse.ArgumentParser(description='Test LaneSegNet on MPS/CPU')
    parser.add_argument('config', help='test config file path')
    parser.add_argument('checkpoint', help='checkpoint file')
    parser.add_argument('--device', default=None)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--out', default=None,
                        help='optional pickle of the raw result list')
    parser.add_argument('--cfg-options', nargs='+', action=DictAction)
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = Config.fromfile(args.config)
    if args.cfg_options is not None:
        cfg.merge_from_dict(args.cfg_options)

    device = resolve_device(args.device)
    logger = get_root_logger(log_level=cfg.get('log_level', 'INFO'))
    logger.info('Device: %s (torch %s, MPS available: %s)'
                % (device, torch.__version__,
                   getattr(torch.backends, 'mps', None) is not None
                   and torch.backends.mps.is_available()))

    dataset = build_dataset(cfg.data.test)
    data_loader = build_dataloader(
        dataset,
        samples_per_gpu=1,
        workers_per_gpu=args.workers,
        num_gpus=1,
        dist=False,
        shuffle=False,
        pin_memory=False,
        persistent_workers=False,
    )

    model = build_model(cfg.model,
                        train_cfg=cfg.get('train_cfg'),
                        test_cfg=cfg.get('test_cfg'))
    ckpt = torch.load(args.checkpoint, map_location='cpu')
    state = ckpt.get('state_dict', ckpt)
    if state and all(k.startswith('module.') for k in state):
        state = {k[len('module.'):]: v for k, v in state.items()}
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing or unexpected:
        logger.warning('checkpoint key mismatch: %d missing, %d unexpected'
                       % (len(missing), len(unexpected)))
    model.to(device)
    model.eval()
    wrapped = DeviceDataParallel(model, device)

    results = inference(wrapped, data_loader)
    if args.out:
        mmcv.dump(results, args.out)
        logger.info('raw results written to %s' % args.out)

    metrics = dataset.evaluate(results, logger=logger)
    logger.info('Results: %s' % metrics)
    print(metrics)
    return metrics


if __name__ == '__main__':
    main()
