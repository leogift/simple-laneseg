#!/usr/bin/env python
#---------------------------------------------------------------------------------------#
# LaneSegNet: Map Learning with Lane Segment Perception for Autonomous Driving          #
# Source code: https://github.com/OpenDriveLab/LaneSegNet                               #
# Copyright (c) OpenDriveLab. All rights reserved.                                      #
#---------------------------------------------------------------------------------------#
"""Single-device training on Apple Silicon (MPS) or CPU.

``tools/train.py`` calls ``mmdet3d.apis.train_model``, which wraps the model in
``MMDataParallel`` and calls ``.cuda()``. This entry does the same job without
CUDA:

* model is moved to ``mps`` (or ``cpu``) and wrapped in
  :class:`tools.mps_utils.DeviceDataParallel`, which unwraps ``DataContainer``
  and moves tensors;
* losses are aggregated by :func:`tools.mps_utils.batch_processor` (the model
  returns a dict of named losses, not a single ``loss`` key);
* :class:`tools.mps_utils.GradAccumHook` supports gradient accumulation, so
  ``samples_per_gpu=1`` with ``--cumulative-iters 8`` matches the official
  8-GPU x 1-sample recipe;
* checkpoints are saved with CPU tensors, so they can later be loaded on CUDA.

The only supported config is ``lanesegnet_regx800m_olv2_subset_A.py``. It avoids
MSDeformAttn / NonZero, but the view transform and the decoder's anchor read
still use native ``F.grid_sample``; on torch <= 2.2 its MPS backward needs
``PYTORCH_ENABLE_MPS_FALLBACK=1`` (CPU fallback).

Examples::

    export PYTORCH_ENABLE_MPS_FALLBACK=1
    python tools/train_mps.py \
        projects/configs/lanesegnet_regx800m_olv2_subset_A.py \
        --work-dir work_dirs/mps_lanesegnet \
        --samples-per-gpu 1 --workers 2 --cumulative-iters 8 \
        --no-validate
"""

import os

os.environ.setdefault('PYTORCH_ENABLE_MPS_FALLBACK', '1')

import argparse
import sys
import time
import warnings
from os import path as osp

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import mmcv
import torch
from mmcv import Config, DictAction
from mmcv.runner import build_optimizer, build_runner, get_root_logger
from mmdet.apis import set_random_seed
from mmdet.datasets import build_dataloader
from mmdet3d.datasets import build_dataset
from mmdet3d.models import build_model
from mmdet3d.utils import collect_env

try:
    from mps_utils import (DeviceDataParallel, GradAccumHook, MpsEvalHook,
                           batch_processor, resolve_device)
except ImportError:  # `python -m tools.train_mps`
    from tools.mps_utils import (DeviceDataParallel, FreezeBNHook,
                                 GradAccumHook, MpsEvalHook, batch_processor,
                                 resolve_device)


def parse_args():
    parser = argparse.ArgumentParser(description='Train LaneSegNet on MPS/CPU')
    parser.add_argument('config', help='train config file path')
    parser.add_argument('--work-dir', help='the dir to save logs and models')
    parser.add_argument('--resume-from', help='checkpoint to resume from')
    parser.add_argument('--load-from', help='checkpoint to initialize from')
    parser.add_argument('--no-validate', action='store_true')
    parser.add_argument('--device', default=None,
                        help="'mps', 'cpu', or an explicit torch device")
    parser.add_argument('--samples-per-gpu', type=int, default=None)
    parser.add_argument('--workers', type=int, default=None,
                        help='dataloader workers (MPS: 0-2 is a good start)')
    parser.add_argument('--cumulative-iters', type=int, default=1,
                        help='gradient accumulation steps')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--deterministic', action='store_true')
    parser.add_argument('--freeze-bn', action='store_true',
                        help='keep BatchNorm2d in eval mode (small-batch MPS)')
    parser.add_argument('--cfg-options', nargs='+', action=DictAction,
                        help='override config settings, key=value')
    return parser.parse_args()


def main():
    args = parse_args()

    cfg = Config.fromfile(args.config)
    if args.cfg_options is not None:
        cfg.merge_from_dict(args.cfg_options)

    device = resolve_device(args.device)
    if device.type not in ('mps', 'cpu'):
        raise SystemExit('this entry only supports mps/cpu, got %r' % (device,))
    if device.type == 'mps' and not torch.backends.mps.is_available():
        warnings.warn('MPS requested but not available; falling back to CPU')
        device = torch.device('cpu')

    if device.type == 'mps':
        notes = []
        bc = cfg.model.get('bev_constructor', None)
        if bc is not None and bc.get('type') == 'SimpleBEVConstructer':
            # 4-D native GridSample: forward has an MPS kernel, backward may
            # fall back to CPU on torch <= 2.2.
            notes.append('bev native GridSample (backward may fall back to CPU)')
        else:
            warnings.warn(
                'this config does not use SimpleBEVConstructer; only the '
                'single hardware baseline is supported')
        dec_cfg = cfg.model.lane_head.transformer.decoder
        if dec_cfg.get('type') == 'NPULaneDecoder':
            notes.append('decoder native GridSample + rank-%d attention'
                         % dec_cfg.get('low_rank_dim', 32))
        # mmdet's mask match costs use torch.einsum; replace them with the
        # gather/matmul variants registered in projects/lanesegnet/core/lane.
        from projects.lanesegnet.core.lane import match_cost as _mps_costs  # noqa: F401
        lane_cfg = cfg.get('train_cfg', None)
        lane_cfg = lane_cfg.get('lane', None) if lane_cfg is not None else None
        assigner = lane_cfg.get('assigner', None) if lane_cfg is not None else None
        if assigner is not None:
            for key, typ in (('cls_cost', 'MpsFocalLossCost'),
                             ('mask_cost', 'MpsCrossEntropyLossCost'),
                             ('dice_cost', 'MpsDiceCost')):
                if key in assigner:
                    assigner[key]['type'] = typ
            notes.append('assigner costs=cls/mask/dice gather/matmul')
        logger_note = 'MPS overrides: ' + ', '.join(notes)
    else:
        logger_note = None

    if args.samples_per_gpu is not None:
        cfg.data.samples_per_gpu = args.samples_per_gpu
    if args.workers is not None:
        cfg.data.workers_per_gpu = args.workers

    if args.work_dir is not None:
        cfg.work_dir = args.work_dir
    elif cfg.get('work_dir', None) is None:
        cfg.work_dir = osp.join('./work_dirs',
                                osp.splitext(osp.basename(args.config))[0])
    if args.resume_from is not None:
        cfg.resume_from = args.resume_from
    if args.load_from is not None:
        cfg.load_from = args.load_from

    mmcv.mkdir_or_exist(osp.abspath(cfg.work_dir))
    cfg.dump(osp.join(cfg.work_dir, osp.basename(args.config)))

    timestamp = time.strftime('%Y%m%d_%H%M%S', time.localtime())
    log_file = osp.join(cfg.work_dir, '%s.log' % timestamp)
    logger = get_root_logger(log_file=log_file, log_level=cfg.log_level)

    meta = dict()
    env_info = '\n'.join('%s: %s' % (k, v)
                         for k, v in collect_env().items())
    logger.info('Environment info:\n%s\n%s' % ('-' * 60, env_info))
    meta['env_info'] = env_info
    meta['config'] = cfg.pretty_text

    seed = args.seed
    set_random_seed(seed, deterministic=args.deterministic)
    if getattr(torch.backends, 'mps', None) is not None \
            and torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)
    cfg.seed = seed
    meta['seed'] = seed
    meta['exp_name'] = osp.basename(args.config)

    logger.info('Device: %s (torch %s, MPS available: %s)'
                % (device, torch.__version__,
                   getattr(torch.backends, 'mps', None) is not None
                   and torch.backends.mps.is_available()))
    if logger_note:
        logger.info(logger_note)
    logger.info('Config:\n%s' % cfg.pretty_text)

    model = build_model(cfg.model,
                        train_cfg=cfg.get('train_cfg'),
                        test_cfg=cfg.get('test_cfg'))
    model.init_weights()
    model.to(device)
    datasets = [build_dataset(cfg.data.train)]
    model.CLASSES = datasets[0].CLASSES

    if cfg.checkpoint_config is not None:
        cfg.checkpoint_config.meta = dict(
            config=cfg.pretty_text, CLASSES=datasets[0].CLASSES)

    data_loader = build_dataloader(
        datasets[0],
        samples_per_gpu=cfg.data.samples_per_gpu,
        workers_per_gpu=cfg.data.workers_per_gpu,
        num_gpus=1,
        dist=False,
        shuffle=True,
        seed=seed,
        pin_memory=False,
        persistent_workers=False,
    )

    optimizer = build_optimizer(model, cfg.optimizer)
    wrapped = DeviceDataParallel(model, device)
    runner = build_runner(
        cfg.runner,
        default_args=dict(
            model=wrapped,
            batch_processor=batch_processor,
            optimizer=optimizer,
            work_dir=cfg.work_dir,
            logger=logger,
            meta=meta,
        ))

    # Tensorboard is optional; drop the hook if the package is absent.
    try:
        import tensorboard  # noqa: F401
    except Exception:
        cfg.log_config.hooks = [
            h for h in cfg.log_config.hooks
            if h.get('type') != 'TensorboardLoggerHook']

    runner.register_training_hooks(
        cfg.lr_config, None, cfg.checkpoint_config, cfg.log_config,
        cfg.get('momentum_config', None))
    grad_clip = None
    if cfg.get('optimizer_config') is not None:
        grad_clip = cfg.optimizer_config.get('grad_clip', None)
    runner.register_hook(
        GradAccumHook(args.cumulative_iters, grad_clip=grad_clip))
    if args.freeze_bn:
        runner.register_hook(FreezeBNHook())

    if (not args.no_validate and cfg.get('evaluation') is not None
            and cfg.data.get('val') is not None):
        val_dataset = build_dataset(cfg.data.val)
        val_loader = build_dataloader(
            val_dataset,
            samples_per_gpu=1,
            workers_per_gpu=min(cfg.data.workers_per_gpu, 2),
            num_gpus=1,
            dist=False,
            shuffle=False,
            pin_memory=False,
            persistent_workers=False,
        )
        runner.register_hook(MpsEvalHook(
            val_loader, interval=cfg.evaluation.get('interval', 1)))

    if cfg.get('resume_from'):
        runner.resume(cfg.resume_from)
    elif cfg.get('load_from'):
        runner.load_checkpoint(cfg.load_from)

    logger.info('Single-device: samples_per_gpu=%d, workers=%d, '
                'cumulative_iters=%d, effective batch=%d'
                % (cfg.data.samples_per_gpu, cfg.data.workers_per_gpu,
                   args.cumulative_iters,
                   cfg.data.samples_per_gpu * args.cumulative_iters))
    logger.info('LR is taken from the config unchanged; the official recipe '
                'is 8 GPUs x 1 sample. Use --cumulative-iters 8 to match the '
                'effective batch, or override optimizer.lr via --cfg-options.')

    runner.run([data_loader], cfg.workflow)


if __name__ == '__main__':
    main()
