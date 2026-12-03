#!/usr/bin/env python
#---------------------------------------------------------------------------------------#
# LaneSegNet: Map Learning with Lane Segment Perception for Autonomous Driving          #
# Source code: https://github.com/OpenDriveLab/LaneSegNet                               #
# Copyright (c) OpenDriveLab. All rights reserved.                                      #
#---------------------------------------------------------------------------------------#
"""Export the full ``image -> BEV`` view transform (backbone + FPN + bev).

``tools/export_edge_onnx.py`` exports the four edge modules in isolation. This
script exports the part that was still missing from a whole-model graph: the
ResNet50 backbone, the FPN, and the BEV constructor, in one ONNX file with the
image tensor as the only input.

It targets the edge config only. The ``SimpleBEVConstructer`` geometry is
baked, so ``img_metas`` is not needed; the wrapper strips the detector's Python
state (``scene_token`` / ``prev_bev`` / ``can_bus``) and traces just::

    img -> backbone -> FPN -> SimpleBEVConstructer -> (B, H*W, C)

The decoder / lane head / topology head are already covered by the per-module
exports, so this is the missing first half of the whole model.

Requires the mmcv / mmdet / mmdet3d environment (same as training). Example::

    python tools/export_edge_full_model.py \
        projects/configs/lanesegnet_regx800m_olv2_subset_A.py \
        --grid work_dirs/bev_grid_hw_256x704_s8_nz2_64x128.npz \
        --load-from work_dirs/mps_lanesegnet/latest.pth \
        --out work_dirs/edge_onnx/img2bev.onnx \
        --img-h 256 --img-w 704 --num-cams 7
"""

import argparse
import os
import shutil
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def _load_checkpoint(model, path, logger):
    import torch
    ckpt = torch.load(path, map_location='cpu')
    state = ckpt.get('state_dict', ckpt)
    if state and all(k.startswith('module.') for k in state):
        state = {k[len('module.'):]: v for k, v in state.items()}
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing or unexpected:
        logger.info('checkpoint key mismatch: %d missing, %d unexpected'
                    % (len(missing), len(unexpected)))
        for k in list(missing)[:10]:
            logger.info('  missing: %s' % k)
        for k in list(unexpected)[:10]:
            logger.info('  unexpected: %s' % k)
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config')
    parser.add_argument('--grid', default=None,
                        help='precomputed grid .npz (optional)')
    parser.add_argument('--meta', default=None,
                        help='img_metas pickle with lidar2img/pad_shape')
    parser.add_argument('--lidar2img', default=None,
                        help='.npy/.npz ego->pixel matrices')
    parser.add_argument('--bev-h', type=int, default=64)
    parser.add_argument('--bev-w', type=int, default=128)
    parser.add_argument('--num-z', type=int, default=2)
    parser.add_argument('--stride', type=int, default=8)
    parser.add_argument('--load-from', default=None,
                        help='checkpoint (random weights if omitted)')
    parser.add_argument('--out', default='work_dirs/edge_onnx/img2bev.onnx')
    parser.add_argument('--img-h', type=int, default=256)
    parser.add_argument('--img-w', type=int, default=704)
    parser.add_argument('--num-cams', type=int, default=7)
    parser.add_argument('--opset', type=int, default=16)
    parser.add_argument('--target', default='qc8775',
                        choices=['j6b', 'm57', 'qc8775'])
    parser.add_argument('--skip-check', action='store_true')
    parser.add_argument('--input-4d', action='store_true', default=True,
                        help='export a (N,3,H,W) input and a rank<=4 '
                             'backbone/neck/BEV graph (default)')
    parser.add_argument('--deploy-fuse', action='store_true',
                        help='fold Conv+BN in the view transform before export')
    args = parser.parse_args()

    import torch
    import torch.nn as nn
    from mmcv import Config
    from mmdet3d.models import build_model

    from tools.export_edge_onnx import (audit_onnx, infer_and_enforce_shapes,
                                    optimize_onnx, replace_pow_square)
    from tools.export_end2end_onnx import _load_export_grid

    import logging
    logger = logging.getLogger('lanesegnet_export')
    logging.basicConfig(level=logging.INFO)
    cfg = Config.fromfile(args.config)
    model = build_model(cfg.model,
                        train_cfg=cfg.get('train_cfg'),
                        test_cfg=cfg.get('test_cfg'))
    if args.load_from is not None:
        _load_checkpoint(model, args.load_from, logger)
    model.eval()
    if args.deploy_fuse and hasattr(model.bev_constructor, 'deploy_fuse'):
        model.bev_constructor.deploy_fuse()

    class _ImgToBev(nn.Module):
        def __init__(self, detector):
            super().__init__()
            self.detector = detector

        def forward(self, img, bev_grid):
            # extract_img_feat: img -> (backbone -> FPN), no img_metas needed.
            mlvl = self.detector.extract_img_feat(img=img, img_metas=None)
            # 烘焙 LUT 作为外部输入；valid mask 已删除。
            return self.detector.bev_constructor(
                mlvl, img_metas=None, prev_bev=None, bev_grid=bev_grid)

    class _ImgToBev4D(nn.Module):
        def __init__(self, detector):
            super().__init__()
            self.detector = detector

        def forward(self, img, bev_grid):
            # (N,3,H,W), implicit B=1; bypass extract_img_feat's 5-D view so the
            # exported graph has no rank>4 backbone/neck/BEV intermediate.
            feats = self.detector.img_backbone(img)
            if isinstance(feats, dict):
                feats = list(feats.values())
            if self.detector.with_img_neck:
                feats = self.detector.img_neck(feats)
            return self.detector.bev_constructor(
                feats, img_metas=None, prev_bev=None, bev_grid=bev_grid)

    wrapper = (_ImgToBev4D(model) if args.input_4d
               else _ImgToBev(model)).eval()
    grid0 = torch.from_numpy(_load_export_grid(args, args.num_cams)).clone()
    dummy = (torch.zeros(args.num_cams, 3, args.img_h, args.img_w)
             if args.input_4d else
             torch.zeros(1, args.num_cams, 3, args.img_h, args.img_w))

    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or '.', exist_ok=True)
    # Export to local /tmp first: the mounted workspace can briefly refuse an
    # open() of a just-written large ONNX file.
    tmp_path = args.out
    if os.path.abspath(args.out).startswith('/sessions/') or args.out.startswith('work_dirs'):
        tmp_path = tempfile.mktemp(suffix='.onnx')
    with torch.no_grad():
        torch.onnx.export(
            wrapper, (dummy, grid0), tmp_path,
            input_names=['img', 'bev_grid'],
            output_names=['bev_feat'],
            opset_version=args.opset, do_constant_folding=True,
            dynamic_axes=None)
    for _ in range(100):
        if os.path.exists(tmp_path) and os.path.getsize(tmp_path) > 0:
            break
        time.sleep(0.1)
    _, n_pow = replace_pow_square(tmp_path)
    n_fused = optimize_onnx(tmp_path)
    shape_report = infer_and_enforce_shapes(
        tmp_path, max_rank=4, fail_on_unranked=True)
    logger.info('[img2bev] %s (Pow->Mul: %d, fused: %d)' % (args.out, n_pow, n_fused))
    report = audit_onnx(tmp_path, target=args.target)

    if not args.skip_check:
        import numpy as np
        import onnxruntime as ort
        torch.manual_seed(0)
        img = (torch.randn(args.num_cams, 3, args.img_h, args.img_w)
               if args.input_4d else
               torch.randn(1, args.num_cams, 3, args.img_h, args.img_w))
        sess = ort.InferenceSession(tmp_path, providers=['CPUExecutionProvider'])
        ort_out = sess.run(None, {
            'img': img.numpy(), 'bev_grid': grid0.numpy()})[0]
        with torch.no_grad():
            ref = wrapper(img, grid0).numpy()
        diff = np.abs(ort_out - ref)
        ok = bool(diff.max() <= 2e-4)
        logger.info('img2bev ORT parity: max|diff| = %.3e (atol 2e-4) %s'
                    % (diff.max(), 'PASS' if ok else 'FAIL'))
        if not ok:
            raise SystemExit('img2bev ORT parity failed')
    if tmp_path != args.out:
        shutil.copy(tmp_path, args.out)
    return 0


if __name__ == '__main__':
    sys.exit(main())
