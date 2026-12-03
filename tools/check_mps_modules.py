#!/usr/bin/env python
#---------------------------------------------------------------------------------------#
# LaneSegNet: Map Learning with Lane Segment Perception for Autonomous Driving          #
# Source code: https://github.com/OpenDriveLab/LaneSegNet                               #
# Copyright (c) OpenDriveLab. All rights reserved.                                      #
#---------------------------------------------------------------------------------------#
"""Forward/backward smoke tests for the edge modules on Apple Silicon (MPS).

This is the MPS counterpart of the module-level checks in ``verify_prelinear.py``:
it moves each
module to ``mps``, runs a forward, backpropagates a scalar loss, synchronises,
and checks that the parameters received finite gradients. It does not need the
dataset or mmcv.

Run on the Mac::

    python tools/check_mps_modules.py
    PYTORCH_ENABLE_MPS_FALLBACK=1 python tools/check_mps_modules.py

If a module hard-fails, the op that is missing from MPS is named by the traceback.
With ``PYTORCH_ENABLE_MPS_FALLBACK=1`` it will usually pass but may be slower;
the edge config is designed to avoid the known gaps (grid_sample backward,
NonZero, cdist, einsum, nan_to_num).
"""

import os

os.environ.setdefault('PYTORCH_ENABLE_MPS_FALLBACK', '1')

import argparse
import sys
import time

import numpy as np
import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from tools.bake_bev_grid import synthetic_rig
from tools.export_edge_onnx import load_edge_modules


def _finite_grads(module):
    bad = []
    for name, p in module.named_parameters():
        if p.grad is not None:
            g = p.grad.detach().float().cpu()
            if not torch.isfinite(g).all():
                bad.append(name)
    return bad


def _run(name, module, args, device, train=True):
    module = module.to(device)
    args = [a.to(device) if torch.is_tensor(a) else a for a in args]
    module.train() if train else module.eval()
    t0 = time.time()
    out = module(*args)
    if isinstance(out, tuple):
        out = sum(o.float().mean() for o in out if torch.is_tensor(o))
    else:
        out = out.float().pow(2).mean()
    out.backward()
    if device.type == 'mps':
        torch.mps.synchronize()
    dt = time.time() - t0
    bad = _finite_grads(module)
    for i, a in enumerate(args):
        if torch.is_tensor(a) and a.requires_grad:
            if a.grad is None or not torch.isfinite(a.grad.float().cpu()).all():
                bad.append('input[%d]' % i)
    ok = not bad
    print('[%s] %-32s %.1f ms  bad_grads=%s'
          % ('PASS' if ok else 'FAIL', name, dt * 1000, bad))
    return ok


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', default=None,
                        help="'mps' or 'cpu'; default is mps when available, "
                             'otherwise the script skips. --device cpu is a '
                             'useful dry run on a Linux/CPU machine.')
    args = parser.parse_args()

    if args.device:
        device = torch.device(args.device)
    elif (getattr(torch.backends, 'mps', None) is not None
          and torch.backends.mps.is_available()):
        device = torch.device('mps')
    else:
        print('[skip] MPS is not available on this machine '
              '(pass --device cpu for a dry run)')
        return 0
    if device.type == 'mps' and not torch.backends.mps.is_available():
        print('[skip] MPS is not available on this machine')
        return 0
    mods = load_edge_modules()
    print('torch %s, device %s\n' % (torch.__version__, device))

    results = []
    torch.manual_seed(0)

    # PreLinearNorm channel mode: training statistics, then static eval.
    qn = mods.pre_linear_norm.PreLinearNorm(64)
    results.append(_run('prelinear_norm/train', qn, [torch.randn(4, 16, 64)], device))
    qn.eval()
    with torch.no_grad():
        qn(torch.randn(8, 16, 64))
    qn.eval()
    for m in qn.modules():
        if isinstance(m, mods.pre_linear_norm.PreLinearNorm):
            m.fuse()
    results.append(_run('prelinear_norm/eval-static', qn,
                        [torch.randn(4, 16, 64).requires_grad_(True)],
                        device, train=False))

    # ConstantSimpleBEV with native GridSample.
    lidar2img, names, camera_hw = synthetic_rig((320, 320))
    bake = mods.bev_grid.build_constant_grid(
        pc_range=(-51.2, -25.6, -2.3, 51.2, 25.6, 1.7),
        bev_h=24, bev_w=48, num_z=2, lidar2img=lidar2img,
        input_size=(320, 320), stride=4, cam_names=names,
        camera_hw=camera_hw)
    bev = mods.constant_bev.ConstantSimpleBEV(
        in_channels=8, out_channels=8, num_z=2, bev_h=24, bev_w=48,
        mid_channels=8, num_cams=7, input_size=(320, 320), stride=4,
        cam_names=names)
    grid_t = torch.from_numpy(bake['grid'].astype(np.float32)).to(device)

    class _BevWrap(nn.Module):
        def __init__(self, m, g):
            super().__init__()
            self.m = m
            self.g = g

        def forward(self, feat):
            return self.m(feat, grid=self.g)

    results.append(_run('constant_bev/grid_sample', _BevWrap(bev, grid_t),
                        [torch.randn(1, 7, 8, 80, 80)], device))

    # The decoder layer the hardware config builds: 12-anchor GridSample +
    # low-rank linear attention + per-channel PreLinearNorm (rank 4 here).
    layer = mods.pre_linear_norm.PreLinearNormDecoderLayer(
        embed_dims=32, low_rank=4, num_anchor=12, ffn_channels=64,
        dropout=0.0)
    results.append(_run(
        'decoder_layer/grid_sample', layer,
        [torch.randn(16, 1, 32), torch.randn(1, 32, 10, 20),
         torch.rand(1, 16, 12, 2)], device))

    # Topology head (bilinear + gate).
    head = mods.gated_relationship_head.BilinearContinuousGatedRelationshipHead(
        in_channels_o1=32, in_channels_o2=32, rank=8, dist_cutoff=8.0)
    results.append(_run(
        'topology/bilinear-gate', head,
        [torch.randn(1, 8, 32), torch.randn(1, 8, 32),
         torch.rand(1, 8, 2, 3) * 80 - 40, torch.rand(1, 8, 2, 3) * 80 - 40],
        device))

    # Bounded residual coordinate update (a function -> wrap it as a module).
    class _Residual(nn.Module):
        def forward(self, ref, delta):
            return mods.residual_update.lane_coord_update(
                ref, delta)

    ref = torch.rand(2, 5, 10, 3).requires_grad_(True)
    delta = torch.randn(2, 5, 10, 3).requires_grad_(True)
    results.append(_run(
        'residual/bounded', _Residual(), [ref, delta], device))

    # The two ops replaced for MPS: manual pairwise L1 and matmul mask head.
    x = torch.randn(200, 90, requires_grad=True, device=device)
    y = torch.randn(40, 90, device=device)
    l1 = (x[:, None, :] - y[None, :, :]).abs().sum(-1)
    l1.float().pow(2).mean().backward()
    ok_l1 = torch.isfinite(x.grad).all().item()
    print('[%s] %-32s pairwise L1 (replaces cdist)' %
          ('PASS' if ok_l1 else 'FAIL', 'mps/pairwise-l1'))
    results.append(ok_l1)

    m = torch.randn(2, 5, 8, requires_grad=True, device=device)
    f = torch.randn(2, 8, 4, 6, device=device)
    out = torch.matmul(m, f.flatten(2)).view(2, 5, 4, 6)
    out.float().pow(2).mean().backward()
    ok_mm = torch.isfinite(m.grad).all().item()
    print('[%s] %-32s matmul mask (replaces einsum)' %
          ('PASS' if ok_mm else 'FAIL', 'mps/matmul-mask'))
    results.append(ok_mm)

    print('\n%d/%d passed' % (sum(results), len(results)))
    return 0 if all(results) else 1


if __name__ == '__main__':
    sys.exit(main())
