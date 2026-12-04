#---------------------------------------------------------------------------------------#
# LaneSegNet: Map Learning with Lane Segment Perception for Autonomous Driving          #
# Source code: https://github.com/OpenDriveLab/LaneSegNet                               #
# Copyright (c) OpenDriveLab. All rights reserved.                                      #
#---------------------------------------------------------------------------------------#
"""Per-sample SimpleBEV view transformer using native ``F.grid_sample``.

The loader/exporter builds the 3D -> 2D lookup table per sample and passes it
as ``bev_grid``; the model does not hold a global static grid. Runtime keeps one
2D GridSample over all cameras and height layers, then fuses cameras with the
configured sum/max mode. There is no gather/baked alternative and no temporal
state in this module.
"""

import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import fuse_conv_bn_eval

from .bev_grid import load_grid

try:  # mmcv is optional so the standalone verification tools can import this.
    from ...utils.builder import BEV_CONSTRUCTOR
except Exception:  # pragma: no cover
    BEV_CONSTRUCTOR = None


def _register(name):
    """Register a class only when mmcv's registry exists."""
    def _deco(cls):
        # 独立探针环境没有 mmcv：跳过注册，类仍可直接 import。
        if BEV_CONSTRUCTOR is not None:
            try:
                BEV_CONSTRUCTOR.register_module(name=name)(cls)
            except KeyError:
                pass  # 重复 import 时注册表已存在，忽略。
        return cls

    return _deco


def _conv_bn_relu(in_ch, out_ch, kernel_size=1):
    return nn.Sequential(
        # 1x1 卷积：不改变 H/W，只做通道变换。
        nn.Conv2d(in_ch, out_ch, kernel_size,
                  padding=kernel_size // 2, bias=False),
        # BN 的 running stats 在 eval 下是常量，可以折成 Conv bias。
        nn.BatchNorm2d(out_ch),
        # ReLU 是 NPU 原生逐元素算子。
        nn.ReLU(inplace=True),
    )

def _fuse_conv_bn_relu(seq):
    """Fold Conv+BN+ReLU into Conv+ReLU for the fixed module shape."""
    if (len(seq) == 3 and isinstance(seq[0], nn.Conv2d)
            and isinstance(seq[1], nn.BatchNorm2d)):
        return nn.Sequential(fuse_conv_bn_eval(seq[0], seq[1]), seq[2])
    return seq


class ConstantSimpleBEV(nn.Module):
    """Sample a per-sample 3D->2D LUT with the hardware bilinear unit."""

    def __init__(self,
                 in_channels=128,
                 out_channels=128,
                 num_z=2,
                 bev_h=100,
                 bev_w=200,
                 mid_channels=64,
                 num_cams=7,
                 input_size=None,
                 stride=0,
                 cam_names=None,
                 fusion_mode='sum'):
        super().__init__()
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.num_z = int(num_z)
        self.bev_h = int(bev_h)
        self.bev_w = int(bev_w)
        self.mid_channels = int(mid_channels)
        self.num_cams = int(num_cams)
        # The LUT is supplied by the loader/export path; no global grid_path
        # buffer is registered. Keeping the expected geometry here only powers
        # the shape guard and diagnostics.
        self.expected_input_size = tuple(int(v) for v in (input_size or ()))
        self.grid_stride = int(stride or 0)
        self.cam_names = [str(v) for v in (cam_names or [])]
        if fusion_mode not in ('sum', 'max', 'masked_mean'):
            raise ValueError('fusion_mode must be sum/max/masked_mean')
        self.fusion_mode = fusion_mode
        self.masked_mean_eps = 1e-4

        # 采样前先降通道：7 个相机 × 4-tap 插值的特征宽度从 128 降到 64。
        self.trans_net = _conv_bn_relu(self.in_channels, self.mid_channels, 1)
        # 高度层折进通道后，用 1x1 Conv 把 C*num_z 压回 out_channels。
        self.height_reduction = _conv_bn_relu(
            self.mid_channels * self.num_z, self.out_channels, 1)
        # 可选的 3x3 空间增强；1x1 只做通道折叠，3x3 补 BEV 邻域上下文。
        self.post_conv = _conv_bn_relu(
            self.out_channels, self.out_channels, 3)

    def init_weights(self):
        """给三个 Conv 做 Xavier 初始化。"""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0.0)

    @torch.no_grad()
    def deploy_fuse(self):
        """Fold Conv+BN in the two channel reductions and the 3x3 enhancer."""
        self.eval()
        self.trans_net = _fuse_conv_bn_relu(self.trans_net)
        self.height_reduction = _fuse_conv_bn_relu(self.height_reduction)
        self.post_conv = _fuse_conv_bn_relu(self.post_conv)
        return self

    def _check_feature_shape(self, feat_hw):
        """确认 FPN 输入分辨率与烘焙 LUT 时的 stride 一致。"""
        if not self.grid_stride:
            # 老掉牙的 grid 没有 metadata，跳过检查。
            return
        # 例如 256x704 / stride8 -> 32x88 特征图。
        want_h = self.expected_input_size[0] // self.grid_stride
        want_w = self.expected_input_size[1] // self.grid_stride
        if tuple(feat_hw) != (want_h, want_w):
            raise RuntimeError(
                'feature map is %r but the baked grid was built for %r '
                '(input_size=%r, stride=%d); provide a matching bev_grid'
                % (tuple(feat_hw), (want_h, want_w),
                   self.expected_input_size, self.grid_stride))

    def forward(self, img_feats, grid=None):
        # 训练/测试通常是 5D (B,N,C,H,W)；4D 是部署导出的 (N,C,H,W)。
        # grid 必须由 loader 或导出器逐样本提供；没有全局静态 LUT。

        if img_feats.dim() == 5:
            # 所有相机摊平成 batch * cameras，后面用 feats[i::n] 取单相机。
            b, n, c, _, _ = [int(v) for v in img_feats.shape]
            feats = img_feats.reshape(b * n, c,
                                      img_feats.shape[-2], img_feats.shape[-1])
        elif img_feats.dim() == 4:
            feats = img_feats
            n = self.num_cams
            b = int(feats.shape[0] // n)
            if feats.shape[0] % n:
                raise ValueError('batch %d is not divisible by cameras %d'
                                 % (feats.shape[0], n))
        else:
            raise ValueError('img_feats must be 4-D or 5-D')

        # 先降通道，再对 7 个相机分别采样，避免在 256 通道上做 7 次插值。
        feats = self.trans_net(feats)
        self._check_feature_shape(feats.shape[-2:])

        if grid is None:
            raise ValueError(
                'bev_grid is required: the data loader or export caller must '
                'provide the per-sample LUT')
        grid = grid.to(device=feats.device, dtype=feats.dtype)

        # The reference SimpleBEV flattens all cameras and height layers into
        # one 2-D grid, then calls grid_sample once. For B=1 the grid is
        # (N,P,W,2) and the feature is (N,C,H,W); for B>1 the per-sample grid
        # is flattened to (B*N,P,W,2) but reduction stays per sample.
        if grid.dim() == 5:
            if b == 1:
                grid = grid[0]
            else:
                last = int(grid.shape[-1])
                if last != 2:
                    raise ValueError('grid last dim must be 2, got %d' % last)
                grid = grid.reshape(b * n, grid.shape[2], grid.shape[3], last)
        if grid.dim() != 4 or int(grid.shape[0]) != b * n:
            raise ValueError('grid must be (N,P,W,2) or (B*N,P,W,2), got %r'
                             % (tuple(grid.shape),))
        p, w = int(grid.shape[1]), int(grid.shape[2])
        if p != self.num_z * self.bev_h or w != self.bev_w:
            raise ValueError(
                'bev_grid spatial shape %r does not match num_z*bev_h x bev_w '
                '= %r' % ((p, w), (self.num_z * self.bev_h, self.bev_w)))
        sampled = F.grid_sample(feats, grid, mode='bilinear',
                                padding_mode='zeros', align_corners=False)
        # sampled: (B*N,C,P,W). Reduce only the camera axis, never a 5-D
        # batch/camera view, so every intermediate tensor stays rank<=4.
        valid = None
        if self.fusion_mode == 'masked_mean':
            # align_corners=False: the feature-centre valid interval is
            # [-1 + 1/W, 1 - 1/W], not the whole (-1, 1).
            feat_h = int(feats.shape[-2])
            feat_w = int(feats.shape[-1])
            valid = ((grid[..., 0] >= -1.0 + 1.0 / feat_w)
                     & (grid[..., 0] <= 1.0 - 1.0 / feat_w)
                     & (grid[..., 1] >= -1.0 + 1.0 / feat_h)
                     & (grid[..., 1] <= 1.0 - 1.0 / feat_h))

        def _reduce_cams(x, mask=None):
            if self.fusion_mode == 'max':
                return x.max(dim=0).values.unsqueeze(0)
            if self.fusion_mode == 'sum':
                # FP16-safe cap; K=7 can overflow if a camera activation is
                # already near 1e4.  Default max mode does not take this path.
                return torch.clamp(x.sum(dim=0, keepdim=True), max=65504.0)
            # masked_mean: numerator and denominator use the same mask.
            x = x * mask.unsqueeze(1)
            denom = mask.sum(dim=0, keepdim=True) + self.masked_mean_eps
            return x.sum(dim=0, keepdim=True) / denom

        if b == 1:
            if self.fusion_mode == 'masked_mean':
                mask = valid.to(sampled.dtype)
                acc = _reduce_cams(sampled, mask)
            else:
                acc = _reduce_cams(sampled)
        else:
            outs = []
            for j in range(b):
                sl = slice(j * n, (j + 1) * n)
                if self.fusion_mode == 'masked_mean':
                    mask = valid[sl].to(sampled.dtype)
                    outs.append(_reduce_cams(sampled[sl], mask))
                else:
                    outs.append(_reduce_cams(sampled[sl]))
            acc = torch.cat(outs, dim=0)

        # GridSample 输出 (B,C,Nz*Bh,Bw)，一次 Split 按高度层切开再 concat。
        acc = acc.reshape(b, self.mid_channels,
                          self.num_z * self.bev_h, self.bev_w)
        z_feats = torch.split(acc, self.bev_h, dim=2)
        folded = torch.cat(z_feats, dim=1)
        bev = self.height_reduction(folded)
        return self.post_conv(bev)


@_register('SimpleBEVConstructer')
class SimpleBEVConstructer(nn.Module):
    """Image features -> ``(B, bev_h*bev_w, embed_dims)`` with a per-sample LUT."""

    def __init__(self,
                 in_channels=256,
                 embed_dims=256,
                 mid_channels=64,
                 num_z=2,
                 bev_h=100,
                 bev_w=200,
                 num_cams=7,
                 input_size=None,
                 stride=0,
                 cam_names=None,
                 fusion_mode='max',
                 **kwargs):
        super().__init__()
        self.embed_dims = int(embed_dims)
        self.bev_h = int(bev_h)
        self.bev_w = int(bev_w)
        self.num_cams = int(num_cams)
        self.fp16_enabled = False
        self.cam_names = [str(v) for v in (cam_names or [])]
        # 真正的 LUT 采样与高度折叠在 ConstantSimpleBEV 内完成。
        self.simple_bev = ConstantSimpleBEV(
            in_channels=in_channels,
            out_channels=embed_dims,
            num_z=num_z,
            bev_h=bev_h,
            bev_w=bev_w,
            mid_channels=mid_channels,
            num_cams=num_cams,
            input_size=input_size,
            stride=stride,
            cam_names=cam_names,
            fusion_mode=fusion_mode)

    def init_weights(self):
        # 初始化 view transform 的三个 Conv。
        self.simple_bev.init_weights()

    @torch.no_grad()
    def deploy_fuse(self):
        self.eval()
        self.simple_bev.deploy_fuse()
        return self

    def _check_camera_order(self, img_metas):
        """Fail if real image paths are in a different order than the LUT.

        The synthetic smoke sample uses ``/tmp/camN.jpg`` and is intentionally
        skipped; real OpenLane-V2 paths contain the ``ring_*`` directory name,
        so a swapped camera list is caught before it silently samples the wrong
        view.
        """
        expected = list(self.simple_bev.cam_names)
        if not expected or img_metas is None:
            return
        for meta in img_metas:
            if not isinstance(meta, dict):
                continue
            files = meta.get('filename')
            if files is None:
                continue
            actual = [os.path.basename(os.path.dirname(str(f))) for f in files]
            matched = sum(1 for n in actual if n in expected)
            if matched == 0:
                continue  # synthetic/local probe path, no camera dirs
            if actual != expected:
                raise RuntimeError(
                    'camera order %r does not match baked LUT order %r; '
                    're-bake or fix the dataset order' % (actual, expected))

    def forward(self, mlvl_feats, img_metas=None, prev_bev=None,
                bev_grid=None, **kwargs):
        # 当前 neck 只输出一个 stride-8 level；img_metas/prev_bev 仅为接口兼容。
        feat = mlvl_feats[0]
        if feat.dim() == 5 and feat.shape[1] != self.num_cams:
            raise ValueError('expected %d cameras, got %d'
                             % (self.num_cams, feat.shape[1]))
        if feat.dim() == 4 and feat.shape[0] != self.num_cams:
            raise ValueError('4-D feature needs N=%d, got %r'
                             % (self.num_cams, tuple(feat.shape)))
        self._check_camera_order(img_metas)

        # Dataset loader may provide one grid per sample. mmcv collate can
        # keep a batch of one as a list, so normalize list/DataContainer
        # before the rank check.
        if (bev_grid is not None and not torch.is_tensor(bev_grid)
                and hasattr(bev_grid, 'data')):
            bev_grid = bev_grid.data
        if isinstance(bev_grid, (list, tuple)):
            # collate may produce [[grid]] for a batch of one.
            while isinstance(bev_grid, (list, tuple)) and len(bev_grid) == 1:
                bev_grid = bev_grid[0]
            if isinstance(bev_grid, (list, tuple)):
                bev_grid = torch.stack(list(bev_grid), dim=0)

        # Per-sample grid after collate is (B,N,P,W,2). B=1 export/training
        # squeezes it; B>1 loops per sample to keep every sub-call at rank<=4.
        if bev_grid is not None and bev_grid.dim() == 5:
            b = int(feat.shape[0]) if feat.dim() == 5 else int(
                feat.shape[0] // self.num_cams)
            if int(bev_grid.shape[0]) != b:
                raise ValueError('bev_grid batch %d != feature batch %d'
                                 % (int(bev_grid.shape[0]), b))
            if b == 1:
                bev_grid = bev_grid[0]
            else:
                outs = []
                for j in range(b):
                    sub = feat[j:j + 1] if feat.dim() == 5 else feat[
                        j * self.num_cams:(j + 1) * self.num_cams]
                    sub_grid = bev_grid[j]
                    sub_bev = self.simple_bev(sub, grid=sub_grid)
                    outs.append(sub_bev)
                bev = torch.cat(outs, dim=0)
                b = int(bev.shape[0])
                return bev.reshape(b, self.embed_dims,
                                   self.bev_h * self.bev_w).transpose(1, 2)

        if bev_grid is None:
            raise ValueError(
                'bev_grid is required: build it in the data loader or pass it '
                'from the exporter')
        bev = self.simple_bev(feat, grid=bev_grid)
        b = int(bev.shape[0])
        return bev.reshape(b, self.embed_dims,
                           self.bev_h * self.bev_w).transpose(1, 2)
