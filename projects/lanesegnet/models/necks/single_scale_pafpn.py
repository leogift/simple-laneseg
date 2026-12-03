#---------------------------------------------------------------------------------------#
# LaneSegNet: Map Learning with Lane Segment Perception for Autonomous Driving          #
# Source code: https://github.com/OpenDriveLab/LaneSegNet                               #
# Copyright (c) OpenDriveLab. All rights reserved.                                      #
#---------------------------------------------------------------------------------------#
"""Single-scale PAFPN: collapse three backbone levels to one stride-8 map.

The edge config samples BEV features from a single level. Keeping the FPN's
multi-level outputs alive would leave three feature maps and three possible
sampling paths on the device; this neck fuses them once and returns exactly one
tensor. Every op is ``Conv2d`` / ``Add`` / nearest ``Resize`` -- no dynamic
shape, no ``Concat`` over a data-dependent number of levels.

For a 256x704 input the backbone levels are 32x88 (stride 8), 16x44 (stride 16)
and 8x22 (stride 32). P2/P3 are upsampled to the P1 stride-8 lattice, fused by
addition, then one 3x3 conv produces the single BEV-sampling feature map.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import fuse_conv_bn_eval

try:  # mmcv optional for the standalone probes
    from mmdet.models.builder import NECKS
except Exception:  # pragma: no cover
    NECKS = None


def _register(cls):
    if NECKS is not None:
        try:
            NECKS.register_module()(cls)
        except KeyError:
            pass
    return cls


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


@_register
class SingleScalePAFPN(nn.Module):
    """Three-level PAFPN with a single stride-8 output.

    Args:
        in_channels (sequence[int]): Backbone widths, ordered stride 8, 16, 32.
        out_channels (int): Width of the single output level.
        num_outs (int): Must be 1; accepted so the upstream config shape works.
    """

    def __init__(self, in_channels=(128, 256, 512), out_channel=128,
                 upsample_scale=2):
        super().__init__()
        if len(in_channels) != 3:
            raise ValueError('SingleScalePAFPN expects 3 input levels, got %d'
                             % len(in_channels))

        self.in_channels = list(in_channels)
        self.out_channel = int(out_channel)
        self.upsample_scale = int(upsample_scale)
        if self.upsample_scale < 1:
            raise ValueError('upsample_scale must be positive')

        # 在 stride 8 融合，再由 out_conv 输出唯一的 BEV 采样特征。
        self.conv_s32 = nn.Sequential(*[
            _conv_bn_relu(in_channels[2], in_channels[2], 3),
            _conv_bn_relu(in_channels[2], in_channels[2], 1)
        ])
        self.conv_s16 = nn.Sequential(*[
            _conv_bn_relu(in_channels[2] + in_channels[1], in_channels[1], 3),
            _conv_bn_relu(in_channels[1], in_channels[1], 1)
        ])
        self.conv_s8 = nn.Sequential(*[
            _conv_bn_relu(in_channels[1] + in_channels[0], in_channels[0], 3),
            _conv_bn_relu(in_channels[0], in_channels[0], 1)
        ])

        self.conv_out = _conv_bn_relu(in_channels[0], out_channel, 1)

        self.init_weights()

    def init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0.0)

    def forward(self, inputs):
        if len(inputs) != 3:
            raise ValueError('expected 3 feature maps, got %d' % len(inputs))
        p1, p2, p3 = inputs

        # 三层都对齐到 p1 的 stride-8 格子。
        # 32x88 / 16x44 / 8x22 -> 32x88；全部是静态 Resize。
        x = self.conv_s32(p3)

        x = F.interpolate(x, scale_factor=float(self.upsample_scale),
                          mode='nearest')
        x = torch.cat([x, p2], dim=1)
        x = self.conv_s16(x)

        x = F.interpolate(x, scale_factor=float(self.upsample_scale),
                          mode='nearest')
        x = torch.cat([x, p1], dim=1)
        x = self.conv_s8(x)

        x = self.conv_out(x)
        return [x]
