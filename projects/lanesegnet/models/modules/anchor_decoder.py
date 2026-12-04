#---------------------------------------------------------------------------------------#
# LaneSegNet: Map Learning with Lane Segment Perception for Autonomous Driving          #
# Source code: https://github.com/OpenDriveLab/LaneSegNet                               #
# Copyright (c) OpenDriveLab. All rights reserved.                                      #
#---------------------------------------------------------------------------------------#
"""Anchor-guided edge decoder: 12 physical anchors + low-rank linear attention.

This is the single decoder path used by the current hardware config:

* cross attention reads 12 physical keypoints (4 centreline, 4 left, 4 right)
  from the BEV feature map with native ``F.grid_sample``;
* self attention is low-rank linear attention (``q=ReLU``, ``k=ReLU+1``; the
  baseline config uses rank 32);
* every layer refines the eight lane points with the bounded coordinate update
  ``clamp(x + alpha*tanh(delta), margin, 1-margin)``.

The upstream softmax/deformable decoder and the ``inverse_sigmoid`` /
differentiable-anchor variants are intentionally absent.
"""

import copy

import torch
import torch.nn as nn

from .pre_linear_norm import PreLinearNormDecoderLayer
from .residual_update import lane_coord_update

try:  # mmcv optional: the verification tools import this module with plain torch.
    from mmcv.cnn.bricks.registry import TRANSFORMER_LAYER_SEQUENCE
    from mmcv.cnn.bricks.transformer import TransformerLayerSequence
except Exception:  # pragma: no cover
    TRANSFORMER_LAYER_SEQUENCE = None

    class TransformerLayerSequence(nn.Module):
        """Minimal stand-in for mmcv's sequence module (torch-only probes).

        It only has to own ``.layers`` and ``.num_layers``: the decoder below
        reads both, and nothing in the edge path calls the mmcv base methods.
        """

        def __init__(self, transformerlayers=None, num_layers=None, **kwargs):
            super().__init__()
            if isinstance(transformerlayers, dict):
                transformerlayers = [
                    copy.deepcopy(transformerlayers) for _ in range(num_layers)]
            self.num_layers = len(transformerlayers)
            # ``_LAYER_TYPES`` is defined below, but this code runs at call
            # time, after the module has finished importing.
            self.layers = nn.ModuleList([
                _fallback_build_layer(cfg) for cfg in transformerlayers])


_LAYER_TYPES = {'PreLinearNormDecoderLayer': PreLinearNormDecoderLayer}


def _register_decoder(cls):
    """有 mmcv 时注册到 TRANSFORMER_LAYER_SEQUENCE；无 mmcv 时直接返回类。"""
    if TRANSFORMER_LAYER_SEQUENCE is not None:
        try:
            TRANSFORMER_LAYER_SEQUENCE.register_module()(cls)
        except KeyError:
            pass  # 重复 import 时注册表已有同名项。
    return cls


def _fallback_build_layer(cfg):
    """无 mmcv 的导出环境里，用很小的本地表构造唯一层类型。"""
    cfg = dict(cfg)          # 不改调用方传入的 config
    name = cfg.pop('type')   # type 只用于查表
    if name in _LAYER_TYPES:
        return _LAYER_TYPES[name](**cfg)
    raise KeyError('cannot build decoder layer %r without mmcv' % (name,))


@_register_decoder
class NPULaneDecoder(TransformerLayerSequence):
    """Sparse decoder with native GridSample anchors and bounded refinement."""

    def __init__(self,
                 pc_range=(-51.2, -25.6, -2.3, 51.2, 25.6, 1.7),
                 sample_idx=(0, 2, 4, 6),
                 pts_dim=3,
                 init_anchor_offset=1.75,
                 num_layers=2,
                 embed_dims=256,
                 low_rank_dim=32,
                 max_delta=0.2,
                 residual_margin=1e-3,
                 bev_h=None,
                 bev_w=None,
                 align_corners=False,
                 **kwargs):
        self.fp16_enabled = False
        self.pc_range = list(pc_range)       # BEV 度量范围，用于 offset 归一化
        self.sample_idx = list(sample_idx)   # 取哪些中心线点作为锚点
        self.pts_dim = int(pts_dim)          # (x,y,z) 的 3
        self.init_anchor_offset = float(init_anchor_offset)  # 第 0 层半车宽
        self.residual_alpha = float(max_delta)               # 每层最大位移
        self.residual_margin = float(residual_margin)        # 边界保留梯度
        self.embed_dims = int(embed_dims)
        self.bev_h = int(bev_h) if bev_h else 0
        self.bev_w = int(bev_w) if bev_w else 0
        self.align_corners = bool(align_corners)
        # 训练/普通 test 需要逐层堆叠；导出时只返回最后一层，避免 rank-5。
        self.deploy_flat = False

        # 当前配置必须是等间隔 sample_idx（[0,2,4,6]），才能用静态 Slice。
        if len(self.sample_idx) < 2:
            raise ValueError('sample_idx needs at least two points')
        step = self.sample_idx[1] - self.sample_idx[0]
        if step <= 0 or any(b - a != step
                            for a, b in zip(self.sample_idx,
                                            self.sample_idx[1:])):
            raise ValueError('the current decoder requires a uniform sample_idx')
        self._sample_end = self.sample_idx[-1] + 1
        self._sample_step = step

        # 每层结构完全一致；用 deepcopy 避免共享参数。
        layer = dict(
            type='PreLinearNormDecoderLayer',
            embed_dims=self.embed_dims,
            num_anchor=3 * len(self.sample_idx),
            low_rank=low_rank_dim,
            ffn_channels=2 * self.embed_dims,
            dropout=0.0,
            bev_h=self.bev_h or None,
            bev_w=self.bev_w or None,
            align_corners=self.align_corners)
        layers = [copy.deepcopy(layer) for _ in range(int(num_layers))]
        super().__init__(transformerlayers=layers, num_layers=num_layers,
                         **kwargs)

        # BEV 三个轴的米制跨度：offset(m) / span 变成归一化坐标。
        # pc_range 是常量，提前取倒数；offset 归一化只用 Mul，不在图中放 Div。
        self.register_buffer(
            'pc_span_inv',
            1.0 / torch.tensor([self.pc_range[3] - self.pc_range[0],
                                self.pc_range[4] - self.pc_range[1],
                                self.pc_range[5] - self.pc_range[2]],
                               dtype=torch.float32),
            persistent=False)
        # 第 0 层还没有预测宽度：用 [0, dy, 0] 作为左右边界的固定偏移。
        dy = self.init_anchor_offset / (self.pc_range[4] - self.pc_range[1])
        self.register_buffer(
            'lane_offset_norm',
            torch.tensor([0.0, dy, 0.0], dtype=torch.float32),
            persistent=False)

    def build_anchors(self, centre_norm, offset_norm=None):
        """把中心线 + 半宽转成 12 个 2D 采样点（中心/左/右各 4 个）。

        centre_norm: (B,Q,num_points,3) 归一化坐标；offset_norm 同形状。
        返回 (B,Q,12,2)，只保留 BEV 平面 (x,y) 供 GridSample 使用。
        """
        start = 0
        end = self._sample_end
        step = self._sample_step
        # 等间隔 Slice，比 Gather(axis=2) 更适合静态图。
        centre = centre_norm[:, :, start:end:step, :]
        if offset_norm is None:
            # 第 0 层：用固定半宽先构造左右边界。
            offset = self.lane_offset_norm.to(centre.dtype)
        else:
            # 第 1 层起：使用上一层回归出的实际半宽。
            offset = offset_norm[:, :, start:end:step, :]
        left = centre + offset
        right = centre - offset
        # 顺序固定为 centre(4) + left(4) + right(4)，nn 层按这个顺序读特征。
        return torch.cat([centre, left, right], dim=2)[..., :2]

    @staticmethod
    def _to_bev(value, spatial_shapes):
        """(HW,B,C) BEV token -> (B,C,H,W) 特征图，供 GridSample 读取。"""
        h, w = int(spatial_shapes[0][0]), int(spatial_shapes[0][1])
        num_value, b, c = value.shape
        if num_value != h * w:
            raise ValueError('BEV tokens %d do not match %dx%d'
                             % (num_value, h, w))
        return value.permute(1, 2, 0).reshape(b, c, h, w)

    def forward(self,
                query,
                *args,
                reference_points=None,
                reg_branches=None,
                key_padding_mask=None,
                value=None,
                spatial_shapes=None,
                query_pos=None,
                **kwargs):
        if value is None or spatial_shapes is None:
            raise ValueError('decoder needs `value` and `spatial_shapes`')
        if reference_points.shape[-1] != self.pts_dim:
            raise ValueError('reference_points must end in pts_dim=%d'
                             % self.pts_dim)
        bev_feats = self._to_bev(value, spatial_shapes)

        output = query
        intermediate = []                # 每层 query 状态，最后 stack 给 head
        intermediate_reference_points = []
        # 第 0 层没有上一层预测：使用固定初始半宽构造 12 个锚点。
        anchors = self.build_anchors(reference_points, None)

        # 从回归头最后一层 Linear 的 out_features 反推中心线点数，避免 -1 reshape。
        num_pts = None
        if reg_branches is not None:
            reg0 = reg_branches[0]
            if isinstance(reg0, nn.ModuleList):
                reg0 = reg0[0]
            while isinstance(reg0, nn.Sequential):
                reg0 = reg0[-1]
            num_pts = int(reg0.out_features) // self.pts_dim

        for lid, layer in enumerate(self.layers):
            # 每层：用 12 个锚点从 BEV 采样 + 线性自注意力 + FFN。
            output = layer(output, bev_feats, anchors, query_pos=query_pos)
            output = output.permute(1, 0, 2)  # (Q,B,C) -> (B,Q,C)

            if reg_branches is not None:
                # 中心线回归：输出的是 bounded residual 的 delta。
                tmp = reg_branches[0][lid](output)
                bs, num_query, _ = tmp.shape
                tmp = tmp.view(bs, num_query, num_pts, self.pts_dim)
                # 归一化空间内 bounded 更新：clamp(x + alpha*tanh(delta))。
                tmp = lane_coord_update(
                    reference_points, tmp,
                    alpha=self.residual_alpha,
                    margin=self.residual_margin)
                reference_points = tmp.detach()  # 下一层锚点不回传梯度

                # 偏移头只用于重建下一层锚点；最后一层没有 next layer，
                # 不必计算 offset（head 会用自己的 reg_branches_offset[-1]）。
                if lid + 1 < len(self.layers):
                    offset = reg_branches[1][lid](output)
                    offset = offset.view(bs, num_query, num_pts, self.pts_dim)
                    offset_norm = offset * self.pc_span_inv.to(offset.dtype)
                    anchors = self.build_anchors(tmp.detach(),
                                                 offset_norm.detach())

            # 保存每层 (B,Q,C)，LaneSegHead 取最后一层并做回归监督。
            output = output.permute(1, 0, 2)
            intermediate.append(output)
            intermediate_reference_points.append(reference_points)

        # 导出/部署：只返回最后一层，状态 3D、参考点 4D，整图 rank<=4。
        if self.deploy_flat:
            return intermediate[-1], intermediate_reference_points[-1]
        # 普通训练/test：保持上游 (L,B,Q,C)/(L,B,Q,P,D) 堆叠契约。
        return (torch.stack(intermediate),
                torch.stack(intermediate_reference_points))

    @torch.no_grad()
    def deploy_fuse(self):
        """逐层折叠 PreLinearNorm，导出后不再有运行时 norm。"""
        for layer in self.layers:
            layer.deploy_fuse()
        return self
