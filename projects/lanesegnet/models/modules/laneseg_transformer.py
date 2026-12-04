#---------------------------------------------------------------------------------------#
# LaneSegNet: Map Learning with Lane Segment Perception for Autonomous Driving          #
# Source code: https://github.com/OpenDriveLab/LaneSegNet                               #
# Copyright (c) OpenDriveLab. All rights reserved.                                      #
#---------------------------------------------------------------------------------------#

"""Thin transformer wrapper: query embedding -> reference points -> decoder.

The upstream `LaneSegNetTransformer` expanded a `(B, Q, pts_dim)` reference point to
`num_points` copies with `repeat`, then `view`-ed it. Both steps trace badly:
`repeat`/`expand` with `-1` becomes `Shape -> Gather -> Div -> Where -> Expand` in ONNX,
and the `view` silently depends on `points_num * pts_dim` being divisible.

Three rewrites here, each for a specific lowering problem:

* the broadcast ``[B,Q,1,D] + [1,1,P,1]`` replaces the per-point repeat; the zero buffer
  is a `persistent=False` buffer so it freezes into an initializer instead of being
  recomputed every call;
* ``bs == 1`` takes an `unsqueeze` path (static batch, the deployment case) while a
  dynamic batch keeps `expand` -- the deployment graph never sees the dynamic form;
* the reference MLP output goes through `sigmoid` *before* broadcasting, so the decoder
  receives normalised coordinates, not logits.

The decoder itself (``NPULaneDecoder``) owns the anchor construction, the
per-layer coordinate refinement and the ``residual_mode`` switch; this class only
adapts tensor layout and dtype between the detector and that decoder.
"""

import torch
import torch.nn as nn
from mmcv.cnn import xavier_init
from mmcv.cnn.bricks.transformer import build_transformer_layer_sequence
from mmcv.runner import auto_fp16
from mmcv.runner.base_module import BaseModule
from mmdet.models.utils.builder import TRANSFORMER

from .temporal_query_manager import TemporalQueryManager


@TRANSFORMER.register_module()
class NPULaneSegTransformer(BaseModule):

    def __init__(self,
                 decoder=None,
                 embed_dims=256,
                 points_num=1,
                 pts_dim=3,
                 temporal=None,
                 **kwargs):
        super(NPULaneSegTransformer, self).__init__(**kwargs)
        self.temporal_manager = None
        if temporal is not None:
            self.temporal_manager = TemporalQueryManager(
                embed_dims=embed_dims,
                points_num=points_num,
                pts_dim=pts_dim,
                **temporal)
        # decoder 由 config 的 NPULaneDecoder 构建。
        self.decoder = build_transformer_layer_sequence(decoder)
        self.embed_dims = embed_dims
        self.points_num = points_num
        self.pts_dim = pts_dim
        self.fp16_enabled = False
        # Static broadcast helper for reference-point expansion. A zero buffer
        # avoids expand(-1, ...), whose ONNX lowering needs Shape /
        # ConstantOfShape / Equal / Where to resolve negative dimensions.
        self.register_buffer(
            'pts_expand_zeros',
            torch.zeros(1, 1, self.points_num, 1), persistent=False)
        self.init_layers()

    def init_layers(self):
        # 从 query_pos 预测初始 3D 参考点，再由 sigmoid 限定到 [0,1]。
        self.reference_points = nn.Linear(self.embed_dims, self.pts_dim)

    def init_weights(self):
        # 所有高维权重 Xavier；reference_points 的 bias 置 0。
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
        xavier_init(self.reference_points, distribution='uniform', bias=0.)


    @auto_fp16(apply_to=('mlvl_feats', 'bev_queries', 'object_query_embed', 'prev_bev', 'bev_pos'))
    def forward(self,
                mlvl_feats,
                bev_embed,
                object_query_embed,
                bev_h,
                bev_w,
                reg_branches=None,
                cls_branches=None,
                **kwargs):

        # 5-D ``(B, N, C, H, W)`` from the detector, or a list of 4-D
        # ``(N, C, H, W)`` feature maps from the rank<=4 deployment export
        # (implicit B=1).
        # 5D 训练特征取 batch；4D 导出特征隐含 B=1。
        feat0 = mlvl_feats[0]
        bs = feat0.size(0) if feat0.dim() == 5 else 1
        # query embedding 的前后两半分别是 query 和 query_pos。
        # 先加 batch 维再 split；避免 split 后对 query/query_pos 各做一次
        # Unsqueeze，导出图少两个仅改 rank 的节点。
        if bs == 1:
            query_pos, query = torch.split(
                object_query_embed.unsqueeze(0), self.embed_dims, dim=-1)
        else:
            qe = object_query_embed.unsqueeze(0).expand(bs, -1, -1)
            query_pos, query = torch.split(
                qe, self.embed_dims, dim=-1)
        # 初始参考点只依赖 query_pos，与 BEV 特征无关。
        reference_points = self.reference_points(query_pos)

        # points_num 个中心线点共享同一个初始 (x,y,z)，后续 decoder 再细化。
        reference_points = reference_points.sigmoid()          # (B, Q, D)
        # broadcast [B,Q,1,D] + [1,1,P,1] -> [B,Q,P,D]; no expand(-1)
        reference_points = (reference_points.unsqueeze(2)
                            + self.pts_expand_zeros.to(reference_points.dtype))

        # Optional 25-current + 15-temporal state merge. The manager uses a
        # multiplicative valid mask, so the same graph works for cold start and
        # hot tracking. Without a state tensor the temporal branch falls back
        # to the static query prior.
        if self.temporal_manager is not None:
            query, query_pos, reference_points, _ = self.temporal_manager(
                query, query_pos, reference_points,
                prev_temp_queries=kwargs.get('prev_temp_queries'),
                prev_temp_refs=kwargs.get('prev_temp_refs'),
                ego_motion_mat=kwargs.get('ego_motion_mat'),
                temporal_valid=kwargs.get('temporal_valid'))

        init_reference_out = reference_points

        # Decoder 使用 mmcv 的 (Q,B,C) 约定，因此统一 permute。
        query = query.permute(1, 0, 2)
        query_pos = query_pos.permute(1, 0, 2)
        bev_embed = bev_embed.permute(1, 0, 2)
        inter_states, inter_references = self.decoder(
            query=query,
            key=None,
            value=bev_embed,
            query_pos=query_pos,
            reference_points=reference_points,
            reg_branches=reg_branches,
            cls_branches=cls_branches,
            # 单 level BEV：shape 与起始索引都是常量。
            spatial_shapes=torch.tensor([[bev_h, bev_w]], device=query.device),
            level_start_index=torch.tensor([0], device=query.device),
            **kwargs)

        inter_references_out = inter_references

        return inter_states, init_reference_out, inter_references_out


