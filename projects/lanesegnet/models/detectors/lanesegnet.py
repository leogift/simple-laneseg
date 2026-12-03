#---------------------------------------------------------------------------------------#
# LaneSegNet: Map Learning with Lane Segment Perception for Autonomous Driving          #
# Source code: https://github.com/OpenDriveLab/LaneSegNet                               #
# Copyright (c) OpenDriveLab. All rights reserved.                                      #
#---------------------------------------------------------------------------------------#
"""LaneSegNet detector for the single hardware-friendly baseline.

Pipeline::

    images -> img_backbone -> img_neck -> bev_constructor
           -> LaneSegHead (queries -> lane geometry / class / mask)
           -> GatedRelationshipHead (lane-to-lane topology)

Compared with upstream, this fork keeps exactly one execution path: there is
no temporal BEV queue, no 3-D bounding-box head and no traffic-element head.
The dataset still emits a ``(B, queue, N, C, H, W)`` image tensor, so
``forward_train`` keeps the last frame and ignores the rest.
"""

import torch

from mmcv.runner import auto_fp16
from mmdet.models import DETECTORS
from mmdet.models.builder import build_head
from mmdet3d.models.detectors.mvx_two_stage import MVXTwoStageDetector

from ...utils.builder import build_bev_constructor


@DETECTORS.register_module()
class LaneSegNet(MVXTwoStageDetector):
    """Image -> BEV -> lane segments + lane topology."""

    def __init__(self,
                 bev_constructor=None,
                 lane_head=None,
                 lclc_head=None,
                 **kwargs):
        super(LaneSegNet, self).__init__(**kwargs)

        # 常数网格 SimpleBEV：把单尺度图像特征投影成 (B, HW, C) 的 BEV token。
        if bev_constructor is not None:
            self.bev_constructor = build_bev_constructor(bev_constructor)

        # 车道头：分类、中心线/左右边界回归、实例 mask。
        if lane_head is not None:
            lane_head.update(train_cfg=self.train_cfg.lane)
            self.pts_bbox_head = build_head(lane_head)
        else:
            self.pts_bbox_head = None

        # 拓扑头：基于车道特征与预测端点的有向邻接。
        if lclc_head is not None:
            self.lclc_head = build_head(lclc_head)
        else:
            self.lclc_head = None

        self.fp16_enabled = False

    # ------------------------------------------------------------------ features
    def extract_img_feat(self, img, img_metas, len_queue=None):
        """Backbone + neck, returning a list with one ``(B, N, C, H, W)`` map."""
        B = img.size(0)
        if img is None:
            return None

        # 训练样本是 (B, queue, N, C, H, W)。这里只做 backbone 需要的
        # batch 合并，队列维的"取最后一帧"由 forward_train 负责。
        if img.dim() == 5 and img.size(0) == 1:
            # 不要原地 squeeze：调用方会复用同一张量，rank 变化会让下一次
            # 前向把特征 reshape 成 (N,1,C,H,W)。
            img = img.squeeze(0)
        elif img.dim() == 5 and img.size(0) > 1:
            B, N, C, H, W = img.size()
            img = img.reshape(B * N, C, H, W)

        img_feats = self.img_backbone(img)
        if isinstance(img_feats, dict):
            img_feats = list(img_feats.values())

        if self.with_img_neck:
            img_feats = self.img_neck(img_feats)

        # (B*N, C, H, W) -> (B, N, C, H, W)；len_queue 保留给 6D 训练输入。
        img_feats_reshaped = []
        for img_feat in img_feats:
            BN, C, H, W = img_feat.size()
            if len_queue is not None:
                img_feats_reshaped.append(
                    img_feat.view(int(B / len_queue), len_queue,
                                  int(BN / B), C, H, W))
            else:
                img_feats_reshaped.append(img_feat.view(B, int(BN / B), C, H, W))
        return img_feats_reshaped

    @auto_fp16(apply_to=('img'))
    def extract_feat(self, img, img_metas=None, len_queue=None):
        return self.extract_img_feat(img, img_metas, len_queue=len_queue)

    # ------------------------------------------------------------------ forward
    def forward(self, return_loss=True, **kwargs):
        if return_loss:
            return self.forward_train(**kwargs)
        return self.forward_test(**kwargs)

    @auto_fp16(apply_to=('img',))
    def forward_train(self,
                      img=None,
                      img_metas=None,
                      gt_lanes_3d=None,
                      gt_lane_labels_3d=None,
                      gt_lane_adj=None,
                      gt_lane_left_type=None,
                      gt_lane_right_type=None,
                      gt_instance_masks=None,
                      bev_grid=None,
                      **kwargs):
        """Training step.

        ``img`` has shape ``(B, queue, N, C, H, W)``. With the baseline
        ``queue_length=1`` the queue axis is degenerate; it is kept so a future
        multi-frame dataset does not change this signature.
        """
        len_queue = img.size(1)
        img = img[:, -1, ...]                       # 只取当前帧
        img_metas = [each[len_queue - 1] for each in img_metas]

        img_feats = self.extract_feat(img=img, img_metas=img_metas)
        bev_feats = self.bev_constructor(
            img_feats, img_metas, None, bev_grid=bev_grid)

        outs = self.pts_bbox_head(img_feats, bev_feats, img_metas)
        lane_losses, lane_assign_result = self.pts_bbox_head.loss(
            outs, gt_lanes_3d, gt_lane_labels_3d, gt_instance_masks,
            gt_lane_left_type, gt_lane_right_type, img_metas=img_metas)
        losses = {'lane_head.' + k: v for k, v in lane_losses.items()}

        if self.lclc_head is not None:
            # 拓扑头需要预测端点；accepts_lane_pts 是能力标记，
            # 这样检测器不需要按具体头类型分支。
            lclc_kwargs = {}
            if getattr(self.lclc_head, 'accepts_lane_pts', False):
                lclc_kwargs['lane_pts'] = self.lclc_head.endpoints_from_preds(
                    outs['all_lanes_preds'])
            lclc_losses = self.lclc_head.forward_train(
                outs['history_states'], lane_assign_result,
                outs['history_states'], lane_assign_result,
                gt_lane_adj, **lclc_kwargs)
            losses.update({'lclc_head.' + k: v
                           for k, v in lclc_losses.items()})
        return losses

    @torch.no_grad()
    def forward_test(self, img_metas, img=None, bev_grid=None, **kwargs):
        """Inference step; returns a list of per-sample result dicts."""
        if not isinstance(img_metas, list):
            raise TypeError('img_metas must be a list, got %s'
                            % type(img_metas))
        if img is None:
            raise ValueError('img is required for inference')

        lane_results, lsls_results = self.simple_test_pts(
            self.extract_feat(img=img, img_metas=img_metas),
            img_metas, rescale=kwargs.get('rescale', False),
            bev_grid=bev_grid)

        results_list = []
        for lane, lsls in zip(lane_results, lsls_results):
            results_list.append(dict(
                lane_results=lane,
                bbox_results=None,      # 本基线不预测交通要素
                lsls_results=lsls,
                lste_results=None))
        return results_list

    def simple_test_pts(self, x, img_metas, rescale=False,
                        bev_grid=None):
        """Run BEV construction and both heads for one batch."""
        bev_feats = self.bev_constructor(
            x, img_metas, None, bev_grid=bev_grid)
        outs = self.pts_bbox_head(x, bev_feats, img_metas)

        lane_results = self.pts_bbox_head.get_lanes(
            outs, img_metas, rescale=rescale)

        if self.lclc_head is None:
            lsls_results = [None for _ in range(len(img_metas))]
            return lane_results, lsls_results

        lclc_kwargs = {}
        if getattr(self.lclc_head, 'accepts_lane_pts', False):
            lclc_kwargs['lane_pts'] = self.lclc_head.endpoints_from_preds(
                outs['all_lanes_preds'])
        # 每个样本一张 (Q, Q) 概率矩阵；采样后转 numpy 交给评测/可视化。
        lsls_results = self.lclc_head.get_relationship(
            outs['history_states'], outs['history_states'], **lclc_kwargs)
        lsls_results = [r.detach().cpu().numpy() for r in lsls_results]
        return lane_results, lsls_results
