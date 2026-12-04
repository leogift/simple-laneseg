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
                      ego_motion_mat=None,
                      ego_motion_mats=None,
                      gt_queue=None,
                      prev_temp_queries=None,
                      prev_temp_refs=None,
                      temporal_valid=None,
                      **kwargs):
        """Training step.

        ``img`` has shape ``(B, queue, N, C, H, W)``. With the baseline
        ``queue_length=1`` the queue axis is degenerate; it is kept so a future
        multi-frame dataset does not change this signature.
        """
        if img.dim() == 5:
            img = img.unsqueeze(1)                  # (B,1,N,C,H,W)
        len_queue = img.size(1)
        B = img.size(0)

        def _frame_grid(t):
            if bev_grid is None:
                return None
            if bev_grid.dim() == 6:                 # (B,Q,N,P,W,2)
                return bev_grid[:, t]
            if bev_grid.dim() == 5:                 # (Q,N,P,W,2) for B=1
                if bev_grid.shape[0] == B and B != 1:
                    return bev_grid[:, t] if bev_grid.shape[1] == len_queue else bev_grid[t]
                return bev_grid[t]
            return bev_grid                         # (N,P,W,2), queue=1

        def _frame_ego(t):
            if ego_motion_mats is None:
                return ego_motion_mat if t == len_queue - 1 else None
            if ego_motion_mats.dim() == 4:          # (B,Q,4,4)
                return ego_motion_mats[:, t]
            if ego_motion_mats.dim() == 3:          # (Q,4,4)
                return ego_motion_mats[t]
            return ego_motion_mats

        def _frame_gt(t):
            if gt_queue is None:
                return None
            # collate(cpu_only=True) can produce [sample][queue] or [queue].
            if (len(gt_queue) == B and
                    all(isinstance(x, (list, tuple)) for x in gt_queue)):
                frames = [gt_queue[b][t] for b in range(B)]
                keys = frames[0].keys()
                return {k: torch.stack([f[k] for f in frames], 0)
                        for k in keys}
            if B == 1:
                return gt_queue[t]
            raise ValueError('gt_queue must be per-sample for B>1')

        state_q, state_ref = prev_temp_queries, prev_temp_refs
        outs = None
        last_meta = None
        # A DataContainer(cpu_only=True) batch arrives as a nested list.
        if isinstance(gt_queue, list) and len(gt_queue) == 1 and \
                isinstance(gt_queue[0], list):
            gt_queue = gt_queue[0]
        head = self.pts_bbox_head
        mgr = getattr(head.transformer, 'temporal_manager', None)
        s_idx = mgr.num_current if mgr is not None else 25
        e_idx = s_idx + (mgr.num_temporal if mgr is not None else 15)
        frame_losses = {}
        lclc_frame_losses = {}
        prev_assign = None
        n_loss_frames = len(gt_queue) if gt_queue is not None else len_queue

        def _add_loss(dst, src, scale):
            for k, v in src.items():
                if torch.is_tensor(v):
                    dst[k] = dst.get(k, 0.0) + v * scale

        def _assign_map(assign, num_query):
            # get_targets returns a dict of per-image positive indices/GT ids.
            m = torch.full((num_query,), -1.0, device=img.device)
            if assign is None:
                return m
            pos = assign.get('pos_inds') if isinstance(assign, dict) else None
            gt = assign.get('pos_assigned_gt_inds') if isinstance(assign, dict) else None
            if not pos:
                return m
            # Training batch is B=1 for the temporal queue; use the first image.
            pi = pos[0] if isinstance(pos, (list, tuple)) else pos
            gi = gt[0] if isinstance(gt, (list, tuple)) else gt
            if pi.numel() > 0:
                m[pi.long()] = gi.float()
            return m

        for t in range(len_queue):
            img_t = img[:, t, ...]
            meta_t = [each[t] for each in img_metas] if len_queue > 1 else img_metas
            img_feats = self.extract_feat(img=img_t, img_metas=meta_t)
            bev_feats = self.bev_constructor(
                img_feats, meta_t, None, bev_grid=_frame_grid(t))
            valid_t = img_t.new_zeros(B, 1) if t == 0 else img_t.new_ones(B, 1)
            outs = head(
                img_feats, bev_feats, meta_t,
                prev_temp_queries=state_q,
                prev_temp_refs=state_ref,
                ego_motion_mat=_frame_ego(t),
                temporal_valid=valid_t)
            last_meta = meta_t

            if gt_queue is not None and t < len(gt_queue):
                frame_gt = _frame_gt(t)
                if isinstance(frame_gt, list) and len(frame_gt) == 1:
                    frame_gt = frame_gt[0]
                if frame_gt is None:
                    continue
                # Per-frame GT from a single sample still needs the batch axis.
                if B == 1 and isinstance(frame_gt, dict):
                    frame_gt = {
                        k: (v.unsqueeze(0) if torch.is_tensor(v) else v)
                        for k, v in frame_gt.items()}
                # gt_queue is cpu_only on purpose; move each frame's tensors to
                # the image device before the head loss.
                frame_gt = {
                    k: (v.to(img.device) if torch.is_tensor(v) else v)
                    for k, v in frame_gt.items()}
                lane_losses, assign = head.loss(
                    outs,
                    frame_gt.get('gt_lanes_3d'),
                    frame_gt.get('gt_lane_labels_3d'),
                    frame_gt.get('gt_instance_masks'),
                    frame_gt.get('gt_lane_left_type'),
                    frame_gt.get('gt_lane_right_type'),
                    img_metas=meta_t)
                _add_loss(frame_losses, lane_losses, 1.0 / max(n_loss_frames, 1))
                if self.lclc_head is not None:
                    lclc_kwargs = {}
                    if getattr(self.lclc_head, 'accepts_lane_pts', False):
                        lclc_kwargs['lane_pts'] = self.lclc_head.endpoints_from_preds(
                            outs['all_lanes_preds'])
                    lclc_losses = self.lclc_head.forward_train(
                        outs['history_states'], assign,
                        outs['history_states'], assign,
                        frame_gt.get('gt_lane_adj'), **lclc_kwargs)
                    _add_loss(lclc_frame_losses, lclc_losses,
                              1.0 / max(n_loss_frames, 1))
                # Independent temporal-slot matching: each temporal slot is
                # assigned to its nearest GT lane by L1 geometry, independent
                # of the global Hungarian assignment used by the main loss.
                gt_lanes = frame_gt.get('gt_lanes_3d')
                pred_lanes = outs.get('all_lanes_preds')
                if gt_lanes is not None and pred_lanes is not None:
                    if pred_lanes.dim() == 4:
                        pred_lanes = pred_lanes[-1]
                    if gt_lanes.dim() == 3:
                        pred_slots = pred_lanes[:, s_idx:e_idx]
                        gt_slots = gt_lanes
                    else:
                        pred_slots = pred_lanes[:, s_idx:e_idx]
                        gt_slots = gt_lanes
                    match_terms = []
                    for bb in range(pred_slots.shape[0]):
                        p = pred_slots[bb]
                        g = gt_slots[bb]
                        if g.numel() == 0:
                            continue
                        dist = (p[:, None, :] - g[None, :, :]).abs().mean(-1)
                        match_terms.append(dist.min(dim=1).values.mean())
                    if match_terms:
                        frame_losses['loss_temporal_match'] = \
                            frame_losses.get('loss_temporal_match', 0.0) + \
                            torch.stack(match_terms).mean() * 0.01

                # Auxiliary identity consistency for temporal slots. It does
                # not replace the assigner, but penalises a slot switching GT
                # between consecutive frames.
                if prev_assign is not None and B == 1:
                    qnum = outs['history_states'].shape[-2]
                    a_prev = _assign_map(prev_assign, qnum)
                    a_cur = _assign_map(assign, qnum)
                    both = (a_prev[s_idx:e_idx] >= 0) & (a_cur[s_idx:e_idx] >= 0)
                    if both.any():
                        diff = (a_cur[s_idx:e_idx][both] -
                                a_prev[s_idx:e_idx][both])
                        track = (diff * diff).mean() * 1e-3
                        frame_losses['loss_temporal_track'] = \
                            frame_losses.get('loss_temporal_track', 0.0) + track
                prev_assign = assign

            if t + 1 < len_queue:
                hs = outs['history_states']
                refs = outs['history_refs']
                if hs.dim() == 4:                   # (L,B,Q,C)
                    hs = hs[-1]
                if refs.dim() == 5:                 # (L,B,Q,P,D)
                    refs = refs[-1]
                state_q = hs[:, s_idx:e_idx]
                state_ref = refs[:, s_idx:e_idx]

        if gt_queue is None:
            lane_losses, assign = head.loss(
                outs, gt_lanes_3d, gt_lane_labels_3d, gt_instance_masks,
                gt_lane_left_type, gt_lane_right_type, img_metas=last_meta)
            _add_loss(frame_losses, lane_losses, 1.0)
            if self.lclc_head is not None:
                lclc_kwargs = {}
                if getattr(self.lclc_head, 'accepts_lane_pts', False):
                    lclc_kwargs['lane_pts'] = self.lclc_head.endpoints_from_preds(
                        outs['all_lanes_preds'])
                lclc_losses = self.lclc_head.forward_train(
                    outs['history_states'], assign,
                    outs['history_states'], assign,
                    gt_lane_adj, **lclc_kwargs)
                _add_loss(lclc_frame_losses, lclc_losses, 1.0)

        losses = {'lane_head.' + k: v for k, v in frame_losses.items()}
        losses.update({'lclc_head.' + k: v
                       for k, v in lclc_frame_losses.items()})
        return losses

    @torch.no_grad()
    def forward_test(self, img_metas, img=None, bev_grid=None,
                     prev_temp_queries=None, prev_temp_refs=None,
                     ego_motion_mat=None, temporal_valid=None, **kwargs):
        """Inference step; returns a list of per-sample result dicts."""
        if not isinstance(img_metas, list):
            raise TypeError('img_metas must be a list, got %s'
                            % type(img_metas))
        if img is None:
            raise ValueError('img is required for inference')

        lane_results, lsls_results = self.simple_test_pts(
            self.extract_feat(img=img, img_metas=img_metas),
            img_metas, rescale=kwargs.get('rescale', False),
            bev_grid=bev_grid,
            prev_temp_queries=prev_temp_queries,
            prev_temp_refs=prev_temp_refs,
            ego_motion_mat=ego_motion_mat,
            temporal_valid=temporal_valid)

        results_list = []
        for lane, lsls in zip(lane_results, lsls_results):
            results_list.append(dict(
                lane_results=lane,
                bbox_results=None,      # 本基线不预测交通要素
                lsls_results=lsls,
                lste_results=None))
        return results_list

    def simple_test_pts(self, x, img_metas, rescale=False, bev_grid=None,
                        prev_temp_queries=None, prev_temp_refs=None,
                        ego_motion_mat=None, temporal_valid=None):
        """Run BEV construction and both heads for one batch."""
        bev_feats = self.bev_constructor(
            x, img_metas, None, bev_grid=bev_grid)
        outs = self.pts_bbox_head(
            x, bev_feats, img_metas,
            prev_temp_queries=prev_temp_queries,
            prev_temp_refs=prev_temp_refs,
            ego_motion_mat=ego_motion_mat,
            temporal_valid=temporal_valid)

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
