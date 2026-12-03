#---------------------------------------------------------------------------------------#
# LaneSegNet: Map Learning with Lane Segment Perception for Autonomous Driving          #
# Source code: https://github.com/OpenDriveLab/LaneSegNet                               #
# Copyright (c) OpenDriveLab. All rights reserved.                                      #
#---------------------------------------------------------------------------------------#

import torch
import torch.nn.functional as F
from mmdet.core.bbox.match_costs.builder import MATCH_COST


@MATCH_COST.register_module()
class LaneL1Cost(object):
    """Pairwise L1 distance between query vectors and GT lane vectors."""

    def __init__(self, weight=1.):
        self.weight = weight

    def __call__(self, lane_pred, gt_lanes):
        # ``torch.cdist(p=1)`` has no MPS kernel in several torch versions.
        # The broadcast form is the same pairwise L1 and is MPS-safe:
        # (Q, D) x (G, D) -> (Q, G, D) -> (Q, G).
        lane_cost = (lane_pred[:, None, :] - gt_lanes[None, :, :]).abs().sum(-1)
        return lane_cost * self.weight


@MATCH_COST.register_module()
class MpsCrossEntropyLossCost(object):
    """``CrossEntropyLossCost`` without ``torch.einsum``.

    mmdet's implementation builds the (Q, G) cost with two
    ``torch.einsum('nc,mc->nm')`` calls; some MPS torch builds do not
    implement that path. This version uses two 2-D ``torch.matmul`` calls and
    is numerically the same (apart from reduction order).
    """

    def __init__(self, weight=1., use_sigmoid=True):
        assert use_sigmoid, 'use_sigmoid=False is not supported'
        self.weight = weight

    def __call__(self, cls_pred, gt_labels):
        cls_pred = cls_pred.flatten(1).float()
        gt_labels = gt_labels.flatten(1).float()
        n = cls_pred.shape[1]
        pos = F.binary_cross_entropy_with_logits(
            cls_pred, torch.ones_like(cls_pred), reduction='none')
        neg = F.binary_cross_entropy_with_logits(
            cls_pred, torch.zeros_like(cls_pred), reduction='none')
        # (Q, HW) @ (HW, G) -> (Q, G)
        cost = torch.matmul(pos, gt_labels.t()) + \
            torch.matmul(neg, (1 - gt_labels).t())
        return cost / n * self.weight


@MATCH_COST.register_module()
class MpsDiceCost(object):
    """``DiceCost`` without ``torch.einsum`` (MPS-safe)."""

    def __init__(self, weight=1., pred_act=False, eps=1e-3, naive_dice=True):
        self.weight = weight
        self.pred_act = pred_act
        self.eps = eps
        self.naive_dice = naive_dice

    def __call__(self, mask_preds, gt_masks):
        if self.pred_act:
            mask_preds = mask_preds.sigmoid()
        mask_preds = mask_preds.flatten(1)
        gt_masks = gt_masks.flatten(1).float()
        numerator = 2 * torch.matmul(mask_preds, gt_masks.t())
        if self.naive_dice:
            denominator = mask_preds.sum(-1)[:, None] + \
                gt_masks.sum(-1)[None, :]
        else:
            denominator = mask_preds.pow(2).sum(1)[:, None] + \
                gt_masks.pow(2).sum(1)[None, :]
        loss = 1 - (numerator + self.eps) / (denominator + self.eps)
        return loss * self.weight


@MATCH_COST.register_module()
class MpsFocalLossCost(object):
    """``FocalLossCost`` non-binary path using ``gather`` instead of indexing.

    mmdet indexes ``pos_cost[:, gt_labels]``; some MPS builds do not implement
    that advanced-index path. ``torch.gather`` is the same operation and is
    already the primitive used by the BEV sampler.
    """

    def __init__(self, weight=1., alpha=0.25, gamma=2.0, eps=1e-12):
        self.weight = weight
        self.alpha = alpha
        self.gamma = gamma
        self.eps = eps

    def __call__(self, cls_pred, gt_labels):
        cls_pred = cls_pred.sigmoid()
        neg_cost = -(1 - cls_pred + self.eps).log() * (
            1 - self.alpha) * cls_pred.pow(self.gamma)
        pos_cost = -(cls_pred + self.eps).log() * self.alpha * (
            1 - cls_pred).pow(self.gamma)
        idx = gt_labels.long().view(-1)
        # index_select maps to Gather (MPS-friendly); the (Q, G) result is the
        # same as advanced indexing.
        cls_cost = torch.index_select(pos_cost, 1, idx) - \
            torch.index_select(neg_cost, 1, idx)
        return cls_cost * self.weight
