#---------------------------------------------------------------------------------------#
# LaneSegNet: Map Learning with Lane Segment Perception for Autonomous Driving          #
# Source code: https://github.com/OpenDriveLab/LaneSegNet                               #
# Copyright (c) OpenDriveLab. All rights reserved.                                      #
#---------------------------------------------------------------------------------------#
"""Bilinear + continuous-gate lane topology head (replaces ``RelationshipHead``).

The upstream head builds one 256-d vector per *pair* -- ``cat([o1_i, o2_j])`` broadcast
over the whole 200x200 grid -- and runs a 3-layer MLP on it::

    classifier(256) -> 256 -> 256 -> 1,  applied Q^2 = 40 000 times

Measured analytically at ``Q = 200``, ``C = 256``: **5.24 GMAC** for the classifier plus
a ``(B, 200, 200, 256)`` activation (41 MB at fp32) per forward. That is more arithmetic
than the entire view transformer, and it is spent on a matrix whose output is
``200 x 200`` numbers.

This head replaces the pair-wise MLP with a **bilinear form** over two low-rank
projections plus a **pure-arithmetic geometric gate**::

    logits_ij = <tail_i, head_j> / scale
    gate_ij   = clamp(1 - d_ij / cutoff, 0, 1)          d = |end_i - start_j|
    prob_ij   = sigmoid(logits_ij) * gate_ij

Cost of the base bilinear term: ``2 * Q * C * rank + Q^2 * rank`` =
``2*200*256*64 + 40000*64`` = **9.1 MMAC** (575x less), and the largest base
activation is ``(B, 200, 200)`` = 160 KB instead of 41 MB.

The edge head adds two small MLPs:

* shared per-side trunk ``C -> 128`` then two heads: ``128 -> rank`` for the
  bilinear term and ``128 -> pair_rank`` for the pair interaction;
* pair ``pair_rank -> 64 -> 1`` (low-rank interaction on the elementwise
  outer product ``t_i * h_j`` plus per-side linear terms).

At the current ``Q=40``, ``pair_rank=16``, the pair interaction activation is
``(B,40,40,16)`` = 0.10 MB and the pair MLP is about 1.6 MMAC; at ``Q=200`` it is
2.6 MB and about 41 MMAC. The graph is ``MatMul / Add / Mul / ReLU`` with no
``Expand/Where/Equal`` shape materialisation and no sparse index.

About ``NonZero``
-----------------
The brief assumed the upstream head prunes pairs with ``torch.nonzero``. **It does not**
-- ``RelationshipHead.forward`` evaluates all ``Q^2`` pairs. The only ``nonzero`` in the
model's forward path is ``SpatialCrossAttention`` in the BEVFormer view transformer
(``mask_per_img[0].sum(-1).nonzero()``, which then sizes a ``queries_rebatch`` tensor from
``max(len(...))`` -- a genuine dynamic shape), and that module was already replaced by
``SimpleBEVConstructer``. So the static-shape goal was met in the previous step; what
this head buys is arithmetic and bandwidth, and the probes here check the exported graph
for ``NonZero`` explicitly rather than assuming it is gone.

Two consequences of the geometry, worth knowing
-----------------------------------------------
* The gate uses the **squared** distance against a squared cutoff, which needs no
  ``Sqrt``/``ReduceL2`` node at all.
* The gate is a **hard prior at inference**, not a learned term: beyond ``cutoff`` the
  output is exactly ``0.0``. There is no alternative gate/logit mode.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

try:  # mmcv optional: the verification tools import this module with plain torch.
    from mmcv.runner import BaseModule
    from mmdet.models.builder import HEADS, build_loss
except Exception:  # pragma: no cover
    HEADS = None
    build_loss = None

    class BaseModule(nn.Module):
        def __init__(self, init_cfg=None, **kwargs):
            super().__init__()
            self.init_cfg = init_cfg


def _nan_to_num(x):
    """MPS-safe scalar nan/inf guard (see laneseg_head._nan_to_num)."""
    if x.device.type == 'mps':
        x = torch.where(x == x, x, torch.zeros_like(x))
        return torch.clamp(x, -1e4, 1e4)
    return torch.nan_to_num(x)


def _register(name):
    def _deco(cls):
        if HEADS is not None:
            try:
                HEADS.register_module(name=name)(cls)
            except KeyError:
                pass
        return cls

    return _deco


class _FocalLossShim(nn.Module):
    """mmdet ``FocalLoss(use_sigmoid=True)`` for the mmcv-free probes only.

    Implements exactly the branch mmdet takes for this config (sigmoid, alpha, gamma,
    ``avg_factor`` normalisation, ``reduction='mean'``) so ``loss()`` can be exercised
    without the mm-series stack. It is never used when mmcv is importable: the real
    ``build_loss`` object wins, and that is what the trained model uses.
    """

    def __init__(self, gamma=2.0, alpha=0.25, loss_weight=1.0, **kwargs):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha
        self.loss_weight = loss_weight

    def forward(self, pred, target, weight=None, avg_factor=None, **kwargs):
        pred_sigmoid = pred.sigmoid()
        target = target.to(pred.dtype)
        pt = pred_sigmoid * target + (1 - pred_sigmoid) * (1 - target)
        focal = (1 - pt).pow(self.gamma)
        alpha_t = self.alpha * target + (1 - self.alpha) * (1 - target)
        loss = -alpha_t * focal * (F.logsigmoid(pred) * target
                                  + F.logsigmoid(-pred) * (1 - target))
        if weight is not None:
            loss = loss * weight
        loss = loss.sum() / max(float(avg_factor), 1.0)
        return loss * self.loss_weight


@_register('BilinearContinuousGatedRelationshipHead')
class BilinearContinuousGatedRelationshipHead(BaseModule):
    """Lane-to-lane topology as a gated bilinear form.

    Args:
        in_channels_o1 (int): Feature width of the tail set.
        in_channels_o2 (int | None): Feature width of the head set (defaults to o1).
        rank (int): Bilinear rank. 64 gives 9.1 MMAC at Q=200; 128 doubles it.
        tail_hidden (int): Hidden width of the shared per-side trunk.
        pair_rank (int): Low-rank width used by the pair-interaction head.
        pair_hidden (int): Hidden width of the pair-interaction MLP.
        scale (float): Logit temperature, i.e. the ``/ 8.0`` in the brief.
        dist_cutoff (float): Gate range in metres (BEV). The gate is the
            quadratic decay ``clamp(1 - d^2 / cutoff^2, 0, 1)``.
    """

    # Lets the detector pass predicted endpoints without special-casing the head type.
    accepts_lane_pts = True

    def __init__(self,
                 in_channels_o1=256,
                 in_channels_o2=None,
                 rank=64,
                 tail_hidden=128,
                 pair_rank=32,
                 pair_hidden=64,
                 scale=8.0,
                 dist_cutoff=8.0,
                 complement_target=False,
                 num_points=10,
                 pts_dim=3,
                 loss_rel=dict(type='FocalLoss', use_sigmoid=True, gamma=2.0,
                               alpha=0.25, loss_weight=5),
                 init_cfg=None):
        super().__init__(init_cfg)
        in_channels_o2 = in_channels_o1 if in_channels_o2 is None else in_channels_o2

        self.rank = int(rank)
        self.tail_hidden = int(tail_hidden)
        self.pair_rank = int(pair_rank)
        self.pair_hidden = int(pair_hidden)
        self.scale = float(scale)
        self.dist_cutoff = float(dist_cutoff)
        # 公版 RelationshipHead 训练 gt_adj 的补集，却把 sigmoid(logit) 当邻接
        # 返回；默认改为直接训练 gt_adj，使训练目标与评测/报告一致。
        # 需要复现旧行为的 A/B 时显式设 complement_target=True。
        self.complement_target = bool(complement_target)
        self.num_points = int(num_points)
        self.pts_dim = int(pts_dim)
        self.fp16_enabled = False

        # 方案 A/B 共享每 lane 的 MLP trunk：C -> hidden 只做一次，
        # 再分叉到 bilinear rank 和 pair rank。tail/head 仍分开，保留有向性。
        self.tail_trunk = nn.Sequential(
            nn.Linear(in_channels_o1, self.tail_hidden),
            nn.ReLU(inplace=True))
        self.head_trunk = nn.Sequential(
            nn.Linear(in_channels_o2, self.tail_hidden),
            nn.ReLU(inplace=True))
        self.tail_proj = nn.Linear(self.tail_hidden, self.rank)
        self.head_proj = nn.Linear(self.tail_hidden, self.rank)
        self.pair_tail_proj = nn.Linear(self.tail_hidden, self.pair_rank)
        self.pair_head_proj = nn.Linear(self.tail_hidden, self.pair_rank)
        # pair 交互用逐元素外积 t_i*h_j，不再 concat/Expand 三个张量。
        self.pair_proj = nn.Sequential(
            nn.Linear(self.pair_rank, self.pair_hidden),
            nn.ReLU(inplace=True),
            nn.Linear(self.pair_hidden, 1))
        # 两侧各自的线性项，广播相加，避免构造 (B,Q1,Q2,3*rp)。
        self.pair_t_proj = nn.Linear(self.pair_rank, 1)
        self.pair_h_proj = nn.Linear(self.pair_rank, 1)
        if build_loss is not None:
            self.loss_rel = build_loss(loss_rel)
        else:  # pragma: no cover - only on a machine without mmdet
            self.loss_rel = _FocalLossShim(**loss_rel)

        # 双线性项和 pair MLP 项相加前使用同一个温度；sqrt(rank) 归一化保证
        # 改变 rank 不会隐式改变 logit 尺度。
        # Pre-fold the two constant divisions. `scale` is 8.0 and
        # `dist_cutoff` is 8.0 by default; the reciprocals are exact powers of
        # two. For a non-power-of-two cutoff, Mul vs Div differs by <=1 ULP.
        self.register_buffer(
            'logit_scale_const',
            torch.tensor(1.0 / (math.sqrt(max(rank, 1)) * self.scale)),
            persistent=False)
        self.register_buffer(
            'inv_cutoff2', torch.tensor(1.0 / (self.dist_cutoff ** 2)),
            persistent=False)

    # -------------------------------------------------------------- geometry
    def endpoints_from_preds(self, lanes_preds, num_points=None, pts_dim=None):
        """Start/end points of every predicted lane, from ``all_lanes_preds``.

        Args:
            lanes_preds (torch.Tensor): ``(L, B, Q, 3*num_points*pts_dim)`` (the head
                stacks per-layer predictions, so the last one is used) or
                ``(B, Q, ...)``. The centreline occupies the first
                ``num_points * pts_dim`` entries; left/right follow and are ignored.
            num_points (int): Centreline points (10 for the released config).
            pts_dim (int): 3 for ``(x, y, z)`` per point.

        Returns:
            torch.Tensor: ``(B, Q, 2, pts_dim)`` with ``[..., 0, :]`` the start and
            ``[..., 1, :]`` the end.
        """
        num_points = self.num_points if num_points is None else int(num_points)
        pts_dim = self.pts_dim if pts_dim is None else int(pts_dim)
        preds = lanes_preds[-1] if lanes_preds.dim() == 4 else lanes_preds
        width = num_points * pts_dim
        centre = preds[..., :width].reshape(*preds.shape[:-1], num_points, pts_dim)
        # 保留 1-wide 轴，直接 Concat；不做 Squeeze 后再 stack。
        start = centre[..., 0:1, :]                       # (B,Q,1,D)
        end = centre[..., num_points - 1:num_points, :]   # (B,Q,1,D)
        return torch.cat([start, end], dim=2)             # (B,Q,2,D)

    def _dist2(self, o1_pts, o2_pts):
        """Squared BEV distance between every tail end and every head start."""
        if o1_pts is None or o2_pts is None:
            raise ValueError(
                'this head needs the predicted lane endpoints (`lane_pts`); the '
                'detector passes them when `lclc_head.accepts_lane_pts` is set')
        dim = min(2, o1_pts.shape[-1])
        # 保留 1-wide 轴，用一次 Transpose 对齐 Q1/Q2；不做 Squeeze+Unsqueeze。
        end = o1_pts[..., 1:2, :dim]                      # (B,Q1,1,D)
        start = o2_pts[..., 0:1, :dim]                    # (B,Q2,1,D)
        diff = end - start.transpose(1, 2)                # (B,Q1,Q2,D)
        return (diff * diff).sum(dim=-1)                 # (B, Q1, Q2)

    def gate_matrix(self, o1_pts, o2_pts):
        """Geometric gate in ``[0, 1]``; exactly 0 beyond ``dist_cutoff``."""
        d2 = self._dist2(o1_pts, o2_pts)
        # Quadratic decay, no sqrt: 1 at 0 m, exactly 0 at the cutoff.
        return torch.clamp(1.0 - d2 * self.inv_cutoff2, 0.0, 1.0)

    # ---------------------------------------------------------------- forward
    def _logits3d(self, o1_feats, o2_feats):
        """Bilinear + pair-MLP logits in (B,Q1,Q2), before the final axis."""
        if o1_feats.dim() == 4:
            o1_feats = o1_feats[-1]
        if o2_feats.dim() == 4:
            o2_feats = o2_feats[-1]
        # 方案 A/B 共用一次 trunk，再分叉到 bilinear 和 pair 投影。
        tail_hidden = self.tail_trunk(o1_feats)             # (B,Q1,H)
        head_hidden = self.head_trunk(o2_feats)             # (B,Q2,H)
        tail = self.tail_proj(tail_hidden)                  # (B,Q1,R)
        head = self.head_proj(head_hidden)                  # (B,Q2,R)
        logits = torch.matmul(tail, head.transpose(1, 2))   # (B,Q1,Q2)
        logits = logits * self.logit_scale_const

        # 方案 B 复用同一 hidden，不再从原始特征重复 C->pair_rank。
        t = self.pair_tail_proj(tail_hidden)                # (B,Q1,rp)
        h = self.pair_head_proj(head_hidden)                # (B,Q2,rp)
        # 逐元素广播外积：不 Expand、不 Concat，避免 Where/Equal 形状链。
        inter = t.unsqueeze(2) * h.unsqueeze(1)          # (B,Q1,Q2,rp)
        # pair MLP 拟合非线性交互；两侧线性项直接广播相加。
        pair_logits = self.pair_proj(inter).squeeze(-1)  # (B,Q1,Q2)
        # t: (B,Q1,1) 直接对齐 Q2；h: Transpose 成 (B,1,Q2)。
        pair_logits = (pair_logits
                       + self.pair_t_proj(t)
                       + self.pair_h_proj(h).transpose(1, 2))
        # 加到 bilinear logits 上，保持原有点积先验。
        return logits + pair_logits                      # (B,Q1,Q2)

    def forward(self, o1_feats, o2_feats, o1_pts=None, o2_pts=None):
        """Logits, ``(B, Q1, Q2, 1)`` for the detector loss contract."""
        return self._logits3d(o1_feats, o2_feats).unsqueeze(-1)

    def forward_adjacency(self, lane_feats, lane_pts):
        """Reference-style ``(B, Q, Q)`` gated probability matrix.

        This is the API of the proposal's two-argument ``forward``; the
        detector/loss path keeps the four-argument logit contract above.
        """
        # Use the 3-D form directly: no Unsqueeze(-1) followed by Squeeze(-1).
        rel = self._logits3d(lane_feats, lane_feats).sigmoid()
        return rel * self.gate_matrix(lane_pts, lane_pts)

    def get_relationship(self, o1_feats, o2_feats, o1_pts=None, o2_pts=None,
                         lane_pts=None):
        """Per-sample ``(Q, Q)`` topology probabilities, gated."""
        if lane_pts is not None:
            o1_pts = o2_pts = lane_pts
        rel = self._logits3d(o1_feats, o2_feats).sigmoid()
        # 逐样本返回 (Q, Q)；调用方再 detach/cpu。
        return list(rel * self.gate_matrix(o1_pts, o2_pts))

    def forward_train(self, o1_feats, o1_assign_results, o2_feats,
                      o2_assign_results, gt_adj, lane_pts=None):
        # Training supervises the UNGATED bilinear logit; the geometric gate is
        # a hard prior applied only at inference (get_relationship /
        # forward_adjacency multiply sigmoid(logit) by the gate). Do NOT add
        # log(gate) to the logit here: sigmoid(z + log g) = g·e^z/(1+g·e^z)
        # != sigmoid(z)·g = g·e^z/(1+e^z), so it would train against a
        # different probability function than the one deployed.
        rel_pred = self.forward(o1_feats, o2_feats, lane_pts, lane_pts)
        return self.loss(rel_pred, gt_adj, o1_assign_results, o2_assign_results)

    # ------------------------------------------------------------------- loss
    def loss(self, rel_preds, gt_adjs, o1_assign_results, o2_assign_results):
        """Relationship loss with an explicit target-convention switch.

        The masking (which query maps to which GT lane, and dropping queries assigned
        beyond the GT count) is the part that makes the head trainable. Upstream
        ``RelationshipHead`` trains ``1 - gt_adj`` while ``get_relationship`` reports
        ``sigmoid(logit)``; that is an inverted target convention. The default here
        trains ``gt_adj`` directly so training and evaluation agree. Set
        ``complement_target=True`` only to reproduce the old upstream behaviour.
        """
        b, num_query_o1, num_query_o2, _ = rel_preds.size()
        o1_assign = o1_assign_results[-1]
        o1_pos_inds = o1_assign['pos_inds']
        o1_pos_assigned_gt_inds = o1_assign['pos_assigned_gt_inds']

        o2_assign = o2_assign_results[-1]
        o2_pos_inds = o2_assign['pos_inds']
        o2_pos_assigned_gt_inds = o2_assign['pos_assigned_gt_inds']

        targets = []
        masked_rel_preds = []
        for i in range(b):
            gt_adj = gt_adjs[i]
            len_o1 = gt_adj.size(0)
            len_o2 = gt_adj.size(1)
            o1_pos_mask = o1_pos_assigned_gt_inds[i] < len_o1
            o2_pos_mask = o2_pos_assigned_gt_inds[i] < len_o2

            masked_rel_pred = rel_preds[i][o1_pos_inds[i]][:, o2_pos_inds[i]]
            masked_rel_pred = masked_rel_pred[o1_pos_mask][:, o2_pos_mask]
            masked_rel_preds.append(masked_rel_pred.reshape(-1, 1))

            target = gt_adj[o1_pos_assigned_gt_inds[i][o1_pos_mask]]
            target = target[:, o2_pos_assigned_gt_inds[i][o2_pos_mask]]
            target = target.view(-1).long()
            if self.complement_target:
                # Legacy upstream convention; only for reproducing old runs.
                target = 1 - target
            targets.append(target)

        targets = torch.cat(targets, dim=0)
        rel_preds = torch.cat(masked_rel_preds, dim=0)
        if torch.numel(targets) == 0:
            return dict(loss_rel=rel_preds.sum() * 0)

        loss_rel = self.loss_rel(rel_preds, targets, avg_factor=targets.sum())
        loss_rel = _nan_to_num(loss_rel)
        return dict(loss_rel=loss_rel)


@_register('GatedRelationshipHead')
class GatedRelationshipHead(BilinearContinuousGatedRelationshipHead):
    """Hardware-friendly topology head: bilinear form + geometric gate.

    ``in_channels`` / ``hidden_channels`` / ``dist_threshold`` are kept as the
    proposal's constructor aliases; ``hidden_channels`` maps to the bilinear
    rank. The head has a single execution path: nonlinear tail/head MLPs,
    a dense ``Q x Q`` bilinear matrix, a low-rank pair MLP, and a
    pure-arithmetic distance gate.

    The head is intentionally dense: the ``Q x Q`` gate is static-shape and
    needs no sparse selection, sort, or dynamic index.
    """

    def __init__(self, in_channels=None, hidden_channels=None,
                 dist_threshold=8.0, tail_hidden=128, pair_rank=16,
                 pair_hidden=64, num_points=10, pts_dim=3, **kwargs):
        if in_channels is not None:
            kwargs.setdefault('in_channels_o1', in_channels)
            kwargs.setdefault('in_channels_o2', in_channels)
        if hidden_channels is not None:
            kwargs.setdefault('rank', hidden_channels)
        kwargs.setdefault('dist_cutoff', dist_threshold)
        kwargs.setdefault('tail_hidden', tail_hidden)
        kwargs.setdefault('pair_rank', pair_rank)
        kwargs.setdefault('pair_hidden', pair_hidden)
        kwargs.setdefault('num_points', num_points)
        kwargs.setdefault('pts_dim', pts_dim)
        super().__init__(**kwargs)

    def forward(self, lane_feats, lane_centerlines=None, o1_pts=None,
                o2_pts=None):
        # Two-argument proposal API: the second tensor is geometry.
        if lane_centerlines is not None and o1_pts is None and o2_pts is None:
            return self.forward_adjacency(lane_feats, lane_centerlines)
        return super().forward(lane_feats, lane_centerlines, o1_pts, o2_pts)
