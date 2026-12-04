#---------------------------------------------------------------------------------------#
# LaneSegNet: Map Learning with Lane Segment Perception for Autonomous Driving          #
#---------------------------------------------------------------------------------------#
"""Static 25-current + 15-temporal query state manager.

The manager is deliberately branchless in the tensor path: temporal validity is
a multiplicative mask, not a Python ``if``.  A first frame supplies
``temporal_valid=0`` (and zero previous state), so the same exported graph handles
cold start and hot tracking.

Reference points are warped in metric coordinates with a 4x4 ego-motion matrix,
then converted back to the normalised BEV frame.  Out-of-range warped points are
kept (not clamped) and marked invalid; their sampled features therefore fall to
the decoders' zero padding instead of piling up on the BEV border.
"""

import torch
import torch.nn as nn


class TemporalQueryManager(nn.Module):
    """Merge static current queries with a warped temporal query state.

    The validity window keeps a small margin around [0,1] so a point that
    crosses the boundary is not invalidated by floating-point rounding.  The
    motion displacement is normalized and scaled into the same range as the
    query features, then clamped to avoid a high-speed teleport.

    Args:
        embed_dims (int): Query feature width.
        num_current (int): Number of current-frame queries (default 25).
        num_temporal (int): Number of temporal queries (default 15).
        points_num (int): Number of centreline points per query.
        pts_dim (int): Coordinate width (2 or 3).
        pc_range (sequence[float]): Metric BEV range.
        motion_hidden (int): Hidden width of the motion encoder.
    """

    def __init__(self, embed_dims=256, num_current=25, num_temporal=15,
                 points_num=8, pts_dim=3,
                 pc_range=(-51.2, -25.6, -2.3, 51.2, 25.6, 1.7),
                 motion_hidden=128):
        super().__init__()
        self.valid_min = -0.1
        self.valid_max = 1.1
        self.invalid_coord = -2.0
        self.motion_scale = 100.0
        self.delta_clamp = 5.0
        self.embed_dims = int(embed_dims)
        self.num_current = int(num_current)
        self.num_temporal = int(num_temporal)
        self.num_query = self.num_current + self.num_temporal
        self.points_num = int(points_num)
        self.pts_dim = int(pts_dim)
        if self.num_temporal <= 0:
            raise ValueError('num_temporal must be positive')
        if len(pc_range) != 6:
            raise ValueError('pc_range must have six values')
        span = [pc_range[3] - pc_range[0],
                pc_range[4] - pc_range[1],
                pc_range[5] - pc_range[2]]
        offset = list(pc_range[:3])
        self.register_buffer('pc_span',
                             torch.tensor(span, dtype=torch.float32),
                             persistent=False)
        self.register_buffer('pc_offset',
                             torch.tensor(offset, dtype=torch.float32),
                             persistent=False)
        self.register_buffer('pc_span_inv',
                             torch.tensor([1.0 / v for v in span],
                                          dtype=torch.float32),
                             persistent=False)
        # The motion encoder operates on the *normalised* metric displacement,
        # so its input distribution does not drift with vehicle speed.
        self.motion_encoder = nn.Sequential(
            nn.Linear(self.points_num * self.pts_dim, motion_hidden),
            nn.ReLU(inplace=False),
            nn.Linear(motion_hidden, self.embed_dims),
        )
        # Positional branch comes from the warped reference points, not a
        # static learned table; it carries the spatial correction into the
        # decoder query position.
        self.ref_pos_encoder = nn.Linear(
            self.points_num * self.pts_dim, self.embed_dims)

    def init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, 0.0, 0.02)

    def _warp(self, prev_refs, ego_motion_mat):
        """Warp previous normalised refs with a 4x4 ego-motion transform."""
        span = self.pc_span.to(prev_refs.dtype)
        offset = self.pc_offset.to(prev_refs.dtype)
        inv_span = self.pc_span_inv.to(prev_refs.dtype)
        metric = prev_refs * span + offset
        ones = torch.ones_like(metric[..., :1])
        homo = torch.cat([metric, ones], dim=-1)
        warped = torch.matmul(homo, ego_motion_mat.transpose(-1, -2))
        warped_metric = warped[..., :self.pts_dim]
        delta_metric = warped_metric - metric
        delta = delta_metric * inv_span
        warped_norm = (warped_metric - offset) * inv_span
        # Do not clamp: out-of-range points must reach grid_sample as invalid,
        # not stack on the BEV boundary.
        # Comparison-free validity mask. For each axis, clamp(relu(x-min))
        # is 1 strictly inside and 0 outside; the product of the two clipped
        # half-spaces is a 0/1 indicator. This replaces
        # Greater/LessOrEqual/GreaterOrEqual/And/Not/Cast with
        # Relu/Clip/Mul only.
        # Saturating a positive half-space with a constant sharpening
        # factor gives a 0/1 step using only Relu/Mul/Clip. This avoids
        # Ceil and the comparison family on the NPU graph.
        sharpen = 1.0e4
        lower = torch.clamp(
            torch.relu(warped_norm[..., :2] - self.valid_min) * sharpen,
            0.0, 1.0)
        upper = torch.clamp(
            torch.relu(self.valid_max - warped_norm[..., :2]) * sharpen,
            0.0, 1.0)
        axis_valid = lower * upper                       # (..., P, 2)
        point_valid = axis_valid[..., 0:1] * axis_valid[..., 1:2]
        # A temporal query is valid only if every one of its reference points
        # is in range.  ``1 - max(1-x)`` is ReduceMax, which is already used by
        # the BEV fusion path; this avoids a separate ReduceMin lowering.
        inside = 1.0 - torch.max(1.0 - point_valid, dim=-2).values  # (B,T,1)
        inside_ref = inside.unsqueeze(-1)
        # Pure multiply-add: invalid refs park at -2 for GridSample zeros
        # padding. No Where/Select node, and no border stacking.
        warped_norm = (warped_norm * inside_ref
                       + self.invalid_coord * (1.0 - inside_ref))
        return warped_norm, delta, inside

    def forward(self, query, query_pos, reference_points,
                prev_temp_queries=None, prev_temp_refs=None,
                ego_motion_mat=None, temporal_valid=None):
        """Merge query tensors.

        Args:
            query, query_pos: ``(B, Q, C)`` with Q=current+temporal.
            reference_points: ``(B, Q, P, D)`` normalised BEV coordinates.
            prev_temp_queries: ``(B, T, C)`` or None on cold start.
            prev_temp_refs: ``(B, T, P, D)`` or None on cold start.
            ego_motion_mat: ``(B, 4, 4)`` prev->current ego transform or None.
            temporal_valid: ``(B, 1)`` scalar mask or None (cold start = 0).

        Returns:
            query, query_pos, reference_points: merged ``(B,Q,...)`` tensors.
            temporal_valid: ``(B, 1)`` effective validity (state & in-range).
        """
        b = query.shape[0]
        cur_q, temp_q = torch.split(
            query, [self.num_current, self.num_temporal], dim=1)
        cur_pos, temp_pos = torch.split(
            query_pos, [self.num_current, self.num_temporal], dim=1)
        cur_ref, temp_ref = torch.split(
            reference_points, [self.num_current, self.num_temporal], dim=1)

        if prev_temp_queries is None:
            prev_temp_queries = torch.zeros_like(temp_q)
        if prev_temp_refs is None:
            prev_temp_refs = temp_ref
        if ego_motion_mat is None:
            ego_motion_mat = torch.eye(
                4, device=query.device, dtype=query.dtype).unsqueeze(0)
        if temporal_valid is None:
            temporal_valid = query.new_zeros(b, 1)
        temporal_valid = temporal_valid.to(query.dtype)
        if temporal_valid.numel() == b:
            temporal_valid = temporal_valid.reshape(b, 1, 1)
        elif temporal_valid.numel() == b * self.num_temporal:
            temporal_valid = temporal_valid.reshape(b, self.num_temporal, 1)
        else:
            raise ValueError('temporal_valid must be (B,1) or (B,T,1)')

        warped_ref, delta, inside = self._warp(
            prev_temp_refs.to(query.dtype),
            ego_motion_mat.to(query.dtype))
        valid = temporal_valid * inside
        delta = torch.clamp(delta * self.motion_scale,
                            -self.delta_clamp, self.delta_clamp)
        motion = self.motion_encoder(
            delta.reshape(b, self.num_temporal, -1).to(query.dtype))
        # Multiplicative soft blend: no Python branch in the exported path.
        valid_ref = valid.unsqueeze(-1)
        temp_q = (prev_temp_queries.to(query.dtype) + motion) * valid \
            + temp_q * (1.0 - valid)
        ref_pos = self.ref_pos_encoder(
            warped_ref.reshape(b, self.num_temporal, -1))
        temp_pos = temp_pos + ref_pos * valid
        temp_ref = warped_ref * valid_ref + temp_ref * (1.0 - valid_ref)
        query = torch.cat([cur_q, temp_q], dim=1)
        query_pos = torch.cat([cur_pos, temp_pos], dim=1)
        reference_points = torch.cat([cur_ref, temp_ref], dim=1)
        return query, query_pos, reference_points, valid.mean(dim=1)

    def extract_next_temporal_cache(self, last_state, last_ref,
                                    cls_scores=None):
        """Return the temporal slice for the next frame.

        The layout is current [0:25] followed by temporal [25:40].  Never use
        ``[:, :15]`` here: that would feed current queries back as history.
        The reference tensor keeps its point axis (``[B,15,P,3]``); the next
        frame's manager uses the full point set.  If a caller prefers the
        first-point contract, slice ``[..., 0, :]`` explicitly at the boundary.
        """
        s = self.num_current
        e = s + self.num_temporal
        next_q = last_state[:, s:e, :]
        if cls_scores is not None:
            next_q = next_q * torch.sigmoid(
                cls_scores[:, s:e, 0:1]).to(next_q.dtype)
        return next_q, last_ref[:, s:e, ...]
