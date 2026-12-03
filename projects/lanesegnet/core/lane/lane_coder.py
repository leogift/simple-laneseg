#---------------------------------------------------------------------------------------#
# LaneSegNet: Map Learning with Lane Segment Perception for Autonomous Driving          #
# Source code: https://github.com/OpenDriveLab/LaneSegNet                               #
# Copyright (c) OpenDriveLab. All rights reserved.                                      #
#---------------------------------------------------------------------------------------#
"""Decode the lane head's stacked outputs into per-sample numpy results.

The baseline head already returns metric coordinates (its ``pc_scale`` /
``pc_offset`` buffers undo the normalisation inside ``LaneSegHead``), so the
coder only has to turn scores into probabilities and detach to CPU. There is no
second coordinate transform here.
"""

from mmdet.core.bbox import BaseBBoxCoder
from mmdet.core.bbox.builder import BBOX_CODERS


@BBOX_CODERS.register_module()
class LaneSegmentPseudoCoder(BaseBBoxCoder):
    """No-op coordinate coder; only argmax/softmax + device transfer."""

    def encode(self, *args, **kwargs):
        # BaseBBoxCoder declares ``encode`` abstract; targets are produced by
        # the assigner instead, so this coder only decodes.
        return None

    def decode_single(self, cls_scores, lane_preds, lane_left_type_scores,
                      lane_right_type_scores):
        """Decode one sample.

        Args:
            cls_scores (Tensor): ``(Q, num_classes)`` lane-class logits.
            lane_preds (Tensor): ``(Q, 3 * num_points * 3)`` metric coordinates
                (centreline, left boundary, right boundary).
            lane_left_type_scores (Tensor): ``(Q, num_line_types)`` logits.
            lane_right_type_scores (Tensor): ``(Q, num_line_types)`` logits.

        Returns:
            dict: numpy arrays for ``lane3d``, ``scores``, ``labels`` and the
            left/right line-type scores and labels.
        """
        # use_sigmoid=True in the config: each class is an independent binary
        # score, so sigmoid + max is the right decoder (not softmax).
        cls_scores = cls_scores.sigmoid()
        scores, labels = cls_scores.max(-1)

        # 线型是 3 类（none/solid/dashed），同样按 sigmoid 多标签取最大。
        left_type_scores, left_type_labels = lane_left_type_scores.sigmoid().max(-1)
        right_type_scores, right_type_labels = lane_right_type_scores.sigmoid().max(-1)

        return {
            'lane3d': lane_preds.detach().cpu().numpy(),
            'scores': scores.detach().cpu().numpy(),
            'labels': labels.detach().cpu().numpy(),
            'left_type_scores': left_type_scores.detach().cpu().numpy(),
            'left_type_labels': left_type_labels.detach().cpu().numpy(),
            'right_type_scores': right_type_scores.detach().cpu().numpy(),
            'right_type_labels': right_type_labels.detach().cpu().numpy(),
        }

    @staticmethod
    def _last_layer(value):
        """Accept both the stacked ``(L,B,Q,C)`` and deploy-flat ``(B,Q,C)``.

        ``deploy_flat=True`` is used by the ONNX exporter; the head then emits
        a single tensor instead of a stack. A blind ``value[-1]`` would take
        the last *query* of a flat tensor, so make the contract explicit.
        """
        return value[-1] if value.dim() == 4 else value

    def decode(self, preds_dicts):
        """Decode the last decoder layer of every sample in the batch."""
        all_cls_scores = self._last_layer(preds_dicts['all_cls_scores'])
        all_lanes_preds = self._last_layer(preds_dicts['all_lanes_preds'])
        all_lanes_left_types = self._last_layer(
            preds_dicts['all_lanes_left_type'])
        all_lanes_right_types = self._last_layer(
            preds_dicts['all_lanes_right_type'])

        batch_size = all_cls_scores.size()[0]
        return [self.decode_single(
            all_cls_scores[i], all_lanes_preds[i],
            all_lanes_left_types[i], all_lanes_right_types[i])
            for i in range(batch_size)]
