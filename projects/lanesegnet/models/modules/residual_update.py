#---------------------------------------------------------------------------------------#
# LaneSegNet: Map Learning with Lane Segment Perception for Autonomous Driving          #
# Source code: https://github.com/OpenDriveLab/LaneSegNet                               #
# Copyright (c) OpenDriveLab. All rights reserved.                                      #
#---------------------------------------------------------------------------------------#
"""Bounded normalised-coordinate update used by the hardware decoder.

The deployed path uses only the bounded form::

    x_new = clamp(x_old + alpha * tanh(delta), margin, 1 - margin)

It has no ``Log``, no division by ``1 - x`` and no sigmoid saturation. The
upstream ``inverse_sigmoid`` round trip is intentionally not implemented here;
the current training config always uses the bounded parameterisation.
"""

import torch


def lane_coord_update(ref, delta, alpha=0.2, margin=1e-3):
    """One bounded cascade step of lane-point refinement.

    Args:
        ref (torch.Tensor): Current normalised coordinates in ``[0, 1]``.
        delta (torch.Tensor): Regression residual, same shape as ``ref``.
        alpha (float): Maximum displacement per step, as a fraction of the
            normalised BEV range.
        margin (float): Clamp margin; keeps a non-zero gradient at the border.

    Returns:
        torch.Tensor: Refined coordinates, same shape as ``ref``.
    """
    # tanh 把任意回归值压到 [-1,1]，再乘 alpha 得到本层最大位移。
    # margin 防止坐标被夹到 0/1 后梯度完全消失。
    return torch.clamp(ref + float(alpha) * torch.tanh(delta),
                       float(margin), 1.0 - float(margin))
