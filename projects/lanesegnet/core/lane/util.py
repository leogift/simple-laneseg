#---------------------------------------------------------------------------------------#
# LaneSegNet: Map Learning with Lane Segment Perception for Autonomous Driving          #
# Source code: https://github.com/OpenDriveLab/LaneSegNet                               #
# Copyright (c) OpenDriveLab. All rights reserved.                                      #
#---------------------------------------------------------------------------------------#
"""Small geometry helpers shared by the dataset and the evaluator."""

import numpy as np
from shapely.geometry import LineString


def fix_pts_interpolate(lane, n_points):
    """Resample a polyline to exactly ``n_points`` equally spaced points.

    OpenLane-V2 lanes have a variable number of vertices. The model and the
    evaluator both need a fixed layout, so the ``n_points`` samples are taken
    by arc length (``np.linspace(0, length, n_points)``), not by index.
    """
    ls = LineString(lane)
    distances = np.linspace(0, ls.length, n_points)
    return np.array([ls.interpolate(distance).coords[0]
                     for distance in distances])
