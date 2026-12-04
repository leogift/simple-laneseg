#!/usr/bin/env python
"""Numerical probe for the 25-current + 15-temporal query manager."""

import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def main():
    from tools.export_edge_onnx import load_edge_modules
    mods = load_edge_modules()
    mgr = mods.temporal_query_manager.TemporalQueryManager(
        embed_dims=16, num_current=4, num_temporal=2,
        points_num=2, pts_dim=3,
        pc_range=(-51.2, -25.6, -2.3, 51.2, 25.6, 1.7)).eval()
    torch.manual_seed(0)
    q = torch.randn(1, 6, 16)
    pos = torch.randn(1, 6, 16)
    ref = torch.rand(1, 6, 2, 3)

    # Cold start: no prev state, temporal_valid=0.
    cold_q, cold_pos, cold_ref, cold_valid = mgr(
        q, pos, ref, temporal_valid=torch.zeros(1, 1))
    assert tuple(cold_q.shape) == (1, 6, 16)
    assert tuple(cold_ref.shape) == (1, 6, 2, 3)
    assert float(cold_valid.abs().max()) == 0.0

    # Hot start: identity ego motion, valid=1, state from the cold output.
    prev_q = cold_q[:, 4:]
    prev_ref = cold_ref[:, 4:]
    hot_q, hot_pos, hot_ref, hot_valid = mgr(
        q, pos, ref, prev_temp_queries=prev_q, prev_temp_refs=prev_ref,
        ego_motion_mat=torch.eye(4).unsqueeze(0),
        temporal_valid=torch.ones(1, 1))
    assert tuple(hot_q.shape) == (1, 6, 16)
    assert torch.isfinite(hot_q).all() and torch.isfinite(hot_ref).all()
    assert float(hot_valid.mean()) > 0.0
    # Cold and hot must be different paths but both finite.
    assert not torch.equal(cold_q, hot_q)
    print('cold shape', tuple(cold_q.shape), 'valid', float(cold_valid.mean()))
    print('hot  shape', tuple(hot_q.shape), 'valid', float(hot_valid.mean()))
    print('PASS: temporal cold/hot query pipeline')
    return 0


if __name__ == '__main__':
    sys.exit(main())
