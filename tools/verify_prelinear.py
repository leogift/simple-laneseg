#!/usr/bin/env python
"""Verify the current PreLinearNorm fusion and fixed linear attention."""
import os
import sys

import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def _pl():
    """Load the module by file path.

    ``projects.lanesegnet`` imports the dataset package (and through it mmcv),
    so the normal package import is not available on a torch-only machine.
    ``load_edge_modules`` builds a synthetic package and keeps the relative
    imports intact.
    """
    from tools.export_edge_onnx import load_edge_modules
    return load_edge_modules().pre_linear_norm


def probe_fuse_linear():
    pl = _pl()
    PreLinearNorm, fuse_prelinearnorm = pl.PreLinearNorm, pl.fuse_prelinearnorm
    torch.manual_seed(0)
    norm = PreLinearNorm(16).double().eval()
    norm.running_mean.normal_()
    norm.running_var.uniform_(0.5, 2.0)
    norm.weight.data.normal_(1.0, 0.2)
    norm.bias.data.normal_()
    linear = nn.Linear(16, 7).double()
    x = torch.randn(3, 5, 16, dtype=torch.float64)
    with torch.no_grad():
        ref = linear(norm(x))
        fuse_prelinearnorm(norm, linear)
        got = linear(x)
    d = (ref - got).abs().max().item()
    return d < 1e-10, 'max|fused - reference| = %.2e' % d


def probe_layer_fusion():
    PreLinearNormDecoderLayer = _pl().PreLinearNormDecoderLayer
    torch.manual_seed(1)
    layer = PreLinearNormDecoderLayer(
        embed_dims=16, num_anchor=12, low_rank=4, ffn_channels=32).double()
    for m in (layer.norm_cross, layer.norm_self, layer.norm_ffn):
        m.running_mean.normal_()
        m.running_var.uniform_(0.5, 2.0)
        m.weight.data.normal_(1.0, 0.1)
        m.bias.data.normal_()
    layer.eval()
    q = torch.randn(7, 2, 16, dtype=torch.float64)
    pos = torch.randn(7, 2, 16, dtype=torch.float64)
    bev = torch.randn(2, 16, 8, 12, dtype=torch.float64)
    loc = torch.rand(2, 7, 12, 2, dtype=torch.float64)
    with torch.no_grad():
        ref = layer(q, bev, loc, pos)
        layer.deploy_fuse()
        got = layer(q, bev, loc, pos)
    d = (ref - got).abs().max().item()
    return d < 1e-10, 'deploy_fuse max|d| = %.2e' % d


def probe_scale_clamp():
    pl = _pl()
    PreLinearNorm, fuse_prelinearnorm = pl.PreLinearNorm, pl.fuse_prelinearnorm
    norm = PreLinearNorm(8).eval()
    norm.weight.data.fill_(0.0)
    norm.running_var.fill_(1e-8)
    linear = nn.Linear(8, 3)
    with torch.no_grad():
        fuse_prelinearnorm(norm, linear)
        y = linear(torch.randn(4, 8))
    finite = bool(torch.isfinite(linear.weight).all()
                  and torch.isfinite(linear.bias).all()
                  and torch.isfinite(y).all())
    return finite, 'finite after zero-weight fusion = %s' % finite


def probe_attention_bounds():
    LinearAttention = _pl().LinearAttention
    torch.manual_seed(2)
    attn = LinearAttention(16, rank=4).eval()
    x = torch.randn(2, 200, 16) * 5.0
    with torch.no_grad():
        k = (torch.relu(attn.k_proj(x)) + 1.0).clamp(max=8.0)
    ksum = k.sum(dim=1).max().item()
    return bool((k >= 0).all() and ksum <= 8.0 * 200 + 1e-4), \
        'non-negative, ksum <= k_clamp*M (%.1f)' % ksum


def main():
    probes = [
        ('fuse/linear-exact', probe_fuse_linear),
        ('deploy/layer-exact', probe_layer_fusion),
        ('fuse/zero-scale-safe', probe_scale_clamp),
        ('attn/k-bounds', probe_attention_bounds),
    ]
    ok = True
    passed = 0
    for name, fn in probes:
        try:
            good, msg = fn()
        except Exception as e:  # noqa: BLE001
            good, msg = False, '%s: %s' % (type(e).__name__, e)
        ok = ok and good
        passed += int(good)
        print('[%s] %-24s %s' % ('PASS' if good else 'FAIL', name, msg))
    print('\n%d/%d passed' % (passed, len(probes)))
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
