#!/usr/bin/env python
#---------------------------------------------------------------------------------------#
# LaneSegNet: Map Learning with Lane Segment Perception for Autonomous Driving          #
# Source code: https://github.com/OpenDriveLab/LaneSegNet                               #
# Copyright (c) OpenDriveLab. All rights reserved.                                      #
#---------------------------------------------------------------------------------------#
"""Export a complete random-weight LaneSegNet graph: images -> dense predictions.

This is the whole inference path the hardware config uses, in one ONNX file:

    img (N,3,H,W)
      -> RegNet_X_800MF
      -> SingleScalePAFPN
      -> SimpleBEVConstructer (static LUT -> native GridSample)
      -> NPULaneSegTransformer / NPULaneDecoder
         (12 anchors -> native GridSample, rank-16 linear attention)
      -> LaneSegHead (coords, class, mask, left/right type)
      -> GatedRelationshipHead (gated Q x Q adjacency)

The default target is QC8775. J6B / M57 / QC8775 all use the native
texture/bilinear GridSample path in this project.

There is no ``img_metas`` / ``can_bus`` / ``prev_bev`` input: the BEV geometry
is baked into the grid and this config has no temporal state. The outputs are
the deployed dense tensors, with sigmoid already applied to every
classification/mask/type tensor:

    cls_prob          (B, Q, num_classes)
    lane_coords       (B, Q, 3 * n_points * pts_dim)   metres
    mask_prob         (B, Q, bev_h, bev_w)
    left_type_prob    (B, Q, num_lane_type_classes)
    right_type_prob   (B, Q, num_lane_type_classes)
    lsls_adj          (B, Q, Q)                        gated topology probability

The Python ``get_lanes`` / NMS / top-k / format-only post-processing is kept
out of the graph on purpose: it is host-side and data-dependent. This is the
same boundary as the per-module exports.

Weights are random by default (``--seed`` controls them); pass ``--load-from``
to use a checkpoint. The image input is random as well unless ``--input`` is
given.

Example::

    python tools/export_end2end_onnx.py \
        projects/configs/lanesegnet_regx800m_olv2_subset_A.py \
        --grid work_dirs/bev_grid_hw_256x704_s8_nz2_64x128.npz \
        --out work_dirs/full_onnx/lanesegnet_r18_random_end2end.onnx

Requires mmcv / mmdet / mmdet3d (same environment as training) and onnxruntime
for the parity check.
"""

import argparse
import json
import os
import shutil
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def _checkpoint_state(path):
    import torch
    ckpt = torch.load(path, map_location='cpu')
    state = ckpt.get('state_dict', ckpt)
    if state and all(k.startswith('module.') for k in state):
        state = {k[len('module.'):]: v for k, v in state.items()}
    return state


def _randomise_parameters(module, std):
    """Make every parameter random, including biases and BN affine weights.

    ``build_model`` leaves the ResNet ``init_cfg`` unimplemented (no pretrained
    download), but some modules have deterministic defaults (BN weight=1,
    bias=0). Randomising every parameter makes the "random weights" contract
    explicit and reproducible from ``--seed``.
    """
    import torch
    with torch.no_grad():
        for p in module.parameters():
            p.normal_(0.0, std)


def _require(condition, message):
    if not condition:
        raise SystemExit(message)


def _strip_identity(graph):
    """Remove internal ``Identity`` nodes by aliasing their output to input.

    PyTorch's ONNX exporter emits these for values it has to name more than
    once (for example the baked sampling index tensors). They are pure copies
    and an edge compiler should not spend a DMA on them. Graph outputs are left
    alone so the user-facing output names stay stable.
    """
    import onnx

    output_names = {o.name for o in graph.output}
    alias = {}
    for node in graph.node:
        if (node.op_type == 'Identity' and len(node.input) == 1
                and len(node.output) == 1
                and node.output[0] not in output_names):
            alias[node.output[0]] = node.input[0]
    if not alias:
        return 0

    def resolve(name):
        seen = set()
        while name in alias and name not in seen:
            seen.add(name)
            name = alias[name]
        return name

    kept = []
    for node in graph.node:
        if node.op_type == 'Identity' and node.output[0] in alias:
            continue
        for i, name in enumerate(node.input):
            node.input[i] = resolve(name)
        kept.append(node)
    del graph.node[:]
    graph.node.extend(kept)
    # Stale value_info for the removed names is rejected by strict inference.
    keep_info = [v for v in graph.value_info if v.name not in alias]
    del graph.value_info[:]
    graph.value_info.extend(keep_info)
    return len(alias)


def _constant_nodes_to_initializers(graph):
    """Turn scalar/shape ``Constant`` nodes into ONNX initializers.

    NPU importers already treat initializers as weights/constants; leaving a
    ``Constant`` node makes some frontends materialise it as a runtime tensor.
    Only the graph's Constant nodes are touched; weight initializers are
    unchanged. Constants that feed a graph output are kept as nodes.
    """
    import onnx
    from onnx import numpy_helper

    output_names = {o.name for o in graph.output}
    kept = []
    converted = 0
    for node in graph.node:
        if (node.op_type == 'Constant' and len(node.input) == 0
                and node.output[0] not in output_names):
            value = None
            for attr in node.attribute:
                if attr.name == 'value':
                    value = attr.t
                    break
            if value is not None:
                tensor = onnx.TensorProto()
                tensor.CopyFrom(value)
                tensor.name = node.output[0]
                graph.initializer.append(tensor)
                converted += 1
                continue
        kept.append(node)
    del graph.node[:]
    graph.node.extend(kept)
    return converted


def _constant_of_shape_to_initializer(graph):
    """Fold a static ``ConstantOfShape`` (e.g. Pad's zero value) to a weight."""
    import numpy as np
    import onnx
    from onnx import numpy_helper

    inits = {t.name: t for t in graph.initializer}
    output_names = {o.name for o in graph.output}
    kept = []
    folded = 0
    for node in graph.node:
        if (node.op_type == 'ConstantOfShape' and len(node.input) == 1
                and node.input[0] in inits
                and node.output[0] not in output_names):
            shape = numpy_helper.to_array(inits[node.input[0]]).astype(
                np.int64).reshape(-1)
            if shape.size and (shape < 0).any():
                kept.append(node)
                continue
            fill = 0
            dtype = np.float32
            for attr in node.attribute:
                if attr.name == 'value':
                    scalar = numpy_helper.to_array(attr.t).reshape(-1)[0]
                    fill = scalar
                    dtype = scalar.dtype
                    break
            value = np.full(tuple(int(v) for v in shape), fill, dtype=dtype)
            graph.initializer.append(
                numpy_helper.from_array(value, node.output[0]))
            folded += 1
            continue
        kept.append(node)
    del graph.node[:]
    graph.node.extend(kept)
    return folded


def _load_export_grid(args, num_cams):
    """Resolve an external grid from file or explicit calibration args."""
    import pickle
    import numpy as np
    if args.grid is not None:
        with np.load(args.grid, allow_pickle=True) as data:
            return np.asarray(data['grid'], dtype=np.float32)
    if args.meta is None and args.lidar2img is None:
        raise SystemExit('provide --grid, --meta, or --lidar2img')
    if args.meta is not None:
        with open(args.meta, 'rb') as f:
            meta = pickle.load(f)
        lidar2img = np.asarray(meta['lidar2img'], dtype=np.float64)
        pad = np.asarray(meta['pad_shape']).reshape(-1)
        input_size = (args.img_h, args.img_w)
        if pad.size >= 2:
            input_size = (int(pad[0]), int(pad[1]))
    else:
        path = args.lidar2img
        if path.endswith('.npz'):
            with np.load(path, allow_pickle=True) as data:
                lidar2img = np.asarray(data['lidar2img'], dtype=np.float64)
        else:
            lidar2img = np.asarray(np.load(path), dtype=np.float64)
        input_size = (args.img_h, args.img_w)
    from projects.lanesegnet.models.modules import bev_grid
    payload = bev_grid.build_constant_grid(
        pc_range=(-51.2, -25.6, -2.3, 51.2, 25.6, 1.7),
        bev_h=args.bev_h, bev_w=args.bev_w, num_z=args.num_z,
        lidar2img=lidar2img, input_size=input_size, stride=args.stride,
        cam_names=list(bev_grid.DEFAULT_CAM_ORDER[:num_cams]))
    return np.asarray(payload['grid'], dtype=np.float32)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config')
    parser.add_argument('--grid', default=None,
                        help='precomputed grid .npz (optional)')
    parser.add_argument('--meta', default=None,
                        help='img_metas pickle with lidar2img/pad_shape')
    parser.add_argument('--lidar2img', default=None,
                        help='.npy/.npz ego->pixel matrices for grid generation')
    parser.add_argument('--bev-h', type=int, default=64)
    parser.add_argument('--bev-w', type=int, default=128)
    parser.add_argument('--num-z', type=int, default=2)
    parser.add_argument('--stride', type=int, default=8)
    parser.add_argument('--load-from', default=None,
                        help='optional checkpoint; random weights if omitted')
    parser.add_argument('--out', default='work_dirs/full_onnx/'
                                        'lanesegnet_r18_random_end2end.onnx')
    parser.add_argument('--img-h', type=int, default=256)
    parser.add_argument('--img-w', type=int, default=704)
    parser.add_argument('--num-cams', type=int, default=7)
    parser.add_argument('--opset', type=int, default=16)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--weight-std', type=float, default=0.02)
    parser.add_argument('--target', default='qc8775',
                        choices=['j6b', 'm57', 'qc8775'])
    parser.add_argument('--deploy-fuse', action='store_true',
                        help='fold view-transform Conv+BN and decoder '
                             'PreLinearNorm before export')
    parser.add_argument('--skip-check', action='store_true')
    args = parser.parse_args()

    import numpy as np
    import torch
    import torch.nn as nn
    import onnx
    from mmcv import Config
    from mmdet3d.models import build_model

    from tools.export_edge_onnx import (audit_onnx, infer_and_enforce_shapes,
                                    optimize_onnx, replace_pow_square)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    cfg = Config.fromfile(args.config)
    bc = cfg.model.get('bev_constructor', None)
    _require(bc is not None and bc.get('type') == 'SimpleBEVConstructer',
             'this exporter targets SimpleBEVConstructer, got %r'
             % (None if bc is None else bc.get('type'),))
    model = build_model(cfg.model, train_cfg=cfg.get('train_cfg'),
                        test_cfg=cfg.get('test_cfg'))
    if args.load_from is not None:
        state = _checkpoint_state(args.load_from)
        missing, unexpected = model.load_state_dict(state, strict=False)
        print('checkpoint: %d missing, %d unexpected'
              % (len(missing), len(unexpected)))
    else:
        _randomise_parameters(model, args.weight_std)
    model.eval()

    if args.deploy_fuse:
        if hasattr(model.bev_constructor, 'deploy_fuse'):
            model.bev_constructor.deploy_fuse()
        if hasattr(model.pts_bbox_head.transformer.decoder, 'deploy_fuse'):
            model.pts_bbox_head.transformer.decoder.deploy_fuse()
        if hasattr(model.pts_bbox_head, 'deploy_fuse'):
            model.pts_bbox_head.deploy_fuse()

    class _End2End(nn.Module):
        def __init__(self, detector):
            super().__init__()
            self.detector = detector

        def forward(self, img, bev_grid):
            # 4-D (N,3,H,W) input: explicit B=1, no 5-D view/queue reshapes.
            feats = self.detector.img_backbone(img)
            if isinstance(feats, dict):
                feats = list(feats.values())
            if self.detector.with_img_neck:
                feats = self.detector.img_neck(feats)

            # BEV 的烘焙 LUT 作为外部输入，而不是图内 initializer。
            bev = self.detector.bev_constructor(
                feats, img_metas=None, prev_bev=None, bev_grid=bev_grid)
            head = self.detector.pts_bbox_head
            # One decoder layer is all the deployment graph needs; return flat
            # tensors instead of the stack-then-Gather(-1) test contract.
            head.deploy_flat = True
            # decoder 也只返回最后一层，避免 (L,B,Q,P,D) 的 rank-5 参考点。
            head.transformer.decoder.deploy_flat = True
            outs = head(feats, bev, img_metas=None)

            cls_prob = outs['all_cls_scores'].sigmoid()
            lane_coords = outs['all_lanes_preds']
            left_prob = outs['all_lanes_left_type'].sigmoid()
            right_prob = outs['all_lanes_right_type'].sigmoid()

            # pred_mask is False in the baseline config, but the mask head is
            # trained; expose its last-layer logits as a probability map.
            mask_prob = head._forward_mask_head(
                outs['history_states'], bev, -1).sigmoid()

            lclc = self.detector.lclc_head
            lane_pts = lclc.endpoints_from_preds(outs['all_lanes_preds'])
            lsls_adj = lclc.forward_adjacency(
                outs['history_states'], lane_pts)
            return cls_prob, lane_coords, mask_prob, left_prob, right_prob, lsls_adj

    wrapper = _End2End(model).eval()
    out_abs = os.path.abspath(args.out)
    os.makedirs(os.path.dirname(out_abs) or '.', exist_ok=True)

    # Export to a local temp file first. The mounted workspace can briefly
    # refuse open() on a just-written large ONNX file.
    tmp_path = tempfile.mktemp(suffix='.onnx')
    dummy = torch.randn(args.num_cams, 3, args.img_h, args.img_w)
    # 外部 LUT 由 --grid/--meta/--lidar2img 生成，不依赖模型内静态路径。
    grid0 = torch.from_numpy(_load_export_grid(args, args.num_cams)).clone()
    output_names = ['cls_prob', 'lane_coords', 'mask_prob',
                    'left_type_prob', 'right_type_prob', 'lsls_adj']
    with torch.no_grad():
        torch.onnx.export(
            wrapper, (dummy, grid0), tmp_path,
            input_names=['img', 'bev_grid'],
            output_names=output_names,
            opset_version=args.opset, do_constant_folding=True,
            dynamic_axes=None)

    for _ in range(100):
        if os.path.exists(tmp_path) and os.path.getsize(tmp_path) > 0:
            break
        time.sleep(0.1)

    onnx_model = onnx.load(tmp_path)
    n_identity = _strip_identity(onnx_model.graph)
    n_constant = _constant_nodes_to_initializers(onnx_model.graph)
    n_cos = _constant_of_shape_to_initializer(onnx_model.graph)
    if n_identity or n_constant or n_cos:
        onnx.checker.check_model(onnx_model)
        onnx.save(onnx_model, tmp_path)
    onnx_model = onnx.load(tmp_path)
    onnx.checker.check_model(onnx_model)
    _, n_pow = replace_pow_square(tmp_path)
    n_fused = optimize_onnx(tmp_path)
    shape_report = infer_and_enforce_shapes(
        tmp_path, max_rank=4, fail_on_unranked=True)
    report = audit_onnx(tmp_path, target=args.target)
    onnx_model = onnx.load(tmp_path)
    rank_gt4 = len(shape_report['bad'])
    unranked = len(shape_report['unranked'])

    if not args.skip_check:
        import onnxruntime as ort
        torch.manual_seed(args.seed + 1)
        img = torch.randn(args.num_cams, 3, args.img_h, args.img_w)
        sess = ort.InferenceSession(tmp_path, providers=['CPUExecutionProvider'])
        ort_outs = sess.run(None, {'img': img.numpy(),
                                   'bev_grid': grid0.numpy()})
        with torch.no_grad():
            ref_outs = wrapper(img, grid0)
        # lane_coords is in metres over the full BEV span; 2 mm is the same
        # relative tolerance as 2e-5 on the normalised coordinate. The other
        # outputs are probabilities and use the module-export tolerance.
        tolerances = {name: 2e-4 for name in output_names}
        tolerances['lane_coords'] = 2e-3
        for name, got, ref in zip(output_names, ort_outs, ref_outs):
            diff = float(np.abs(got - ref.detach().cpu().numpy()).max())
            atol = tolerances[name]
            print('  %-16s shape %-28s ORT max|diff| = %.3e (atol %.1e) %s'
                  % (name, tuple(ref.shape), diff, atol,
                     'PASS' if diff <= atol else 'FAIL'))
            if diff > atol:
                raise SystemExit('%s ORT parity failed (max|d|=%.3e)'
                                 % (name, diff))

    shutil.copy(tmp_path, out_abs)
    try:
        os.unlink(tmp_path)
    except OSError:
        pass

    meta = dict(
        config=args.config,
        target=args.target,
        weights='random' if args.load_from is None else args.load_from,
        seed=args.seed,
        input=dict(name='img', shape=[args.num_cams, 3, args.img_h,
                                       args.img_w]),
        aux_inputs=dict(bev_grid=list(grid0.shape)),
        outputs=output_names,
        nodes=len(onnx_model.graph.node),
        initializer_bytes=sum(
            len(onnx_model.graph.initializer[i].raw_data)
            for i in range(len(onnx_model.graph.initializer))),
        rank_gt4=rank_gt4,
        unranked=unranked,
        fused_nodes=n_fused,
        shape_inference_strict=shape_report['strict'],
        pow_to_mul=n_pow,
        identity_removed=n_identity,
        constant_nodes_to_initializers=n_constant,
        constant_of_shape_folded=n_cos,
        op_hist=report['hist'],
        blocked=report['blocked'],
    )
    with open(out_abs + '.json', 'w') as f:
        json.dump(meta, f, indent=2, sort_keys=True)

    print('\nwrote %s' % out_abs)
    print('  nodes=%d, rank>4=%d, unranked=%d, fused=%d, Pow->Mul=%d, '
          'blocked=%r'
          % (meta['nodes'], rank_gt4, unranked, n_fused, n_pow,
             report['blocked']))
    return 0


if __name__ == '__main__':
    sys.exit(main())
