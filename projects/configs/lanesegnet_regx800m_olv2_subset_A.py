#---------------------------------------------------------------------------------------#
# LaneSegNet: Map Learning with Lane Segment Perception for Autonomous Driving          #
# Source code: https://github.com/OpenDriveLab/LaneSegNet                               #
# Copyright (c) OpenDriveLab. All rights reserved.                                      #
#---------------------------------------------------------------------------------------#
"""Hardware-friendly LaneSegNet (RegNet_X_800MF + single-scale PAFPN + PreLinearNorm).

This is the only config in the fork. It is the baseline for every tool in
``tools/`` and for the ONNX export.

Design in one paragraph
-----------------------
RegNet_X_800MF produces stride 8/16/32 features; ``SingleScalePAFPN`` fuses them into
one stride-8 map; ``SimpleBEVConstructer`` samples that map with a
3D->2D lookup table built by the loader per sample (or one fallback LUT); the 3-layer ``NPULaneDecoder``
reads 12 anchors per query with native ``F.grid_sample`` and refines 8 lane
points with a bounded update; ``LaneSegHead`` predicts class, geometry, line
type and instance mask; ``GatedRelationshipHead`` predicts lane-to-lane
topology with a bilinear form times a distance gate.

Three details that must stay aligned with the bake:

* ``align_corners=False`` on the anchor sampler. Metric anchor coordinates are
  ratios of the BEV range; ``True`` shifts every sample by half a BEV cell.
* ``SimpleBEVConstructer`` feeds the LUT directly to the native GridSample
  texture/bilinear unit (J6B / M57 / QC8775). Multi-camera overlap uses MAX
  (the ReLU feature + zero padding makes a validity mask unnecessary); the
  export graph exposes the LUT as the ``bev_grid`` input. Training/validation
  build `bev_grid` per sample in the loader (or exporter); there is no global
  static grid buffer in the model.
* The backbone/neck reduce the view-transform input to one stride-8 map, so the
  baked LUT must be produced on that grid::

    python tools/bake_bev_grid.py --meta work_dirs/img_metas_sample.pkl \
        --out work_dirs/bev_grid_olv2_nz2_256x704_s8.npz --num-z 2 --stride 8

Dataset, assigner and losses follow upstream LaneSegNet. Norms/losses that
would require an unsupported NPU operator are replaced by their static-affine
equivalents; those substitutions are semantic changes and require training from
scratch (see ``docs/PROJECT_STATUS.md``).
"""

custom_imports = dict(imports=['projects.lanesegnet'])

# --------------------------------------------------------------------------- #
# Shared constants
# --------------------------------------------------------------------------- #
point_cloud_range = [-51.2, -25.6, -2.3, 51.2, 25.6, 1.7]
img_norm_cfg = dict(
    mean=[123.675, 116.28, 103.53], std=[58.395, 57.12, 57.375], to_rgb=True)
class_names = ['lane_segment', 'ped_crossing']
input_modality = dict(use_lidar=False, use_camera=True, use_radar=False,
                      use_map=False, use_external=False)
num_cams = 7
cam_names = (
    'ring_front_center', 'ring_front_left', 'ring_front_right',
    'ring_rear_left', 'ring_rear_right', 'ring_side_left', 'ring_side_right')
pts_dim = 3
dataset_type = 'OpenLaneV2_subset_A_LaneSegNet_Dataset'
data_root = 'data/OpenLane-V2/'

# 每条车道线（中心/左/右）统一重采样成 8 个点。
para_method = 'fix_pts_interp'
method_para = dict(n_points=8)
code_size = 3 * method_para['n_points'] * pts_dim       # 3 条线 x 8 点 x xyz

_dim_ = 128
bev_h_ = 64
bev_w_ = 128
_num_z_ = 2
# 固定图像输入；nuScenes 常用 256x704。
img_h_ = 256
img_w_ = 704
# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #
model = dict(
    type='LaneSegNet',
    # torchvision RegNet_X_800MF，取 stride 8/16/32 三级；冻结 stem+stage0，
    # BN 使用 running stats
    img_backbone=dict(
        type='TorchvisionRegNet',
        arch='regnet_x_800mf',
        out_indices=(1, 2, 3),
        frozen_stages=1,
        norm_eval=True,
        pretrained=True),
    # 三级 -> 单个 stride-8 输出，后续只有一条采样路径。
    img_neck=dict(
        type='SingleScalePAFPN',
        in_channels=[128, 288, 672],
        out_channel=_dim_),
    # 逐样本 LUT + 原生双线性采样；LUT 由 loader/导出器输入。
    bev_constructor=dict(
        type='SimpleBEVConstructer',
        num_cams=num_cams,
        num_z=_num_z_,
        embed_dims=_dim_,
        in_channels=_dim_,
        mid_channels=64,
        bev_h=bev_h_,
        bev_w=bev_w_,
        input_size=(img_h_, img_w_),
        stride=8,
        cam_names=cam_names,
        # 仅保留硬件友好的 sum / max。
        fusion_mode='max'),
    lane_head=dict(
        type='LaneSegHead',
        num_classes=len(class_names),
        num_lane_type_classes=3,
        in_channels=_dim_,
        num_query=40,
        bev_h=bev_h_,
        bev_w=bev_w_,
        pc_range=point_cloud_range,
        pts_dim=pts_dim,
        sync_cls_avg_factor=False, # 是否使用全局分类（和线型）损失的归一化分母
        with_box_refine=True,
        code_size=code_size,
        code_weights=[1.0 for _ in range(code_size)],
        transformer=dict(
            type='NPULaneSegTransformer',
            embed_dims=_dim_,
            points_num=method_para['n_points'],
            pts_dim=pts_dim,
            # 25 current + 15 temporal; first frame passes temporal_valid=0.
            temporal=dict(
                num_current=25,
                num_temporal=15,
                pc_range=point_cloud_range),
            decoder=dict(
                type='NPULaneDecoder',
                num_layers=3,
                embed_dims=_dim_,
                # 取中心线第 0/2/4/6 点，共 4 个；再复制成中心/左/右 12 个锚点。
                sample_idx=[0, 2, 4, 6],
                # 线性注意力把 q/k 降到 32 维（避免 Q x Q 分数矩阵）。
                low_rank_dim=32,
                bev_h=bev_h_,
                bev_w=bev_w_,
                align_corners=False,
                max_delta=0.2,
                # 边界保留 1e-3 的梯度窗口，否则夹到 0/1 的点再也出不来。
                residual_margin=1e-3,
                pc_range=point_cloud_range,
                pts_dim=pts_dim)),

        # 输出已经是米制坐标；coder 只做 sigmoid/argmax。
        bbox_coder=dict(type='LaneSegmentPseudoCoder'),
        loss_cls=dict(type='FocalLoss', use_sigmoid=True, gamma=2.0,
                      alpha=0.25, loss_weight=1.5),
        loss_bbox=dict(type='L1Loss', loss_weight=0.025),
        loss_lane_type=dict(type='CrossEntropyLoss', use_sigmoid=True,
                            loss_weight=0.1),
        loss_mask=dict(type='CrossEntropyLoss', use_sigmoid=True,
                       reduction='mean', loss_weight=3.0),
        loss_dice=dict(type='DiceLoss', use_sigmoid=True, activate=True,
                       reduction='mean', naive_dice=True, eps=1.0,
                       loss_weight=3.0)),

    # 稠密 Q x Q 双线性 + 距离门；无 NonZero / Sqrt。
    lclc_head=dict(
        type='GatedRelationshipHead',
        in_channels_o1=_dim_,
        in_channels_o2=_dim_,
        dist_threshold=8.0,
        # 直接训练 gt_adj；旧上游的 1-target 语义已废弃。
        complement_target=False,
        num_points=method_para['n_points'],
        pts_dim=pts_dim,
        rank=64,
        tail_hidden=128,
        pair_rank=64,
        pair_hidden=64,
        loss_rel=dict(type='FocalLoss', use_sigmoid=True, gamma=2.0,
                      alpha=0.25, loss_weight=5)),

    # Hungarian 匹配：分类/坐标/实例 mask 的代价权重与对应 loss 权重一致。
    train_cfg=dict(
        lane=dict(
            assigner=dict(
                type='LaneSegmentHungarianAssigner3D',
                cls_cost=dict(type='FocalLossCost', weight=1.5),
                reg_cost=dict(type='LaneL1Cost', weight=0.025),
                mask_cost=dict(type='CrossEntropyLossCost', weight=3.0,
                               use_sigmoid=True),
                dice_cost=dict(type='DiceCost', weight=3.0, pred_act=False,
                               eps=1.0)))))

# --------------------------------------------------------------------------- #
# Data pipelines
# --------------------------------------------------------------------------- #
# 固定管线：裁剪前视 -> letterbox 256x704（等比缩放，高裁上/矮补下）-> 归一化 -> pad(32)。
# 这些操作是常数；loader 可按样本生成 LUT，静态 LUT 仅作 fallback。
train_pipeline = [
    dict(type='CustomLoadMultiViewImageFromFiles', to_float32=True),
    dict(type='LoadAnnotations3DLaneSegment', with_lane_3d=True,
         with_lane_label_3d=True, with_lane_adj=True, with_lane_type=True,
         with_bbox=False, with_label=False, with_lane_lste_adj=False),
    dict(type='PhotoMetricDistortionMultiViewImage'),
    dict(type='CropFrontViewImageForAv2'),
    dict(type='ResizeMultiViewImage', height=img_h_, width=img_w_),
    dict(type='NormalizeMultiviewImage', **img_norm_cfg),
    dict(type='PadMultiViewImageSame2Max', size_divisor=32),
    # Loader 按样本的分辨率/标定/增强实时构建 LUT；模型不再持有全局静态 grid。
    dict(type='BuildBEVGrid', pc_range=point_cloud_range,
         bev_h=bev_h_, bev_w=bev_w_, num_z=_num_z_, stride=8,
         cam_names=cam_names),
    dict(type='GridMaskMultiViewImage'),
    # 把每条线重采样成 8 个米制点，并渲染 64x128 的实例 mask。
    dict(type='LaneSegmentParameterize3D', method=para_method,
         method_para=method_para),
    dict(type='GenerateLaneSegmentMask', points_num=method_para['n_points'],
         bev_h=bev_h_, bev_w=bev_w_),
    dict(type='CustomFormatBundle3DLane', class_names=class_names),
    dict(type='CustomCollect3D', keys=[
        'img', 'gt_lanes_3d', 'gt_lane_labels_3d', 'gt_lane_adj',
        'gt_instance_masks', 'gt_lane_left_type', 'gt_lane_right_type',
        'bev_grid', 'ego_motion_mat', 'ego_motion_mats'])]

# 测试不做光度/GridMask 增强，其余几何管线与训练一致。
test_pipeline = [
    dict(type='CustomLoadMultiViewImageFromFiles', to_float32=True),
    dict(type='CropFrontViewImageForAv2'),
    dict(type='ResizeMultiViewImage', height=img_h_, width=img_w_),
    dict(type='NormalizeMultiviewImage', **img_norm_cfg),
    dict(type='PadMultiViewImageSame2Max', size_divisor=32),
    dict(type='BuildBEVGrid', pc_range=point_cloud_range,
         bev_h=bev_h_, bev_w=bev_w_, num_z=_num_z_, stride=8,
         cam_names=cam_names),
    dict(type='CustomFormatBundle3DLane', class_names=class_names),
    dict(type='CustomCollect3D', keys=['img', 'bev_grid', 'ego_motion_mat', 'ego_motion_mats'])]

data = dict(
    samples_per_gpu=1,
    workers_per_gpu=8,
    train=dict(type=dataset_type, data_root=data_root,
               ann_file=data_root + 'data_dict_subset_A_train_lanesegnet.pkl',
               queue_length=3,
               pipeline=train_pipeline, classes=class_names,
               modality=input_modality, split='train',
               filter_map_change=True, points_num=method_para['n_points'],
               test_mode=False),
    val=dict(type=dataset_type, data_root=data_root,
             ann_file=data_root + 'data_dict_subset_A_val_lanesegnet.pkl',
             pipeline=test_pipeline, classes=class_names,
             modality=input_modality, split='val',
             points_num=method_para['n_points'], test_mode=True),
    test=dict(type=dataset_type, data_root=data_root,
              ann_file=data_root + 'data_dict_subset_A_val_lanesegnet.pkl',
              pipeline=test_pipeline, classes=class_names,
              modality=input_modality, split='val',
              points_num=method_para['n_points'], test_mode=True))

# --------------------------------------------------------------------------- #
# Schedule (only values consumed by tools/train.py and mmcv runners)
# --------------------------------------------------------------------------- #
optimizer = dict(
    type='AdamW', lr=2e-4,
    paramwise_cfg=dict(custom_keys={'img_backbone': dict(lr_mult=0.1)}),
    weight_decay=0.01)
optimizer_config = dict(grad_clip=dict(max_norm=35, norm_type=2))
lr_config = dict(policy='CosineAnnealing', warmup='linear',
                 warmup_iters=500, warmup_ratio=1.0 / 3,
                 min_lr_ratio=1e-3)
total_epochs = 30
evaluation = dict(interval=10, pipeline=test_pipeline)
runner = dict(type='EpochBasedRunner', max_epochs=total_epochs)
log_config = dict(interval=50, hooks=[dict(type='TextLoggerHook'),
                                      dict(type='TensorboardLoggerHook')])
checkpoint_config = dict(interval=1, max_keep_ckpts=1)
auto_scale_lr = dict(base_batch_size=8)
