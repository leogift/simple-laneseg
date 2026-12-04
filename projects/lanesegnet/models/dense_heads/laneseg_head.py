#---------------------------------------------------------------------------------------#
# LaneSegNet: Map Learning with Lane Segment Perception for Autonomous Driving          #
# Source code: https://github.com/OpenDriveLab/LaneSegNet                               #
# Copyright (c) OpenDriveLab. All rights reserved.                                      #
#---------------------------------------------------------------------------------------#

import copy

import torch
import torch.nn as nn
import torch.nn.functional as F
import mmcv
from mmcv.cnn import Linear, build_activation_layer
from mmcv.runner import auto_fp16, force_fp32
from mmcv.utils import TORCH_VERSION, digit_version
from mmdet.core import build_assigner, build_sampler, multi_apply, reduce_mean
from mmcv.runner import auto_fp16
from mmdet.models.builder import HEADS, build_loss
from mmdet.models.utils import build_transformer
from ..modules.pre_linear_norm import PreLinearNorm, fuse_prelinearnorm
from ..modules.residual_update import lane_coord_update
from mmdet3d.core.bbox.coders import build_bbox_coder
from mmdet.models.dense_heads import AnchorFreeHead


def _nan_to_num(x):
    """MPS-safe scalar nan/inf guard.

    ``torch.nan_to_num`` has no MPS kernel in several torch versions. The two
    arithmetic ops below are supported everywhere and keep the autograd graph.
    """
    if x.device.type == 'mps':
        x = torch.where(x == x, x, torch.zeros_like(x))
        return torch.clamp(x, -1e4, 1e4)
    return torch.nan_to_num(x)


@HEADS.register_module()
class LaneSegHead(AnchorFreeHead):

    def __init__(self,
                 num_classes,
                 in_channels,
                 num_query=200,
                 with_box_refine=False,
                 transformer=None,
                 bbox_coder=None,
                 num_reg_fcs=2,
                 code_weights=None,
                 bev_h=30,
                 bev_w=30,
                 pc_range=None,
                 pts_dim=3,
                 sync_cls_avg_factor=False,
                 num_lane_type_classes=3,
                 loss_cls=dict(
                     type='CrossEntropyLoss',
                     bg_cls_weight=0.1,
                     use_sigmoid=False,
                     loss_weight=1.0,
                     class_weight=1.0),
                 loss_bbox=dict(type='L1Loss', loss_weight=5.0),
                 loss_mask=dict(type='CrossEntropyLoss', loss_weight=3.0),
                 loss_dice=dict(type='DiceLoss', loss_weight=3.0),
                 loss_lane_type=dict(
                     type='CrossEntropyLoss',
                     use_sigmoid=True,
                     loss_weight=1.0),
                 train_cfg=None,
                 init_cfg=None,
                 pred_mask=False,
                 residual_alpha=None,
                 residual_margin=None,
                 **kwargs):
        # NOTE here use `AnchorFreeHead` instead of `TransformerHead`,
        # since it brings inconvenience when the initialization of
        # `AnchorFreeHead` is called.
        super(AnchorFreeHead, self).__init__(init_cfg)
        self.bg_cls_weight = 0
        self.sync_cls_avg_factor = sync_cls_avg_factor
        if train_cfg:
            assert 'assigner' in train_cfg, 'assigner should be provided '\
                'when train_cfg is set.'
            assigner = train_cfg['assigner']
            assert loss_cls['loss_weight'] == assigner['cls_cost']['weight'], \
                'The classification weight for loss and matcher should be' \
                'exactly the same.'
            assert loss_bbox['loss_weight'] == assigner['reg_cost'][
                'weight'], 'The regression L1 weight for loss and matcher ' \
                'should be exactly the same.'

            self.assigner = build_assigner(assigner)
            # DETR sampling=False, so use PseudoSampler
            sampler_cfg = dict(type='PseudoSampler')
            self.sampler = build_sampler(sampler_cfg, context=self)
        self.num_query = num_query
        # The temporal manager splits the query tensor; a mismatch is a silent
        # shape error at runtime.  Fail during construction instead.
        _tcfg = transformer.get('temporal') if transformer else None
        if _tcfg is not None:
            _ncur = int(_tcfg.get('num_current', 0))
            _ntmp = int(_tcfg.get('num_temporal', 0))
            if _ncur + _ntmp != int(num_query):
                raise ValueError(
                    'temporal num_current+num_temporal (%d+%d) must equal '
                    'num_query (%d)' % (_ncur, _ntmp, num_query))
        self.num_classes = num_classes
        self.in_channels = in_channels
        self.train_cfg = train_cfg
        self.fp16_enabled = False
        self.loss_cls = build_loss(loss_cls)
        self.loss_bbox = build_loss(loss_bbox)
        self.loss_lane_type = build_loss(loss_lane_type)
        self.loss_mask = build_loss(loss_mask)
        self.loss_dice = build_loss(loss_dice)
        self.pred_mask = pred_mask
        # 部署导出器会把它置 True：直接返回最后一层的张量，省掉
        # stack 后再取 [-1] 的 Gather。训练 / 常规测试保持堆叠契约。
        self.deploy_flat = False

        if self.loss_cls.use_sigmoid:
            self.cls_out_channels = num_classes
        else:
            self.cls_out_channels = num_classes + 1
        
        if loss_lane_type.use_sigmoid:
            self.cls_lane_type_out_channels = num_lane_type_classes
        else:
            self.cls_lane_type_out_channels = num_lane_type_classes + 1

        self.act_cfg = transformer.get('act_cfg',
                                       dict(type='ReLU', inplace=True))
        self.activate = build_activation_layer(self.act_cfg)
        self.transformer = build_transformer(transformer)
        self.embed_dims = self.transformer.embed_dims

        # Cascade coordinate parameterisation: the edge decoder always uses
        # the bounded update. Alpha/margin come from the decoder defaults.
        decoder = getattr(self.transformer, 'decoder', None)
        self.residual_alpha = (residual_alpha if residual_alpha is not None
                               else getattr(decoder, 'residual_alpha', 0.2))
        self.residual_margin = (residual_margin if residual_margin is not None
                                else getattr(decoder, 'residual_margin', 1e-3))

        self.bev_h = bev_h
        self.bev_w = bev_w
        self.fp16_enabled = False

        assert pts_dim in (2, 3)
        self.pts_dim = pts_dim

        # 基线配置为 True：解码器每层都回归坐标，辅助损失逐层监督。
        self.with_box_refine = with_box_refine

        if 'code_size' in kwargs:
            self.code_size = kwargs['code_size']
        else:
            self.code_size = pts_dim * 30
        # Centreline point count, derived from the regression width. Kept as a
        # plain int so the two `view(...)` calls in forward can be static: a
        # `-1` makes the ONNX tracer emit Shape -> Gather -> Concat -> Reshape
        # for every such view, which is what the op audit flagged.
        self.num_pts = self.code_size // (3 * self.pts_dim)
        if code_weights is not None:
            self.code_weights = code_weights
        else:
            self.code_weights = [1.0, ] * self.code_size
        self.code_weights = nn.Parameter(torch.tensor(
            self.code_weights, requires_grad=False), requires_grad=False)
        self.gt_c_save = self.code_size

        self.bbox_coder = build_bbox_coder(bbox_coder)
        self.pc_range = pc_range
        if pc_range is not None:
            # Static broadcast affine for normalised -> metric coordinates.
            # Avoids clone + per-channel slice assignment (ScatterND).
            scale = [pc_range[3] - pc_range[0],
                     pc_range[4] - pc_range[1],
                     pc_range[5] - pc_range[2]][:self.pts_dim]
            offset = [pc_range[0], pc_range[1], pc_range[2]][:self.pts_dim]
            self.register_buffer('pc_scale',
                                 torch.tensor(scale, dtype=torch.float32),
                                 persistent=False)
            self.register_buffer('pc_offset',
                                 torch.tensor(offset, dtype=torch.float32),
                                 persistent=False)
        self.num_reg_fcs = num_reg_fcs
        self.num_lane_type_classes = num_lane_type_classes
        self._init_layers()

    def _init_layers(self):
        def _classification_branch(out_channels):
            """Classification MLP, pre-norm so the norm can be folded away.

            The norm sits *before* the Linear it belongs to, so at deploy time
            ``deploy_fuse()`` folds its static per-channel affine into that Linear and
            the exported graph has no LayerNorm/ReduceMean/Sqrt node left.

            **This is a real semantics change, not a refactor.** The old branch
            normalised *per token* over the 256 channels (``nn.LayerNorm``); the
            replacement normalises *per channel* over all (batch x token) positions and
            freezes the statistics into an affine at eval -- the same trade the decoder
            layer already makes. Pre-norm vs post-norm also changes where the residual
            scale sits. A checkpoint trained with ``norm='layer'`` does not transfer; the
            head needs a retrain (or at least a long fine-tune).

            ``norm='layer'`` keeps the upstream post-norm order
            (``Linear -> LayerNorm -> ReLU``) for reproducing old checkpoints. It is
            **not** foldable: post-norm statistics depend on the Linear output, so the
            nodes stay in the graph. Switching between the two changes the branch
            topology and therefore needs a retrain or a fresh fine-tune.
            """
            layers = []
            for _ in range(self.num_reg_fcs):
                layers.append(PreLinearNorm(self.embed_dims))
                layers.append(Linear(self.embed_dims, self.embed_dims))
                layers.append(nn.ReLU(inplace=True))
            layers.append(Linear(self.embed_dims, out_channels))
            return nn.Sequential(*layers)

        fc_cls = _classification_branch(self.cls_out_channels)

        reg_branch = []
        for _ in range(self.num_reg_fcs):
            reg_branch.append(Linear(self.embed_dims, self.embed_dims))
            reg_branch.append(nn.ReLU())
        reg_branch.append(Linear(self.embed_dims, self.code_size // 3))
        reg_branch = nn.Sequential(*reg_branch)

        reg_branch_offset = []
        for _ in range(self.num_reg_fcs):
            reg_branch_offset.append(Linear(self.embed_dims, self.embed_dims))
            reg_branch_offset.append(nn.ReLU())
        reg_branch_offset.append(Linear(self.embed_dims, self.code_size // 3))
        reg_branch_offset = nn.Sequential(*reg_branch_offset)

        def _get_clones(module, N):
            return nn.ModuleList([copy.deepcopy(module) for i in range(N)])

        self.query_embedding = nn.Embedding(self.num_query, self.embed_dims * 2)

        fc_cls_left_type = _classification_branch(self.cls_lane_type_out_channels)

        fc_cls_right_type = _classification_branch(self.cls_lane_type_out_channels)

        mask_branch = nn.Sequential(
            nn.Linear(self.embed_dims, self.embed_dims), nn.ReLU(inplace=True),
            nn.Linear(self.embed_dims, self.embed_dims), nn.ReLU(inplace=True),
            nn.Linear(self.embed_dims, self.embed_dims))

        # 每个解码层一套独立的分类/回归/分割分支，参数用 deepcopy 隔离。
        num_pred = self.transformer.decoder.num_layers
        self.cls_branches = _get_clones(fc_cls, num_pred)
        self.reg_branches = _get_clones(reg_branch, num_pred)
        self.reg_branches_offset = _get_clones(reg_branch_offset, num_pred)
        self.cls_left_type_branches = _get_clones(fc_cls_left_type, num_pred)
        self.cls_right_type_branches = _get_clones(fc_cls_right_type, num_pred)
        self.mask_embed = _get_clones(mask_branch, num_pred)

    def deploy_fuse(self):
        """Fold every classification-branch ``PreLinearNorm`` into the following ``Linear``.

        Exact for the eval path: ``PreLinearNorm`` reduces to ``x * scale + shift``
        (per channel), so ``Linear(scale * x + shift) == Linear_fused(x)`` with
        ``W' = W * scale`` and ``b' = W @ shift + b`` -- the same
        :func:`fuse_prelinearnorm` used by the decoder layer.

        Every decoder layer owns its own branch modules, so each ``PreLinearNorm``
        is reached exactly once. Returns ``self`` for chaining.
        """
        self.eval()
        folded = set()
        for branch_list in (self.cls_branches, self.cls_left_type_branches,
                            self.cls_right_type_branches):
            for fc in branch_list:
                for i, m in enumerate(fc):
                    if not isinstance(m, PreLinearNorm) or id(m) in folded:
                        continue
                    nxt = fc[i + 1] if i + 1 < len(fc) else None
                    if not isinstance(nxt, Linear):
                        raise RuntimeError(
                            'pre-norm %d in a classification branch is not followed by '
                            'a Linear; deploy_fuse only knows how to fold that case' % i)
                    m.freeze()
                    fuse_prelinearnorm(m, nxt)
                    fc[i] = nn.Identity()
                    folded.add(id(m))
        return self

    def _coord_update(self, reference, delta):
        """One cascade step of the lane-point refinement.

        ``reference`` is the *raw* normalised coordinate, not a logit.
        """
        return lane_coord_update(reference, delta,
                                 alpha=self.residual_alpha,
                                 margin=self.residual_margin)

    def _forward_mask_head(self, output, bev_feats, lvl):
        # shape (bs, num_query, embed_dims)
        bev_feats = bev_feats.view([bev_feats.shape[0], self.bev_h, self.bev_w, self.embed_dims])
        bev_feats = bev_feats.permute(0, 3, 1, 2).contiguous()
        mask_embed = self.mask_embed[lvl](output)
        # ``torch.einsum`` is not implemented on MPS in every torch version.
        # (B,Q,C) @ (B,C,HW) -> (B,Q,HW) -> (B,Q,H,W).
        b, q, _ = mask_embed.shape
        # Explicit H*W keeps the export reshape static; flatten(2) otherwise
        # emits Shape -> Slice -> Concat -> Reshape on the ONNX graph.
        outputs_mask = torch.matmul(
            mask_embed,
            bev_feats.reshape(b, self.embed_dims, self.bev_h * self.bev_w))
        return outputs_mask.view(b, q, self.bev_h, self.bev_w)

    @auto_fp16(apply_to=('mlvl_feats'))
    def forward(self, mlvl_feats, bev_feats, img_metas, **kwargs):
        """Forward function.
        Args:
            mlvl_feats (tuple[Tensor]): Features from the upstream
                network, each is a 5D-tensor with shape
                (B, N, C, H, W).
            prev_bev: previous bev featues
            only_bev: only compute BEV features with encoder. 
        Returns:
            all_cls_scores (Tensor): Outputs from the classification head, \
                shape [nb_dec, bs, num_query, cls_out_channels]. Note \
                cls_out_channels should includes background.
            all_lanes_preds (Tensor): Sigmoid outputs from the regression \
                head with normalized coordinate format (cx, cy, w, l, cz, h, theta, vx, vy). \
                Shape [nb_dec, bs, num_query, 99].
            all_mask_preds (Tensor): Sigmoid outputs from the segmentation \
                head with normalized value in the range of [0,1].
                Shape []
        """
        dtype = mlvl_feats[0].dtype
        object_query_embeds = self.query_embedding.weight.to(dtype)
        outputs = self.transformer(
            mlvl_feats,
            bev_feats,
            object_query_embeds,
            bev_h=self.bev_h,
            bev_w=self.bev_w,
            reg_branches=(self.reg_branches, self.reg_branches_offset) if self.with_box_refine else None,  # noqa:E501
            cls_branches=None,
            img_metas=img_metas,
            **kwargs
        )
        
        hs, init_reference, inter_references = outputs
        # 训练/普通 test: (L,Q,B,C)；导出 deploy_flat: (Q,B,C)。
        if hs.dim() == 4:
            # head 分支统一用 (B,Q,C)，交换 Q/B 两维。
            hs = hs.permute(0, 2, 1, 3)
            # 用 1-wide Slice + Squeeze 取最后一层，替代 Gather(-1)。
            last_hs = hs[-1:].squeeze(0)          # (B,Q,C)
            last_ref = inter_references[-1:].squeeze(0)
        else:
            # 导出路径：decoder 已只返回最后一层，不再堆叠。
            last_hs = hs.permute(1, 0, 2)        # (B,Q,C)
            last_ref = inter_references          # (B,Q,P,D)

        if not self.training:
            reference = last_ref
            assert reference.shape[-1] == self.pts_dim

            outputs_class = self.cls_branches[-1](last_hs)
            output_left_type = self.cls_left_type_branches[-1](last_hs)
            output_right_type = self.cls_right_type_branches[-1](last_hs)

            # The decoder already applied the last layer's residual to
            # `last_ref`. Re-running reg_branches[-1] here would apply that
            # residual a second time and make eval coordinates differ from the
            # training path (which uses inter_references[-2] + one update).
            # Use the decoder's final reference directly.
            tmp = reference
            bs, num_query = tmp.shape[:2]
            tmp = tmp.reshape(bs, num_query, self.num_pts, self.pts_dim)

            # Broadcast Mul+Add; no clone / slice assignment (ScatterND).
            coord = tmp * self.pc_scale.to(tmp.dtype) + self.pc_offset.to(tmp.dtype)
            centerline = coord.view(bs, num_query,
                                self.num_pts * self.pts_dim).contiguous()

            offset = self.reg_branches_offset[-1](last_hs)
            left_laneline = centerline + offset
            right_laneline = centerline - offset

            # segmentation head
            if self.pred_mask:
                outputs_mask = self._forward_mask_head(last_hs, bev_feats, -1)

            coords = torch.cat([centerline, left_laneline, right_laneline], axis=-1)
            if self.deploy_flat:
                # Deployment: one layer, one tensor per output. Avoids the
                # stack-then-Gather(-1) that the normal test contract needs.
                outs = {
                    'all_cls_scores': outputs_class,
                    'all_lanes_preds': coords,
                    'all_mask_preds': outputs_mask if self.pred_mask else None,
                    'all_lanes_left_type': output_left_type,
                    'all_lanes_right_type': output_right_type,
                    'history_states': last_hs if self.deploy_flat else hs,
                    'history_refs': last_ref
                }
            else:
                outputs_classes = torch.stack([outputs_class])
                outputs_coords = torch.stack([coords])
                output_left_types = torch.stack([output_left_type])
                output_right_types = torch.stack([output_right_type])

                outs = {
                    'all_cls_scores': outputs_classes,
                    'all_lanes_preds': outputs_coords,
                    'all_mask_preds': torch.stack([outputs_mask]) if self.pred_mask else None,
                    'all_lanes_left_type': output_left_types,
                    'all_lanes_right_type': output_right_types,
                    'history_states': last_hs if self.deploy_flat else hs,
                    'history_refs': last_ref
                }

            return outs

        outputs_classes = []
        outputs_coord = []
        outputs_masks = []
        output_left_types = []
        output_right_types = []
        for lvl in range(hs.shape[0]):
            if lvl == 0:
                reference = init_reference
            else:
                reference = inter_references[lvl - 1]
            assert reference.shape[-1] == self.pts_dim

            outputs_class = self.cls_branches[lvl](hs[lvl])
            output_left_type = self.cls_left_type_branches[lvl](hs[lvl])
            output_right_type = self.cls_right_type_branches[lvl](hs[lvl])

            tmp = self.reg_branches[lvl](hs[lvl])
            bs, num_query, _ = tmp.shape
            tmp = tmp.view(bs, num_query, self.num_pts, self.pts_dim)
            tmp = self._coord_update(reference, tmp)

            # Broadcast Mul+Add; no clone / slice assignment (ScatterND).
            coord = tmp * self.pc_scale.to(tmp.dtype) + self.pc_offset.to(tmp.dtype)
            centerline = coord.view(bs, num_query,
                                self.num_pts * self.pts_dim).contiguous()

            offset = self.reg_branches_offset[lvl](hs[lvl])
            left_laneline = centerline + offset
            right_laneline = centerline - offset

            # segmentation head
            outputs_mask = self._forward_mask_head(hs[lvl], bev_feats, lvl)

            outputs_classes.append(outputs_class)
            outputs_coord.append(torch.cat([centerline, left_laneline, right_laneline], axis=-1))
            outputs_masks.append(outputs_mask)
            output_left_types.append(output_left_type)
            output_right_types.append(output_right_type)

        outputs_classes = torch.stack(outputs_classes)
        outputs_coords = torch.stack(outputs_coord)
        outputs_masks = torch.stack(outputs_masks)
        output_left_types = torch.stack(output_left_types)
        output_right_types = torch.stack(output_right_types)        

        outs = {
            'all_cls_scores': outputs_classes,
            'all_lanes_preds': outputs_coords,
            'all_mask_preds': outputs_masks,
            'all_lanes_left_type': output_left_types,
            'all_lanes_right_type': output_right_types,
            'history_states': hs,
            'history_refs': inter_references
        }

        return outs

    def _get_target_single(self,
                           cls_score,
                           lanes_pred,
                           masks_pred,
                           lanes_left_type_preds,
                           lanes_right_type_preds,
                           gt_labels,
                           gt_lanes,
                           gt_instance_masks,
                           gt_lanes_left_type, 
                           gt_lanes_right_type,
                           gt_bboxes_ignore=None):

        num_bboxes = lanes_pred.size(0)
        # assigner and sampler
        assign_result = self.assigner.assign(lanes_pred, masks_pred, cls_score, gt_lanes, 
                                             gt_instance_masks, gt_labels)

        sampling_result = self.sampler.sample(assign_result, lanes_pred, gt_lanes)

        pos_inds = sampling_result.pos_inds
        neg_inds = sampling_result.neg_inds
        pos_assigned_gt_inds = sampling_result.pos_assigned_gt_inds

        labels = gt_lanes.new_full((num_bboxes,), self.num_classes, dtype=torch.long)
        labels[pos_inds] = gt_labels[sampling_result.pos_assigned_gt_inds].long()
        label_weights = gt_lanes.new_ones(num_bboxes)

        labels_left_type = gt_lanes_left_type.new_full((num_bboxes,), self.num_lane_type_classes, dtype=torch.long)
        labels_left_type[pos_inds] = gt_lanes_left_type[sampling_result.pos_assigned_gt_inds].long()
                
        labels_right_type = gt_lanes_right_type.new_full((num_bboxes,), self.num_lane_type_classes, dtype=torch.long)
        labels_right_type[pos_inds] = gt_lanes_right_type[sampling_result.pos_assigned_gt_inds].long()
        
        # bbox targets
        gt_c = gt_lanes.shape[-1]
        if gt_c == 0:
            gt_c = self.gt_c_save
            sampling_result.pos_gt_bboxes = torch.zeros((0, gt_c)).to(sampling_result.pos_gt_bboxes.device)
        else:
            self.gt_c_save = gt_c

        bbox_targets = torch.zeros_like(lanes_pred)[..., :gt_c]
        bbox_weights = torch.zeros_like(lanes_pred)
        bbox_targets[pos_inds] = sampling_result.pos_gt_bboxes
        bbox_weights[pos_inds] = 1.0

        # mask targets
        mask_targets = gt_instance_masks[pos_assigned_gt_inds]
        mask_weights = masks_pred.new_zeros((self.num_query, ))
        mask_weights[pos_inds] = 1.0

        return (labels, label_weights, bbox_targets, bbox_weights, mask_targets, mask_weights, labels_left_type, labels_right_type,
                pos_inds, neg_inds, pos_assigned_gt_inds)

    def get_targets(self,
                    cls_scores_list,
                    lanes_preds_list,
                    masks_preds_list,
                    lanes_left_type_preds_list,
                    lanes_right_type_preds_list,
                    gt_lanes_list,
                    gt_labels_list,
                    gt_masks_list,
                    gt_lanes_left_type_list, 
                    gt_lanes_right_type_list,
                    gt_bboxes_ignore_list=None):

        assert gt_bboxes_ignore_list is None, \
            'Only supports for gt_bboxes_ignore setting to None.'
        num_imgs = len(cls_scores_list)
        gt_bboxes_ignore_list = [
            gt_bboxes_ignore_list for _ in range(num_imgs)
        ]

        (labels_list, label_weights_list, lanes_targets_list,
         lanes_weights_list, masks_targets_list, masks_weights_list, labels_left_type_list, labels_right_type_list,
         pos_inds_list, neg_inds_list, pos_assigned_gt_inds_list) = multi_apply(
            self._get_target_single, cls_scores_list, lanes_preds_list, masks_preds_list, lanes_left_type_preds_list, lanes_right_type_preds_list,
            gt_labels_list, gt_lanes_list, gt_masks_list, gt_lanes_left_type_list, gt_lanes_right_type_list, gt_bboxes_ignore_list)

        num_total_pos = sum((inds.numel() for inds in pos_inds_list))
        num_total_neg = sum((inds.numel() for inds in neg_inds_list))

        assign_result = dict(
            pos_inds=pos_inds_list, neg_inds=neg_inds_list, pos_assigned_gt_inds=pos_assigned_gt_inds_list
        )

        return (labels_list, label_weights_list, lanes_targets_list,
                lanes_weights_list, masks_targets_list, masks_weights_list, labels_left_type_list, labels_right_type_list,
                num_total_pos, num_total_neg, assign_result)
    
    def loss_single(self,
                    cls_scores,
                    lanes_preds,
                    masks_preds,
                    lanes_left_type, 
                    lanes_right_type,
                    gt_lanes_list,
                    gt_labels_list,
                    gt_masks_list,
                    gt_lanes_left_type, 
                    gt_lanes_right_type,
                    gt_bboxes_ignore_list=None):

        num_imgs = cls_scores.size(0)
        cls_scores_list = [cls_scores[i] for i in range(num_imgs)]
        lanes_preds_list = [lanes_preds[i] for i in range(num_imgs)]
        mask_preds_list = [masks_preds[i] for i in range(num_imgs)]
        lanes_left_type_list = [lanes_left_type[i] for i in range(num_imgs)]
        lanes_right_type_list = [lanes_right_type[i] for i in range(num_imgs)]
        cls_reg_seg_targets = self.get_targets(cls_scores_list, lanes_preds_list, mask_preds_list, lanes_left_type_list, lanes_right_type_list,
                                           gt_lanes_list, gt_labels_list, gt_masks_list, gt_lanes_left_type, gt_lanes_right_type,
                                           gt_bboxes_ignore_list)
        (labels_list, label_weights_list, bbox_targets_list, bbox_weights_list, mask_targets_list, mask_weights_list, labels_left_type_list, labels_right_type_list,
         num_total_pos, num_total_neg, assign_result) = cls_reg_seg_targets

        labels = torch.cat(labels_list, 0)
        labels_left_type = torch.cat(labels_left_type_list, 0)
        labels_right_type = torch.cat(labels_right_type_list, 0)        
        label_weights = torch.cat(label_weights_list, 0)
        bbox_targets = torch.cat(bbox_targets_list, 0)
        bbox_weights = torch.cat(bbox_weights_list, 0)
        mask_targets = torch.cat(mask_targets_list, 0)
        mask_weights = torch.stack(mask_weights_list, 0)

        # classification loss
        cls_scores = cls_scores.reshape(-1, self.cls_out_channels)
        lanes_left_type = lanes_left_type.reshape(-1, self.cls_lane_type_out_channels)
        lanes_right_type = lanes_right_type.reshape(-1, self.cls_lane_type_out_channels)
        # construct weighted avg_factor to match with the official DETR repo
        cls_avg_factor = num_total_pos * 1.0 + \
            num_total_neg * self.bg_cls_weight
        if self.sync_cls_avg_factor:
            cls_avg_factor = reduce_mean(
                cls_scores.new_tensor([cls_avg_factor]))

        cls_avg_factor = max(cls_avg_factor, 1)
        loss_cls = self.loss_cls(
            cls_scores, labels, label_weights, avg_factor=cls_avg_factor)

        loss_left_type = self.loss_lane_type(
            lanes_left_type, labels_left_type, label_weights, avg_factor=cls_avg_factor)
        
        loss_right_type = self.loss_lane_type(
            lanes_right_type, labels_right_type, label_weights, avg_factor=cls_avg_factor)
        loss_lane_type = loss_left_type + loss_right_type
        # Compute the average number of gt boxes accross all gpus, for
        # normalization purposes
        num_total_pos = loss_cls.new_tensor([num_total_pos])
        num_total_pos = torch.clamp(reduce_mean(num_total_pos), min=1).item()

        # regression L1 loss
        lanes_preds = lanes_preds.reshape(-1, lanes_preds.size(-1))

        isnotnan = torch.isfinite(bbox_targets).all(dim=-1)
        bbox_weights = bbox_weights * self.code_weights

        loss_bbox = self.loss_bbox(
            lanes_preds[isnotnan, :self.code_size], 
            bbox_targets[isnotnan, :self.code_size],
            bbox_weights[isnotnan, :self.code_size],
            avg_factor=num_total_pos)

        # segmentation part
        cls_scores = cls_scores.flatten(0,1)
        num_total_masks = reduce_mean(cls_scores.new_tensor([num_total_pos]))
        num_total_masks = max(num_total_masks, 1)

        # extract positive ones, shape (batch_size, num_queries, h, w) -> (num_total_gts, h, w)
        mask_preds = masks_preds[mask_weights > 0]

        if mask_targets.shape[0] == 0:
            # 没有正样本时仍要返回完整的 6 元组，调用方按固定顺序解包。
            loss_dice = masks_preds.sum()
            loss_mask = masks_preds.sum()
            return (loss_cls, loss_bbox, loss_dice, loss_mask, loss_lane_type,
                    assign_result)

        # dice loss
        loss_dice = self.loss_dice(
            mask_preds, mask_targets, avg_factor=num_total_masks
        )

        # 逐像素 mask 损失。基线配置固定 CrossEntropyLoss(use_sigmoid=True)，
        # 所以目标只需要展平成与 logits 同形状的 bool。
        h, w = mask_preds.shape[-2:]
        mask_preds = mask_preds.reshape(-1, 1)
        mask_targets = mask_targets.reshape(-1, 1).bool()

        loss_mask = self.loss_mask(
            mask_preds, mask_targets, avg_factor=num_total_masks * h * w
        )

        # 空 GT / 退化样本可能产生 inf/nan；统一做 MPS-safe 清理。
        loss_cls = _nan_to_num(loss_cls)
        loss_bbox = _nan_to_num(loss_bbox)
        loss_dice = _nan_to_num(loss_dice)
        loss_mask = _nan_to_num(loss_mask)
        loss_lane_type = _nan_to_num(loss_lane_type)

        return loss_cls, loss_bbox, loss_dice, loss_mask, loss_lane_type, assign_result

    @force_fp32(apply_to=('preds_dicts'))
    def loss(self,
             preds_dicts,
             gt_lanes_3d,
             gt_labels_list,
             gt_instance_masks,
             gt_lane_left_type,
             gt_lane_right_type,
             gt_bboxes_ignore=None,
             img_metas=None):
        """"Loss function.
        Args:

            gt_bboxes_list (list[Tensor]): Ground truth bboxes for each image
                with shape (num_gts, 4) in [tl_x, tl_y, br_x, br_y] format.
            gt_labels_list (list[Tensor]): Ground truth class indices for each
                image with shape (num_gts, ).
            gt_instance_masks (list[Tensor]): Ground truth instance masks for each lane segment 
                of map size with shape (num_gts, 100, 50)
            preds_dicts:
                all_cls_scores (Tensor): Classification score of all
                    decoder layers, has shape
                    [nb_dec, bs, num_query, cls_out_channels].
                all_lanes_preds (Tensor): Sigmoid regression
                    outputs of all decode layers. Each is a 4D-tensor with
                    normalized coordinate format (cx, cy, w, h) and shape
                    [nb_dec, bs, num_query, 4].
                all_masks_preds (Tensor): Bitwise instance segmentation outputs of 
                    all decoder layers. Each is a bitwise segmentation map with shape (100,50).
                enc_cls_scores (Tensor): Classification scores of
                    points on encode feature map , has shape
                    (N, h*w, num_classes). Only be passed when as_two_stage is
                    True, otherwise is None.
                enc_bbox_preds (Tensor): Regression results of each points
                    on the encode feature map, has shape (N, h*w, 4). Only be
                    passed when as_two_stage is True, otherwise is None.
            gt_bboxes_ignore (list[Tensor], optional): Bounding boxes
                which can be ignored for each image. Default None.
        Returns:
            dict[str, Tensor]: A dictionary of loss components.
        """
        assert gt_bboxes_ignore is None, \
            f'{self.__class__.__name__} only supports ' \
            f'for gt_bboxes_ignore setting to None.'
        all_cls_scores = preds_dicts['all_cls_scores']
        all_lanes_preds = preds_dicts['all_lanes_preds']
        all_mask_preds = preds_dicts['all_mask_preds']
        all_lanes_left_type = preds_dicts['all_lanes_left_type']
        all_lanes_right_type = preds_dicts['all_lanes_right_type']

        num_dec_layers = len(all_cls_scores)

        # 每层解码头看到同一组 GT；辅助损失让浅层也学到坐标/分类。
        gt_lanes_list = [lane for lane in gt_lanes_3d]
        all_gt_lanes_list = [gt_lanes_list for _ in range(num_dec_layers)]
        all_gt_labels_list = [gt_labels_list for _ in range(num_dec_layers)]
        gt_masks_list = [mask for mask in gt_instance_masks]
        all_gt_masks_list = [gt_masks_list for _ in range(num_dec_layers)]
        all_gt_lanes_left_type = [gt_lane_left_type for _ in range(num_dec_layers)]
        all_gt_lanes_right_type = [gt_lane_right_type for _ in range(num_dec_layers)]

        # 逐层: Hungarian 匹配 -> 分类/L1/线型/mask/dice 损失。
        (losses_cls, losses_bbox, losses_dice, losses_mask, losses_lane_type,
         assign_result) = multi_apply(
            self.loss_single, all_cls_scores, all_lanes_preds, all_mask_preds,
            all_lanes_left_type, all_lanes_right_type, all_gt_lanes_list,
            all_gt_labels_list, all_gt_masks_list, all_gt_lanes_left_type,
            all_gt_lanes_right_type)

        # 最后一层是主损失（不带前缀），前面各层加 d{i}. 前缀。
        loss_dict = dict()
        # loss from the last decoder layer
        loss_dict['loss_lane_cls'] = losses_cls[-1]
        loss_dict['loss_lane_reg'] = losses_bbox[-1]
        loss_dict['loss_seg_dice'] = losses_dice[-1]
        loss_dict['loss_seg_mask'] = losses_mask[-1]
        loss_dict['loss_lane_type'] = losses_lane_type[-1]
        # loss from other decoder layers
        num_dec_layer = 0
        for loss_cls_i, loss_bbox_i, loss_dice_i, loss_mask_i, loss_lane_type_i in zip(losses_cls[:-1],
                                                                                       losses_bbox[:-1],
                                                                                       losses_dice[:-1],
                                                                                       losses_mask[:-1],
                                                                                       losses_lane_type[:-1]):
            loss_dict[f'd{num_dec_layer}.loss_lane_cls'] = loss_cls_i
            loss_dict[f'd{num_dec_layer}.loss_lane_reg'] = loss_bbox_i
            loss_dict[f'd{num_dec_layer}.loss_seg_dice'] = loss_dice_i
            loss_dict[f'd{num_dec_layer}.loss_seg_mask'] = loss_mask_i
            loss_dict[f'd{num_dec_layer}.loss_lane_type'] = loss_lane_type_i
            num_dec_layer += 1

        return loss_dict, assign_result

    @force_fp32(apply_to=('preds_dicts'))
    def get_lanes(self, preds_dicts, img_metas, rescale=False):
        """Generate bboxes from bbox head predictions.
        Args:
            preds_dicts (tuple[list[dict]]): Prediction results.
            img_metas (list[dict]): Point cloud and image's meta info.
        Returns:
            list[dict]: Decoded bbox, scores and labels after nms.
        """

        preds_dicts = self.bbox_coder.decode(preds_dicts)

        num_samples = len(preds_dicts)
        ret_list = []
        for i in range(num_samples):
            preds = preds_dicts[i]
            lanes = preds['lane3d']
            scores = preds['scores']
            labels = preds['labels']
            result = [lanes, scores, labels]
            if 'left_type_scores' in preds:
                left_type_scores = preds['left_type_scores']
                left_type_labels = preds['left_type_labels']
                right_type_scores = preds['right_type_scores']
                right_type_labels = preds['right_type_labels']
                result.extend([left_type_scores, left_type_labels, right_type_scores, right_type_labels])
            ret_list.append(result)

        return ret_list
