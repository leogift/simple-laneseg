#---------------------------------------------------------------------------------------#
# LaneSegNet: Map Learning with Lane Segment Perception for Autonomous Driving          #
# Source code: https://github.com/OpenDriveLab/LaneSegNet                               #
# Copyright (c) OpenDriveLab. All rights reserved.                                      #
#---------------------------------------------------------------------------------------#
"""Per-channel pre-linear norm, low-rank linear attention, decoder layer.

This module is intentionally reduced to the current edge configuration:

* ``PreLinearNorm`` uses per-channel statistics over the leading axes during
  training and a static affine ``x * scale + shift`` at inference.
* The training/eval statistics are updated as an EMA; the affine can be folded
  into the following/preceding Linear with :func:`fuse_prelinearnorm`.
* ``LinearAttention`` is fixed to ``q=ReLU``, ``k=ReLU+1``, clamp 8, and a
  low-rank projection (the baseline config uses rank 32); no ELU/softplus or
  activation switches remain.
* ``PreLinearNormDecoderLayer`` always samples with native ``F.grid_sample``
  (J6B/M57/QC8775), concatenates the 12 anchor features, and uses the bounded
  coordinate update in the parent decoder.
"""

import warnings

import torch
import torch.nn as nn
import torch.nn.functional as F

try:  # mmcv optional for the standalone probes
    from mmcv.cnn.bricks.registry import TRANSFORMER_LAYER
except Exception:  # pragma: no cover
    TRANSFORMER_LAYER = None


def _register_layer(name):
    """注册 decoder 层；无 mmcv 时跳过，供导出探针直接 import。"""
    def _deco(cls):
        if TRANSFORMER_LAYER is not None:
            try:
                TRANSFORMER_LAYER.register_module(name=name)(cls)
            except KeyError:
                pass
        return cls

    return _deco


class PreLinearNorm(nn.Module):
    """Per-channel normalisation with a static affine at inference.

    Training uses the mean/variance over all leading axes (per channel), and
    updates running statistics with EMA. Eval uses those running statistics,
    which makes the module a single ``Mul + Add`` that can be folded into a
    neighbouring Linear.
    """

    def __init__(self, num_features, eps=1e-4, momentum=0.01):
        super().__init__()
        if int(num_features) <= 0:
            raise ValueError('num_features must be positive')
        if eps <= 0:
            raise ValueError('eps must be positive')
        if not (0.0 <= momentum <= 1.0):
            raise ValueError('momentum must be in [0, 1]')
        self.num_features = int(num_features)
        self.eps = float(eps)
        self.momentum = momentum

        # affine 参数名与 nn.LayerNorm 对齐，便于复用/转换。
        self.weight = nn.Parameter(torch.ones(self.num_features))
        self.bias = nn.Parameter(torch.zeros(self.num_features))
        # running stats 是 eval 静态 affine 的来源。
        self.register_buffer('running_mean', torch.zeros(self.num_features))
        self.register_buffer('running_var', torch.ones(self.num_features))
        self.register_buffer('num_batches_tracked',
                             torch.tensor(0, dtype=torch.long))
        # fused_* 是 fuse() 缓存，不写 checkpoint。
        self.register_buffer('fused_scale', None, persistent=False)
        self.register_buffer('fused_shift', None, persistent=False)
        self._frozen = False

    def reset_running_stats(self):
        """重置为 identity 统计；训练新模型或重新校准时使用。"""
        self.running_mean.zero_()
        self.running_var.fill_(1.0)
        self.num_batches_tracked.zero_()
        self.fused_scale = None
        self.fused_shift = None

    def _static_params(self, dtype=None, device=None):
        """返回 eval 用的 (scale, shift)，即 y = x*scale + shift。"""
        if self.fused_scale is not None:
            # 已 fuse：直接复用缓存，避免重复 rsqrt。
            scale, shift = self.fused_scale, self.fused_shift
            dtype = scale.dtype if dtype is None else dtype
            device = scale.device if device is None else device
            return (scale.to(dtype=dtype, device=device),
                    shift.to(dtype=dtype, device=device))
        dtype = self.running_mean.dtype if dtype is None else dtype
        device = self.running_mean.device if device is None else device
        compute_dtype = (torch.float32 if dtype in (torch.float16,
                                                    torch.bfloat16) else dtype)
        mean = self.running_mean.to(dtype=compute_dtype, device=device)
        var = self.running_var.to(dtype=compute_dtype, device=device)
        weight = self.weight.to(dtype=compute_dtype, device=device)
        bias = self.bias.to(dtype=compute_dtype, device=device)
        # 与 LayerNorm 等价地展开为每通道仿射。
        # 注意：这里不能对 scale 取 clamp(min>0)。weight 是学出来的，允许为负；
        # 强制变正会在 eval 时翻转整个通道的符号，与训练态不一致。
        # eps > 0 已保证 inv_std 有限，weight=0 时 scale=0，fuse 后该列权重为 0，
        # 数值上完全安全，不需要额外下限。
        inv_std = torch.rsqrt(var + self.eps)
        scale = weight * inv_std
        shift = bias - mean * scale
        return scale.to(dtype=dtype), shift.to(dtype=dtype)

    def train(self, mode=True):
        # 回到训练态时清掉 eval 缓存，避免用旧统计做 fake quant。
        super().train(mode)
        if mode:
            self.fused_scale = None
            self.fused_shift = None
            self._frozen = False
        return self

    def freeze(self):
        """deploy 前冻结统计，避免 fuse 时误更新 running stats。"""
        self._frozen = True
        return self

    def _update_running(self, mean, var):
        if not (self.training and not self._frozen):
            return
        with torch.no_grad():
            # EMA：running = (1-m)*running + m*batch_stat。
            momentum = self.momentum
            self.running_mean.mul_(1.0 - momentum).add_(
                mean.to(self.running_mean.dtype) * momentum)
            self.running_var.mul_(1.0 - momentum).add_(
                var.to(self.running_var.dtype) * momentum)
            # 记录校准批次数；fuse() 用它区分"已校准"和"从未更新"。
            self.num_batches_tracked.add_(1)

    @torch.no_grad()
    def fuse(self):
        if self.training:
            # fuse 依赖固定 running stats，训练态调用会写出错误常量。
            raise RuntimeError('call fuse() in eval mode')
        if int(self.num_batches_tracked.item()) == 0:
            warnings.warn('fuse() with uncalibrated running stats; calibrate '
                          'first if this is not a smoke test')
        # 缓存成 detach buffer，ONNX 导出时就是常量 initializer。
        scale, shift = self._static_params()
        self.fused_scale = scale.detach()
        self.fused_shift = shift.detach()
        return self.fused_scale, self.fused_shift

    def get_fused_params(self):
        # 未 fuse 时按当前 running stats 现算。
        if self.fused_scale is None:
            self.fuse()
        return self.fused_scale.flatten(), self.fused_shift.flatten()

    def forward(self, x):
        # 当前路径固定 channel-last；上游已保证最后一维是 embedding。
        if x.dim() == 0:
            raise ValueError('PreLinearNorm expects at least a 1-D input')
        if x.shape[-1] != self.num_features:
            raise ValueError('expected %d channels at the last dim, got %r'
                             % (self.num_features, tuple(x.shape)))
        if self.training and not self._frozen:
            # 训练：在除通道外的所有轴上求 per-channel mean/var。
            dims = tuple(range(x.dim() - 1))
            mean = x.mean(dim=dims)
            mean_sq = (x * x).mean(dim=dims)
            # E[x^2]-E[x]^2，clamp 防止浮点负方差。
            var = (mean_sq - mean * mean).clamp(min=0.0)
            self._update_running(mean, var)
            inv_std = torch.rsqrt(var + self.eps)
            out = (x - mean) * (inv_std * self.weight) + self.bias
        else:
            # eval/部署：一次 Mul+Add，可完全折进相邻 Linear。
            scale, shift = self._static_params(x.dtype, x.device)
            out = x * scale + shift
        return out

    def extra_repr(self):
        # 打印关键超参，便于导出日志定位。
        return ('%d, eps=%g, momentum=%r'
                % (self.num_features, self.eps, self.momentum))


@torch.no_grad()
def fuse_prelinearnorm(norm, linear):
    """把 eval 仿射 ``x*s+t`` 折进后面的 ``nn.Linear``。

    推导：Linear(Norm(x)) = (x*s+t) W^T + b = x (W*s)^T + (W*t+b)。
    """
    if isinstance(norm, nn.Identity) or norm is None:
        # 已经 fuse 过，直接返回。
        return
    if linear.weight.dim() != 2:
        raise ValueError('fuse_prelinearnorm expects a 2-D Linear weight')
    scale, shift = norm.get_fused_params()
    weight = linear.weight.data
    if scale.numel() != weight.shape[1]:
        # scale 必须对应 Linear 的输入通道。
        raise ValueError('norm width %d != linear in_features %d'
                         % (scale.numel(), weight.shape[1]))
    scale = scale.to(device=weight.device, dtype=weight.dtype)
    shift = shift.to(device=weight.device, dtype=weight.dtype)
    # 先用旧 W 计算 W*t，再改 W，顺序不能反。
    bias_add = torch.matmul(weight, shift)
    # W' = W * s（按输入通道缩放每一列）。
    weight.mul_(scale.unsqueeze(0))
    if linear.bias is None:
        linear.bias = nn.Parameter(torch.zeros(
            weight.shape[0], device=weight.device, dtype=weight.dtype))
    # b' = b + W*t。
    linear.bias.data.add_(bias_add)


class LinearAttention(nn.Module):
    """Low-rank linear attention with ``q=ReLU`` and ``k=ReLU+1``.

    ``rank=32`` matches the baseline config; the rank is a constructor argument
    so the probes can use a smaller value.
    """

    def __init__(self, embed_dim=256, rank=32):
        super().__init__()
        self.embed_dim = int(embed_dim)
        self.rank = int(rank)
        # q/k 降到 rank 维；v 保留完整通道，最后再升回 embed_dim。
        self.q_proj = nn.Linear(self.embed_dim, self.rank, bias=False)
        self.k_proj = nn.Linear(self.embed_dim, self.rank, bias=False)
        self.v_proj = nn.Linear(self.embed_dim, self.embed_dim, bias=False)
        self.out_proj = nn.Linear(self.embed_dim, self.embed_dim, bias=True)

    def forward(self, query, key, value):
        # 非负特征映射：q=ReLU，k=ReLU+1；保证分母 q·sum(k) >= 0。
        q = F.relu(self.q_proj(query))
        k = (F.relu(self.k_proj(key)) + 1.0).clamp(max=8.0)
        v = self.v_proj(value)
        # rank×rank 的 k^T v 缓存，避免 Q×Q 的注意力矩阵。
        kv = torch.matmul(k.transpose(1, 2), v)
        # 线性注意力分母：(B,Q,R) · (B,R,1) -> (B,Q,1)。
        denom = torch.matmul(q, k.sum(dim=1, keepdim=True).transpose(1, 2))
        # +1e-5 防止全零输入除零；最后升回原通道。
        # Div is on the target native list; Reciprocal is not board-confirmed,
        # so keep the denominator division instead of reciprocal*Mul.
        out = torch.matmul(q, kv) / (denom + 1e-4)
        return self.out_proj(out)


@_register_layer('PreLinearNormDecoderLayer')
class PreLinearNormDecoderLayer(nn.Module):
    """One anchor-sampled decoder layer with pre-linear per-channel norms."""

    def __init__(self, embed_dims=256, num_anchor=12, low_rank=32,
                 ffn_channels=None, dropout=0.0, bev_h=None, bev_w=None,
                 align_corners=False):
        super().__init__()
        self.embed_dims = int(embed_dims)
        self.num_anchor = int(num_anchor)
        self.bev_h = int(bev_h) if bev_h else 0
        self.bev_w = int(bev_w) if bev_w else 0
        self.align_corners = bool(align_corners)
        # Production config passes BEV H/W, so these constants become ONNX
        # Initializers. Probes may omit them and use the dynamic fallback.
        self.register_buffer('grid_scale', None, persistent=False)
        self.register_buffer('grid_offset', None, persistent=False)
        if not self.align_corners and self.bev_h > 0 and self.bev_w > 0:
            self.grid_scale = torch.tensor(
                [2.0 * (self.bev_w - 1.0) / self.bev_w,
                 2.0 * (self.bev_h - 1.0) / self.bev_h],
                dtype=torch.float32)
            self.grid_offset = torch.tensor(
                [1.0 / self.bev_w - 1.0,
                 1.0 / self.bev_h - 1.0],
                dtype=torch.float32)
        self.fp16_enabled = False
        self.pre_norm = True
        self.fused = False
        # norm_self 折进 q/k/v 后，query_pos 也要按 1/scale 缩放补偿。
        self.register_buffer('query_pos_scale', torch.ones(self.embed_dims))

        # 12 个锚点 × C 维 concat 后作为 cross 分支输入。
        fused_in = self.num_anchor * self.embed_dims
        # cross 分支：12C -> C -> C，前面先做 per-channel norm。
        self.norm_cross = PreLinearNorm(fused_in)
        self.point_proj = nn.Sequential(
            nn.Linear(fused_in, self.embed_dims),
            nn.ReLU(inplace=True),
            nn.Linear(self.embed_dims, self.embed_dims))
        # self 分支：低秩线性注意力（基线 rank=32），输入先 norm。
        self.norm_self = PreLinearNorm(self.embed_dims)
        self.self_attn = LinearAttention(
            embed_dim=self.embed_dims, rank=low_rank)
        # FFN 前再 norm，三个 norm 都可以在 deploy_fuse 中折掉。
        self.norm_ffn = PreLinearNorm(self.embed_dims)
        self.dropout = nn.Dropout(dropout)
        self.ffn = nn.Sequential(
            nn.Linear(self.embed_dims, ffn_channels or 2 * self.embed_dims),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(ffn_channels or 2 * self.embed_dims, self.embed_dims))

    def sample_anchors(self, bev_feats, anchor_loc):
        # 形状全部转 int，避免导出时引入 Shape/Gather 形状链。
        b, c, feat_h, feat_w = [int(v) for v in bev_feats.shape]
        q, a = [int(v) for v in anchor_loc.shape[1:3]]
        if self.bev_h and self.bev_w:
            if (feat_h, feat_w) != (self.bev_h, self.bev_w):
                raise ValueError(
                    'bev_feats H/W %r != configured %r'
                    % ((feat_h, feat_w), (self.bev_h, self.bev_w)))
        # align_corners=False pixel-centre mapping.  ``anchor_loc`` is the
        # pc_range-normalised coordinate u=(x-x_min)/span; u=0 maps to pixel
        # 0 centre (not -0.5), u=1 maps to pixel W-1 centre.
        if self.align_corners:
            # Naive mapping is correct only for align_corners=True.
            scale = anchor_loc.new_tensor([2.0, 2.0])
            offset = anchor_loc.new_tensor([-1.0, -1.0])
        elif self.grid_scale is not None:
            scale = self.grid_scale.to(anchor_loc.dtype)
            offset = self.grid_offset.to(anchor_loc.dtype)
        else:
            # Probe/export fallback when BEV dimensions were not supplied.
            scale_x = 2.0 * (feat_w - 1.0) / float(feat_w)
            scale_y = 2.0 * (feat_h - 1.0) / float(feat_h)
            offset_x = 1.0 / float(feat_w) - 1.0
            offset_y = 1.0 / float(feat_h) - 1.0
            scale = anchor_loc.new_tensor([scale_x, scale_y])
            offset = anchor_loc.new_tensor([offset_x, offset_y])
        grid = (anchor_loc * scale + offset).reshape(b, q * a, 1, 2)
        # Native bilinear; out-of-range is handled by zero padding.
        sampled = F.grid_sample(bev_feats, grid, mode='bilinear',
                                padding_mode='zeros',
                                align_corners=self.align_corners)
        # (B,C,Q*A,1) -> (B,Q,A,C) -> (B,Q,A*C)，供一次 Linear 投影。
        sampled = sampled.reshape(b, c, q, a).permute(0, 2, 3, 1)
        return sampled.reshape(b, q, a * c)

    def forward(self, query, bev_feats, anchor_loc, query_pos=None):
        # 上游 decoder 用 (Q,B,C)，这里转成 (B,Q,C) 方便 MatMul。
        x = query.permute(1, 0, 2)                     # (B, Q, C)
        pos = None if query_pos is None else query_pos.permute(1, 0, 2)

        # 1) 从 BEV 的 12 个锚点读取特征，投影回 C 维。
        sampled = self.sample_anchors(bev_feats, anchor_loc)
        x = x + self.point_proj(self.norm_cross(sampled))

        # 2) 线性自注意力；query_pos 在 norm 后按补偿系数加回。
        h_norm = self.norm_self(x)
        h = h_norm if pos is None else h_norm + pos * self.query_pos_scale
        x = x + self.dropout(self.self_attn(h, h, h_norm))

        # 3) FFN residual。
        x = x + self.ffn(self.norm_ffn(x))
        return x.permute(1, 0, 2)

    @torch.no_grad()
    def deploy_fuse(self):
        """Fold all three PreLinearNorm affines into the neighbouring linears."""
        self.eval()
        # 冻结统计，保证 fuse 后 forward 与 fuse 前完全一致。
        for m in (self.norm_cross, self.norm_self, self.norm_ffn):
            m.freeze()
        # cross norm -> point_proj 的第一个 Linear。
        fuse_prelinearnorm(self.norm_cross, self.point_proj[0])
        self.norm_cross = nn.Identity()

        # self norm 同时服务 q/k/v 三个投影；先记录 scale 用于补偿 query_pos。
        # weight 学成 0 时 scale=0，直接取倒数会产生 inf；该通道的 norm 输出
        # 本来就是常数 shift，补偿系数取 0 即可。
        scale, _ = self.norm_self.get_fused_params()
        safe_scale = torch.where(scale.abs() > 1e-12, 1.0 / scale,
                                 torch.zeros_like(scale))
        self.query_pos_scale.copy_(safe_scale)
        fuse_prelinearnorm(self.norm_self, self.self_attn.q_proj)
        fuse_prelinearnorm(self.norm_self, self.self_attn.k_proj)
        fuse_prelinearnorm(self.norm_self, self.self_attn.v_proj)
        self.norm_self = nn.Identity()

        # FFN norm -> FFN 的第一个 Linear。
        fuse_prelinearnorm(self.norm_ffn, self.ffn[0])
        self.norm_ffn = nn.Identity()
        self.fused = True
        return self


__all__ = [
    'PreLinearNorm', 'LinearAttention', 'PreLinearNormDecoderLayer',
    'fuse_prelinearnorm',
]
