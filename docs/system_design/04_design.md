# 04 · 详细设计文档

## 1. 目的与范围

核心模块怎么实现、为什么这样实现。合并训练 / 推理 / 数据三个子设计为一份。不覆盖架构级选型（见 02）和上线步骤（见 05）。

## 2. 关键决策与约束（每个非显然决策写一句替代方案）

| 决策 | 替代方案 | 为什么不选 |
|---|---|---|
| 坐标更新用有界仿射残差 `clamp(x+α·tanh(Δ), margin, 1-margin)` | 上游 `sigmoid(inverse_sigmoid(x)+Δ)` | 后者 int8 下分辨率非均匀 27017×（最坏 2.31m/LSB）、fp16 下 x=1.0 得 inf 被冻住；有界形式 int8 步长均匀 0.080m |
| 线性注意力 k 用 `ReLU+1` 且 clamp 8.0，q 也用 ReLU | 原方案只把 k 映射非负 | q 走 SiLU 时 18% query 分母 ≤0 整体反号；q/k 都非负后 0/512 |
| 拓扑门控用平方距离 `clamp(1-d²/c²,0,1)` | 用 `norm` 的欧氏距离 | norm 导出 Sqrt（J6 BPU 敏感）；平方距离纯算术 |
| 多相机 BEV 融合用 MAX 不是 ADD | 上游逐相机累加 ADD | `trans_net` 尾是 ReLU，GridSample 零填充即 MAX 恒等，省掉有效掩码 |
| 半像素约定用精确式 `n=(2u+1)/W-1` | SimpleOCC 的 `n=2(u/s)/W-1` | 后者在 s=1 时偏 0.5px，车道线按米判分，固定偏移随距离放大 |
| 锚点坐标 `align_corners=False` | `True` | 度量比例坐标配 True 会偏半个 BEV 格（0.4m 尺度误差，符号在中部翻转） |

## 3. 关键算法与参数

**SimpleBEV 反投影**（`constant_bev.py`）：网格 `(num_z*bev_h, bev_w, 2)` 在训练/评测由 loader 逐样本生成，部署导出时作为外部 `bev_grid` 输入；不再有全局 `grid_path`；导出器显式生成/传入 LUT。每相机一次 `F.grid_sample(align_corners=False, padding_mode='zeros')`；`fusion_mode` 支持 `sum / max`，当前默认 `max`；没有 valid mask/camera-count 缓存。再 `(num_z*mid, bh, bw)` 高度折叠 + 1×1 通道折叠 + 3×3 空间增强。关键参数：`num_z=2`、`stride 8`、`mid_channels=64`。

**12 锚点确定性读取 + rank-32 线性注意力**（`anchor_decoder.py`）：

```
交叉: sample_idx=(0,2,4,6) → 中心/左/右 = 12 点 → 双线性读取（无学习偏移）
自注意力: out_i = q_i (KᵀV) / (q_i Σk_j)，KᵀV=32×256=32KiB，无打分矩阵
```

关键参数：`low_rank_dim=32`、`num_heads==num_ref_points` 显式断言、`residual_margin=1e-3`、`detach_anchors=True`（复现上游）、`anchor_query_weighting=True`。

**PreLinearNorm**（`pre_linear_norm.py`）：训练 per-channel mean/var + running stats；推理 `y = x*scale+shift`（无 ReduceMean/Pow/Sqrt/Div）；`deploy_fuse()` 把 affine 折进相邻 Linear，导出图无归一化节点。参数：`scale` 无下限（weight 可为负，不再 clamp 到正；`eps>0` 已保证 `inv_std` 有限，`weight=0` 时 `scale=0` 数值安全）。

**GatedRelationshipHead**（`gated_relationship_head.py`）：

```
logits_ij = <tail_i, head_j>/scale        rank=64 双线性
gate_ij   = clamp(1-d²/c², 0, 1)          dist_cutoff=8m
prob_ij   = sigmoid(logits_ij) * gate_ij
```

每 lane 先过共享 `C→128` trunk，再分叉到 `rank=64` 双线性投影和 `pair_rank=64` pair 投影；tail/head trunk 仍分开，保留有向拓扑。

## 4. 训练-推理一致性保障

- PreLinearNorm 双模式：训练真归一化，推理静态 affine，`deploy_fuse()` 折叠后逐层对拍（实测 max|d| ≤ 1.5e-07）。
- 导出前 `wrapper.eval()`（`torch.onnx.export` 不自动切 eval，BN 会按 batch 统计，实测差 2.3）。
- 半像素约定 + `align_corners` 各配负对照探针；负对照必须失败，否则探针无分辨力。
- `check_cam_order` + shape guard：相机顺序错 / 网格尺寸错 / 缺网格时硬失败，不静默用错。

## 5. 失败模式与回滚

| 失败模式 | 症状 | 回滚 |
|---|---|---|
| 旧 ckpt 直接加载 | backbone 静默随机初始化，训练/导出"成功"但输出偏移 | 训练前比对 state_dict 键名+形状；语义改动明确标"不可迁移" |
| int16 网格被折叠 | 图里 dtype 变 fp32，int16 收益消失 | 关 constant folding 重导 |
| 采样路径数值漂移 | 对拍超阈值 | 退回上一版 ckpt 重导，或恢复 gather 路线 |
| LUT 与管线不一致 | shape guard 报错 | 重烘 LUT |
