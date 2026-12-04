# LaneSegNet 边缘 NPU 适配版 · 模型工程审查（2026-12）

## 结论先行

当前工程已经是一个可导出的单基线：RegNet_X_800MF → stride-8 PAFPN → per-sample SimpleBEV（64×128）→ 3 层 40-query decoder（25 current + 15 temporal）→ LaneSegHead + GatedRelationshipHead。queue=3 的逐帧前向、逐帧 GT、ego-motion warp 和 temporal state 回传已经接通。

当前导出图：**548 nodes / 4 GridSample / 3 Div / 0 Sqrt / 0 Shape / 0 Where / 0 NonZero / 0 Pow**；ORT 六输出 PASS。

本轮未发现新的 P0 阻塞导出/前向的问题，但仍有几个会影响量产结论的高/中风险项，见下表。

## 关键发现

| # | 位置 | 问题 | 状态 |
|---|---|---|---|
| R1 | `gated_relationship_head.py:314-323` | 训练路径曾加 `log(gate)` 声称与推理 `sigmoid(logit)*gate` 对齐，但 `sigmoid(z)·g ≠ sigmoid(z+ln g)`（分母 `1+eᶻ` vs `1+g·eᶻ`），高 logit + 小 gate 时训练目标饱和到 1 而非 gate。已修复（2026-12-04）：删除 `log(gate)`，恢复「训练无门控 + 推理门控」语义，并在注释写明该数学错误 | **已修复** |
| R2 | `lanesegnet.py:242-270` | temporal slot 增加了最近 GT 的独立几何匹配；仍无跨帧 track ID / 完整 track matcher | 部分修复 |
| R3 | `lanesegnet.py:155-221` | 逐帧 GT 已处理嵌套结构；assignment consistency 仍只在 B=1 启用 | 部分修复 |
| R4 | `constant_bev.py:194-205` | `masked_mean` 已改用真实特征中心有效区 `[-1+1/W, 1-1/W]` | 已修复（可选模式） |
| R5 | `constant_bev.py:202-205` | `sum` 增加 `clamp(max=65504)`，仍建议用校准数据验证 FP16 上界 | 已修复（可选模式） |
| R6 | `single_scale_pafpn.py:108-115` | `Resize(asymmetric, nearest, floor)` 的 QNN HTP 落点需板端确认 | 未闭环 |
| R7 | `temporal_query_manager.py:104-120` | 比较算子已移除；`ReduceMin` 已改为 `ReduceMax` 形式，`Cast=2` 仍需目标板 op trace | 已改写，待板端确认 |
| R8 | `openlanev2_subset_A_lanesegnet_dataset.py:277-296` | ego yaw 已做 ±180° 回绕；符号约定仍需真实 pose 验证 | 已修复，待数据验证 |
| R9 | config `pretrained=True` | 训练环境依赖 torchvision 权重缓存，离线环境会失败 | 环境约束 |
| R10 | config `queue_length=3` | val/test 仍 queue=1，没有时序评测口径 | 未闭环 |
| R11 | dataset queue shuffle | 已改为 `random.Random(index)`，逐样本可复现 | 已修复 |
| R12 | temporal export | `next_temp_refs` 保留完整 `[B,15,P,3]`，另有 center 输出；下游契约需明确 | 待确认 |

## 已修复的锚点半像素问题

`PreLinearNormDecoderLayer.sample_anchors` 原先把归一化锚点直接映射为：

```text
g = u * 2 - 1
```

在 `align_corners=False` 下，`u=0` 对应像素 `-0.5`，边界锚点被 zero-padding 稀释半格。已改为像素中心仿射：

```text
g = u * 2*(W-1)/W + (1/W - 1)
g_y = v * 2*(H-1)/H + (1/H - 1)
```

新增 `tools/verify_anchor_mapping.py` 验证：

```text
u=0  -> pixel 0
u=1  -> pixel W-1
u=.5 -> 中心像素
```

这是语义修正：**旧权重不能直接迁移，需要重新训练**。

补充边界：

- 该修正不是均匀平移；旧映射与新映射的像素差是 `Δp = 0.5 - u`，在 `u=0/1` 处为 ±0.5 px，在 `u=0.5` 处为 0。
- 当前代码的 `u` 是 `pc_range` 归一化坐标：`u=(x-x_min)/real_w`，端点映射到首尾特征像素中心。
- `align_corners` 的前提是训练/部署一致；本工程固定为 `False`，不是“NPU 必须 False”。
- FP16 下 W=128 的 `scale=127/64` 和 `offset=1/128-1` 可精确表示；W=160 的 `scale=1.9873046875` 会产生约 `0.0078 px` 的端点误差（`verify_anchor_mapping.py` 实测）。
- 双精度端点误差用 `<2e-15` 作为保守上界，单次运算的机器精度约 `1.11e-16`。

## 逐维度结论

### 数值正确性

- `PreLinearNorm` / `LinearAttention` eps 已改为 `1e-4`。
- `masked_mean` 使用真实特征中心有效区；默认 `max` 不生成 mask。
- `sum` 有 FP16 上限；仍需校准确认。
- 锚点半像素映射已修正。
- 未发现 logit 往返、无界坐标更新或除零问题。

### 显存与算力

- 548 节点，4 次 GridSample。
- queue=3 的三帧前向和未 detach 的 temporal state 使训练显存约为单帧 3 倍量级。
- 当前没有热路径 `.item()/.cpu()` 同步。

### 可复现性

- queue 组成已逐 index 播种；真实 DataLoader worker 仍需统一 seed/worker_init。
- `fuse` 依赖 `num_batches_tracked`，未校准时仅警告。

### 训练-推理一致性

- eval 不再重复施加末层 delta。
- temporal 训练/推理使用同一 manager；但训练 queue=3、评估 queue=1。
- 拓扑门控已进入训练，R1 不再是“训练不可见”。
- 时序仍缺真实数据短训和时序 mAP/TOP 回归。

### 数据管线

- 逐相机 letterbox 与 `lidar2img` 更新一致。
- `union2one` 输出逐帧 `bev_grid`、`ego_motion_mats`、`gt_queue`。
- `gt_queue` 为 CPU-only DataContainer，detector 已移动到图像 device。
- val/test 仍是单帧，R10 需要补时序评测。

### 错误处理与测试性

- grid 空间形状不匹配会抛错。
- `num_current + num_temporal == num_query` 有构造期断言。
- `gt_queue` 结构不支持 B>1 时会报错，不再静默。
- 建议补 temporal assignment 的独立测试；当前 `loss_temporal_match` 只在 smoke 中覆盖。

## 算子审计补充

`TemporalQueryManager` 的 `ReduceMin` 已改写为等价的
`1 - ReduceMax(1 - point_valid)`，因为 `point_valid` 是 0/1 mask。
当前图：`ReduceMin=0`、`ReduceMax=2`、`Cast=2`。`ReduceMax` 已在
SimpleBEV 多相机 max 融合路径使用；仍需在目标板确认
`ReduceMax` 和 `Cast` 的真实落点。

## 当前验证

```text
check_env.py                         PASS
check_hw_config.py --forward-test    PASS
smoke_train.py                       404 grads finite
smoke_train_dataset.py --tiny        404 grads finite
verify_architecture_contract.py      PASS
verify_topology.py                   4/4
verify_prelinear.py                  4/4
verify_op_hygiene.py                 PASS
verify_bev_fusion.py                 sum/max/masked_mean 0.0
verify_anchor_mapping.py             PASS
test_temporal_query_pipeline.py      cold/hot PASS
verify_npu_ops.py                    forbidden none
verify_dead_nodes.py                 nodes=548 dead=0
```

## 优先级

1. **P1**：真实 OpenLane-V2 短训 queue=3，确认 anchor 修复、逐帧 loss 和 temporal state 的 mAP/TOP 变化。
2. **P1**：补 temporal track ID 生命周期；当前最近 GT 匹配不是完整身份追踪。
3. **P2**：QNN/J6 op trace 验证 `Resize`、`ReduceMin`、`Cast`。
4. **P2**：建立 val/test 的时序评测；明确 temporal 收益。
5. **P3**：统一 temporal 导出 ref 维度契约；继续清理历史文档。

## 结论

单帧静态部署链路和基础 temporal 训练链路已经打通；当前最重要的剩余工作不是继续替换算子，而是：

```text
真实数据时序训练与评测
跨帧 track identity
目标板 Resize / ReduceMin / Cast 落点确认
```

在这些完成前，不能把随机权重 smoke 结果当作量产时序精度结论。
