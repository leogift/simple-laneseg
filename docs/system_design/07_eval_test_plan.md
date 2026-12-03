# 07 · 评估与测试计划（Eval & Test Plan）

## 1. 目的与范围

上线后怎么证明模型仍然对：离线评估、线上/板端评估、回归测试、性能测试与通过标准。不覆盖日常训练指标本身（那是训练配置的职责）。

## 2. 关键决策与约束

| 决策 | 理由 |
|---|---|
| 离线主指标 TOP_lsls + mAP，口径用 OpenLane-V2 v2.1.0 | 与公版 33.5/25.4 同口径可比；v2.1.0 修复了 TOP 指标 loophole |
| 拓扑方向先判定再谈数值 | 方向错则 TOP_lsls≈0，任何数值评估都失真（P0-1） |
| 性能测试第一个验 GridSample 在目标板是否真在纹理单元 | 否则整条路线作废，延迟数字无意义 |
| 回归测试集含历史 bad case | 半像素、align_corners、拓扑方向这类曾出过的错要能复现 |

## 3. 离线评估

- 指标：mAP、TOP_lsls（子集 A 官方协议）；坐标用米制误差，mask 用逐像素，拓扑用 `pred>0.5` 判边。
- 基准集：`data_dict_subset_A_val_lanesegnet.pkl`，Linux 环境跑（`--eval` 依赖 ortools）。
- 通过标准：先 1-epoch 确认 loss 单调下降、无 NaN；再与公版 R50 baseline（33.5/25.4）比掉点，阈值由负责人 A/B 后定（无板端/无训练数据前不预设硬数字）。

## 4. 板端 / 线上评估

- 影子流量（板端跑导出图、不上车）对比 torch CPU/GPU 参考输出，ORT 对拍阈值沿用导出验收（≤ 1.42e-3 m 量级）。
- 量化后精度：坐标/拓扑头 fp16 基线，骨干 int8 逐项看掉点；掉点超阈值则回退 fp16 子图。
- 性能：J6B/M57/QC8775 延迟/带宽/算子分布 profiling，与"16.09M 参数、486 节点、4 GridSample"的静态预算对照。

## 5. 回归测试（含历史 bad case）

| 回归项 | 证伪 | 入口 |
|---|---|---|
| 半像素约定 | SimpleOCC 近似式偏差 | `verify_prelinear.py` 负对照 |
| 逐相机 resize 投影 | 前/侧相机 y-scale 被写成同一值 | `verify_resize_projection.py` |
| 逐样本 grid 一致性 | loader grid 不随标定变化 | `verify_per_sample_grid.py` |
| align_corners 半格偏差 | 度量坐标配 True 偏 0.4m | 探针 `anchors/align-corners-bias` |
| 拓扑门 Sqrt | soft_l2 换回即出现 Sqrt | `verify_topology.py` |
| fp16 logit inf 冻结 | x=1.0 处 inf、点冻结 | `residual_update` 文件头记录 |
| 线性注意力分母反号 | q 非负前后 92→0 | 探针负对照 |
| 导出 eval 不切 | BN 按 batch 统计差 2.3 | 导出前 `wrapper.eval()` 断言 |
| int16 被折叠 | dtype 变 fp32 | 导出后 initializer dtype 校验 |

## 6. 性能 / 压力测试

- 训练：单步 forward/backward 时间、显存峰值（SimpleOCC 同栈曾测反向占 82%）。
- 推理：不同输入分辨率（256×704 / 416×512 / 800×800）的节点数、initializer 大小、ORT 时延；GridSample 峰值带宽。
- 通过标准：导出 conformance 5/5 + rank≤4 + ORT 对拍 ≤ 阈值，三者缺一不通过。

## 7. 风险与回滚

- 评估器本身有 bug（`Metric_mIoU` 逐类数组被当标量这类）：评测前先对评测器做 sanity check，回滚 = 修评测器不修模型。
- 拓扑方向判定结论错误：A/B 只翻一处、留对照，回滚 = 翻回 `complement` 目标。
- 板端结果与 ORT 不一致：先怀疑导出/量化链，不先怀疑模型；回滚 = 用 ORT 参考输出做中间产物对拍定位。
