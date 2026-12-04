# 01 · 需求规格文档（Model PRD）

## 1. 目的与范围

定义 LaneSegNet NPU 推理系统要做什么、做到什么程度算成功、明确不做什么。覆盖训练 → 导出 → 部署 → 监控全链路。

## 2. 关键决策与约束

| # | 决策 | 理由 | 替代方案（为何不选） |
|---|---|---|---|
| D1 | 目标硬件 J6B / M57 / QC8775 | 三块板都有原生 GridSample 纹理单元，导出 conformance 已按此分级 | - |
| D2 | 单条可部署基线 `lanesegnet_regx800mf_olv2_subset_A.py` | 部署只需一条链，多配置是学术产物 | 保留多配置会增加导出/回归矩阵，无部署收益 |
| D3 | 精度以公版 R50（mAP 33.5 / TOP_lsls 25.4）为参照系 | 这是唯一有据可查的基线 | 无其他可迁移 checkpoint（语义改动导致旧权重不可用） |
| D4 | 量化策略分层：骨干可 int8，拓扑头/坐标走 fp16 | 拓扑 sigmoid 输出被 int8 压缩区分度；坐标已在 logit 空间量化会坍缩 27017× | 全 int8 会掉拓扑/坐标精度；全 fp16 耗带宽 |
| D5 | 语义改动接受"从零训练" | PreLinearNorm/线性注意力/有界残差都不是结构等价替换 | 强求权重迁移等于放弃量化友好的参数化 |

硬约束：mm 栈 mmcv-full 1.7.2 / mmdet 2.28.2 / mmdet3d 1.0.0rc6；数据 OpenLane-V2（subset_A）；输入分辨率与烘焙 LUT 强耦合（改则必须重烘）。

## 3. 功能需求与验收（每条需求对应一个可测指标）

| 需求 | 验收方式 | 当前状态 |
|---|---|---|
| FR1 模型能构建、前向、反向 | `check_hw_config.py --forward-test --deploy-fuse` PASS | 已验证（16.11M 参数） |
| FR2 单步训练 loss 有限 | `smoke_train.py --steps 1` 11 loss / 174 梯度全 finite | 已验证 |
| FR3 真实网格烘焙 | `bake_bev_grid.py --meta` 返回 0，覆盖率达标 | **未做**（现为合成网格） |
| FR4 端到端导出 | `export_end2end_onnx.py` conformance 5/5、rank≤4、ORT 对拍 ≤ 阈值 | 已验证（548 节点，ORT ≤ 1.42e-3 m） |
| FR5 完整训练收敛 | dist_train 跑完，loss 单调下降、无 NaN | **未做** |
| FR6 离线精度达标 | 拓扑方向判定后，TOP_lsls/mAP 掉点 ≤ 负责人设定阈值（A/B 后定） | **未做** |
| FR7 板端推理 | J6B/M57/QC8775 上跑通，延迟/带宽有 profiling 数字 | **未做** |
| FR8 标定漂移监控 | `dump_img_metas` 报多帧标定漂移，非 0 阻断烘焙 | 工具已有，未接自动触发 |

非功能需求：P99 延迟、单位推理成本、显存/算力上限均**待板端 profiling 后定基线**；可用性 = 导出 conformance 门 + shape guard 硬失败（宁可失败不用错网格）。

## 4. 验收标准（上线门槛）

1. P0-1 拓扑损失方向已通过 `complement_target` 默认 False 修正；仍需真实数据 1-epoch A/B 最终确认。
2. FR5/FR6/FR7 三条全部从"未做"转"通过"，且数字有出处。
3. 旧权重不可迁移已确认为已知代价（D5），无"偷偷沿用旧 ckpt"。
4. 参数计数已统一为当前代码实测 **12.50M**。

## 5. 风险与回滚

- **精度不达标**：回退到公版 R50 baseline 配置（`LaneSegNet-main` 的 `lanesegnet_r50_8x1_24e_olv2_subset_A.py`），这是唯一有 mAP/TOP 参照的退路。
- **拓扑损失方向错**：只翻一处（loss 的 target 或 format_results 的输出），不两处都翻，用 1-epoch A/B 判定后回滚。
- **量化掉点超阈值**：坐标/拓扑头退回 fp16 子图，不强行 int8。
- **烘焙 LUT 漂移**：shape guard 硬失败阻断上线，回滚 = 重烘 LUT 后重导。
