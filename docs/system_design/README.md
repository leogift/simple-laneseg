# LaneSegNet NPU 系统设计文档

> 当前唯一配置 `projects/configs/lanesegnet_regx800m_olv2_subset_A.py`：RegNet_X_800MF（frozen stem+stage0）+ SingleScalePAFPN(stride-8) + SimpleBEVConstructer(逐样本 LUT + 原生 GridSample + max 融合) + NPULaneDecoder(3 层 × 40 query = 25 current + 15 temporal × 12 锚点, 秩 32 线性注意力) + LaneSegHead(8 点 × 3 坐标 × 3 线 = 72 维) + GatedRelationshipHead(rank-64 双线性 + 距离门, `complement_target=False`)。规模 **16.11M 参数 / 546 ONNX 节点**（256×704），4 个 GridSample，conformance 5/5。以 config/代码为准，数字未在本会话重跑。

## 本目录

| 文件 | 内容 |
|---|---|
| `01_requirements_spec.md` – `09_design_review.md` | 系统设计文档（需求/架构/接口/设计/实施/数据/评估/运维/评审，按当前状态更新） |
| `../report/lanesegnet_ml_systems_review_2026-12.md` | 代码审查：当前风险与优先级 |

## 权威性说明

与 config/代码冲突时以代码为准。root `README.md` 与当前 config 均为 16.11M / 546；旧文档中的 12.50M / 432、15.54M / 429 属于历史迭代。本会话未跑任何训练/评测/导出/上板，规模数字均为仓库记录的二手工实测。
