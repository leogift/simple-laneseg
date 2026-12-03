# 03 · 接口契约文档

## 1. 目的与范围

定义系统内外交互的契约：模型输入输出张量、数据契约、离线接口，以及版本与兼容规则。覆盖训练、导出、推理三段；不覆盖训练内部各模块的 Python 接口（那是 04 详细设计）。

## 2. 关键决策与约束

| 决策 | 理由 |
|---|---|
| 后处理（get_lanes/NMS/top-k）留在 host 侧，不进图 | NPU 图内只做可静态化的密集预测；峰值提取/解码是 host 逻辑 |
| `bev_grid` 作为**额外模型输入**；训练/评测由 loader 逐样本生成，模型不注册全局 buffer | 导出图输入是 img + bev_grid 两个；逐样本 LUT 与标定/分辨率/增强解耦 |
| 输出张量已做 sigmoid | 6 个输出是概率/坐标，不是 logit，host 侧不再做激活 |

## 3. 接口定义

### 3.1 端到端推理图（`export_end2end_onnx.py` 产物）

输入：

| 名 | 形状 | dtype | 说明 |
|---|---|---|---|
| `img` | (7,3,256,704) | fp32 | 7 相机 letterbox 后拼批 |
| `bev_grid` | (7,128,128,2) 或按 batch 扩展的 5D | fp32 | loader `BuildBEVGrid` 按当前样本的标定/分辨率/增强实时构建 `bev_grid`；导出图由调用方指定的输入尺寸、标定和 BEV 分辨率生成 LUT |

输出（6 个，全部已 sigmoid）：

| 名 | 形状 | 语义 |
|---|---|---|
| `cls_prob` | (1,40,2) | 车道段存在概率（前景/背景） |
| `lane_coords` | (1,40,72) | 40 条 × (8 点 × 3 坐标 × 3 线)，米制，须由 MetricCoordTransform 反归一化 |
| `mask_prob` | (1,40,64,128) | BEV 实例掩码 |
| `left_type_prob` / `right_type_prob` | (1,40,3) | 左右边界线型 |
| `lsls_adj` | (1,40,40) | 车道段拓扑邻接概率 |

### 3.2 数据契约

- 训练数据：`data_dict_subset_A_{train,val}_lanesegnet.pkl`，`img (1,7,3,H,W)`、`gt_lanes_3d (2,72)`、`gt_instance_masks (2,64,128)`，与 `LaneSegHead.loss` 约定一致。
- 标定：内外参来自 OpenLane-V2 的 `info['sensor'][cam]`；管线做固定 crop / letterbox / pad，并**逐相机更新 `lidar2img`/`cam_intrinsic`**。训练/评测的 `BuildBEVGrid` 按样本使用更新后的标定生成 `bev_grid (7,128,128,2)`；导出仍可把某个权威 LUT 作为 `bev_grid` 输入。

### 3.3 版本与兼容规则

| 变更类型 | 判定 | 动作 |
|---|---|---|
| 改输出张量形状/语义（如 query 数 40→N、点 10→M、坐标轴顺序） | 破坏性 | 升 major，host 后处理同步改，重烘 LUT |
| 新增可选输出/新增可选输入 | 兼容 | 升 minor |
| 改数值语义（PreLinearNorm 参数化、有界残差、k 激活） | 破坏性 | 升 major，**旧权重不可迁移**，必须重训 |
| 改算子实现但数值等价（有探针证明） | 兼容 | 升 patch |

## 4. 验收标准

1. 导出图 conformance 5/5（static inputs / no NonZero / no ScatterND / no Pow / no blocked），rank≤4、unranked=0。
2. ORT 对拍逐输出 ≤ 阈值（当前 cls 2.98e-08 / coords 1.038e-3 m / mask 4.47e-06 / type 5.96e-08 / adj 3.28e-06）。
3. 每张导出图跑 strict shape inference，rank>4 硬失败。
4. 破坏性变更都触发"重烘 LUT + 重训 + host 后处理同步"三件事，缺一即阻断。

## 5. 风险与回滚

- **接口漂移**：ONNX 随代码/权重漂移，形状对但数值错。回滚 = 导出前快照 ckpt + 记 hash，对拍失败即退回上一版 ckpt 重导。
- **int16 网格被 constant folding 折回 fp32**：导出器必须关折叠并校验 initializer dtype，否则静默失去 int16 收益。回滚 = 关 `do_constant_folding` 重导。
- **host 后处理与图输出语义不一致**（拓扑方向疑点）：这是契约层风险，见 01/05 的 P0-1，回滚 = 只翻一处后重评。
