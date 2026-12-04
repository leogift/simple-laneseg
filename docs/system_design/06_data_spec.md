# 06 · 数据规格说明（Data Spec）

## 1. 目的与范围

训练/评测用的 OpenLane-V2 数据从哪来、怎么划分、怎么防泄漏、怎么保证血缘可追溯。不覆盖数据采集本身（数据是公开基准）。

## 2. 关键决策与约束

| 决策 | 理由 |
|---|---|
| 用 OpenLane-V2 subset_A（`data_dict_subset_A_*_lanesegnet.pkl`） | 公版 LaneSegNet 的官方训练/评测协议，mAP/TOP 同口径可比 |
| `*_lanesegnet.pkl` ≠ OpenLane-V2 官方的 `*_ls.pkl` | 生成脚本不同，label 结构不同，混用会破坏 `LaneSegHead.loss` 契约 |
| 烘焙权威来源是 `--meta`（真实 test pipeline 导出的 img_metas），不是 pkl 重算 | pkl 重算 crop/scale 等于复制一份管线逻辑，早晚漂 |
| 评测需 Linux（`--eval` 依赖旧 ortools.pywrapgraph），macOS arm64 跑不了 | 这是环境边界，不是数据问题 |

## 3. 数据来源与管线

```
OpenLane-V2 (v2.1.0) ── data_process.py ──► data_dict_subset_A_{train,val}_lanesegnet.pkl
                                              └─► Dataset ──► pipeline（CropFrontViewForAv2 / Letterbox 256x704 / Pad 常数）
```

标定：`info['sensor'][cam]` 的 intrinsic/extrinsic 全场一致；管线只做固定 crop/letterbox/pad，并**逐相机**更新 `lidar2img`/`cam_intrinsic`（相机 0 的裁剪范围与其他相机不同）。`dump_img_metas` 的多帧漂移检查非 0 即阻断烘焙。

## 4. 划分与防泄漏

- 官方 train/val 划分：`data_dict_subset_A_train` / `_val`，不自行重划。
- 防泄漏点：烘焙 LUT 只来自标定，**不含任何 label**；若把 val 帧的标定/图像混进训练 LUT 烘焙，属泄漏，须用 train 侧 img_metas 烘焙训练用 LUT。
- 时序：训练 `queue_length=3`，`union2one` 提供逐帧 `bev_grid`、`ego_motion_mats` 和 `gt_queue`；`forward_train` 逐帧前向并回传 temporal state。val/test 仍为 queue=1，尚未做时序评测。

## 5. 版本与血缘

- 数据版本：OpenLane-V2 v2.1.0（官方 devkit，修复了 TOP 指标的 loophole）。
- LUT 版本：`bev_grid_*.npz` 与输入分辨率 / stride / num_z / 相机顺序绑定，任一变化重烘；逐样本网格由 loader 的 `BuildBEVGrid` 按当前标定/分辨率/增强实时生成；
- ckpt 版本：语义改动（PreLinearNorm 等）后旧 ckpt 不可迁移，血缘上标"重训基线"。

## 6. 质量检查与回滚

| 检查 | 方式 | 回滚 |
|---|---|---|
| 标定漂移 | `dump_img_metas --check N` 报多帧漂移，非 0 阻断 | 停止烘焙，排查数据 |
| 相机顺序 | `SimpleBEVConstructer._check_camera_order` 对比真实 filename 父目录名与 LUT `cam_names` | 报错后修正数据顺序或重烘 |
| 网格覆盖率 | `bake_bev_grid` 输出逐相机有效率 | 覆盖率异常则查管线 crop/pad |
| 数据盘空间 | subset_A 解压约 150GB，沙箱 8.4GB 放不下 | 在 Mac/GPU 机下载后放 `data/` |
