# tools 索引

34 个脚本，按"什么时候用"分组。依赖一栏来自实际 import 统计：

- `-` : 只要 torch / numpy（可在没有 mmcv 的机器上跑）
- `onnx` : 另需 onnx / onnxruntime
- `mm` : 需要完整的 mmcv + mmdet3d 环境（`tools/setup_env.sh`）
- `other` : 另需 openlanev2 / opencv 等数据侧依赖

当前状态、已修问题与剩余风险见 [`docs/PROJECT_STATUS.md`](../docs/PROJECT_STATUS.md)。

## 一、日常入口

| 脚本 | 依赖 | 用途 |
|---|---|---|
| `train.py` / `dist_train.sh` | mm | 标准训练入口；`dist_train.sh` 已固定唯一配置与 work_dir |
| `test.py` / `dist_test.sh` | mm | 标准评估入口（`--eval` 需 openlanev2 评测栈） |
| `train_mps.py` / `test_mps.py` | mm | Apple Silicon 单卡训练/评估 |
| `mps_utils.py` | mm | 上述 MPS 入口的公共件 |
| `train_mps.sh` / `run_mps_checks.sh` | mm | MPS 便利脚本 |
| `setup_env.sh` | - | 建环境；`--check` 只打印版本 |

## 二、数据与网格（边缘链的前置产物）

| 脚本 | 依赖 | 用途 |
|---|---|---|
| `dump_img_metas.py` | mm | 跑真实 test pipeline 导出 `img_metas`，是烘焙网格的权威输入 |
| `bake_bev_grid.py` | - | 烘焙常数网格。`--meta` 烘焙、`--pkl` 只校验标定是否恒定、`--synthetic` 冒烟 |
| `make_synthetic_sample.py` | other (cv2) | 造一份 OpenLane-V2 格式小样本 |
| `download_openlane_v2_sample.sh` | - | 拉官方 sample |
| `download_openlane_v2_subset.sh` | - | 拉 `image_0`（~14GB）和 Map Element Bucket 的 `-ls` 标注（~252MB）并解压；`--suggested` 加 sample/info |
| `prepare_openlane_v2_subset_2to8.py` | other (shapely) | 按 segment 2:8 重划分已解压的分包，写 `local_2to8_*_lanesegnet.pkl` |
| `data_process.py` | other (shapely) | 上游的 pkl 生成脚本（openlanev2 包可选） |

基线配置要求网格按 stride 8、`num_z=2` 烘：

```bash
python tools/dump_img_metas.py \
    --config projects/configs/lanesegnet_regx800m_olv2_subset_A.py \
    --out work_dirs/img_metas_sample.pkl
python tools/bake_bev_grid.py --meta work_dirs/img_metas_sample.pkl \
    --out work_dirs/bev_grid_olv2_nz2_256x704_s8.npz --num-z 2 --stride 8
```

`work_dirs/bev_grid_olv2_nz2_256x704_s8.npz` 目前是 **synthetic** 网格（256×704、stride 8、
覆盖率 95.5%），只证明形状链路，不能用于验收。

## 三、导出 ONNX

| 脚本 | 依赖 | 导出的图 |
|---|---|---|
| `export_end2end_onnx.py` | mm + onnx | 整图：images → `cls_prob / lane_coords / mask_prob / left/right_type_prob / lsls_adj` |
| `export_edge_full_model.py` | mm + onnx | 整图第一段：image → BEV |
| `export_edge_onnx.py` | onnx | 逐模块：BEV 构造、解码层、拓扑头；带算子分级审计与 ORT 对拍 |
| `export_hw_onnx.py` | mm + onnx | 融合后的 `PreLinearNormDecoderLayer`、`SingleScalePAFPN`、门控拓扑头 |
| `tidy_onnx.py` | onnx | 删 `Identity`、`Pow(x,2)→Mul`，`--verify` 逐输出对拍 |
| `consolidate_onnx.py` | onnx | strict shape inference、固化 `value_info`、rank>4 硬失败 |

先跑模块级（快、能定位），再跑整图：

```bash
python tools/export_hw_onnx.py --out work_dirs/hw_onnx
python tools/export_end2end_onnx.py projects/configs/lanesegnet_regx800m_olv2_subset_A.py \
    --grid work_dirs/bev_grid_hw_256x704_s8_nz2_64x128.npz --img-h 256 --img-w 704 --deploy-fuse
```

当前实测（256×704，QC8775）：解码层 54 节点、PAFPN 12、拓扑头 38；整图 548 节点、
9 个 `GridSample`、conformance 5/5 PASS。

## 四、建模/训练冒烟

| 脚本 | 依赖 | 用途 |
|---|---|---|
| `check_hw_config.py` | mm | 用基线配置构建 + `--forward-test`（可加 `--deploy-fuse`） |
| `check_env.py` | mm | 环境 + 真实模型 + BEV 前向 |
| `check_mps_model.py` | mm | MPS 上整模型前向 |
| `check_mps_modules.py` | - | MPS/CPU 上边缘模块的前向 + 反向 |
| `smoke_train.py` | mm | 合成 GT 上走一步训练（默认 256×704 s4 网格） |
| `verify_dead_nodes.py` | onnx | 检查 ONNX 中不可达输出节点的死分支 |
| `verify_bev_fusion.py` | torch | 验证 mask/sum/mean/max 融合与显式 GridSample 一致 |
| `verify_per_sample_grid.py` | mm | 验证 loader 逐样本 grid 随标定变化 |
| `verify_resize_projection.py` | mm | 逐相机 letterbox 投影/crop 平移回归（防 P0） |
| `smoke_train_dataset.py` | mm | 真实 dataset + pipeline 的训练一步（默认 256×704 s4 网格） |

推荐的最小回归：

```bash
python tools/check_hw_config.py --forward-test --deploy-fuse
python tools/smoke_train.py --steps 1
python tools/smoke_train_dataset.py --tiny --steps 1
```

## 五、探针（改完代码先跑）

| 脚本 | 依赖 | 证伪什么 |
|---|---|---|
| `verify_topology.py` | - | 门控拓扑头：门控严格为零、双线性形式、有向性、ONNX 无 Pow/Sqrt |
| `verify_prelinear.py` | - | `PreLinearNorm` 融合是否精确、线性注意力是否等价 |
| `verify_op_hygiene.py` | mm + onnx | 解码器算子改写：无 LN/Sqrt/Pow/NonZero/ScatterND 残留 |
| `verify_mps_costs.py` | mm | MPS 版 match cost 与 mmdet 原版的一致性 |
| `check_edge_assumptions.py` | - | 常数网格的前提（标定恒定、覆盖率、stride/尺寸对齐） |

**注意**：`verify_topology.py` 和 `verify_prelinear.py` 现在真正只依赖 torch——
它们通过 `tools/export_edge_onnx.load_edge_modules()` 按文件加载模块，绕开了
`projects.lanesegnet` 父包的 mmcv 导入。`verify_op_hygiene.py` 仍需要 mmcv，
因为它要导出 transformer 包装层。

## 六、约定

- 探针写成"能失败"的形式：带负对照（例如 fp16 的 `inverse_sigmoid` 必须真的溢出），
  否则一条永远通过的检查等于没有。
- 所有产物写 `work_dirs/`，不要写进仓库树。
- 新增脚本前先看这张表：能并进已有入口的，不要新开文件。

- `verify_architecture_contract.py`：锁定 RegNet_X_800MF/3 层/64×128/40 query/per-sample LUT 的架构契约。

- `export_temporal_streaming_onnx.py`：导出 25 current + 15 temporal 的有状态流式 ONNX（冷启动用 `temporal_valid=0`）。
- `test_temporal_query_pipeline.py`：验证 temporal manager 的冷启动/热追踪形状与 finite。

- `verify_npu_ops.py`：审计导出图中的比较/逻辑/稀疏控制算子，失败返回非 0。

- `verify_anchor_mapping.py`：验证 align_corners=False 下锚点像素中心映射（u=0→pixel 0，u=1→pixel W-1）。
