# 02 · 系统架构文档

## 1. 目的与范围

定义系统由哪些组件构成、数据怎么流、瓶颈和故障域在哪。覆盖训练与推理两段的静态架构；不覆盖具体算子实现（见 04 详细设计）和运维细节（见 08）。

## 2. 关键决策与约束（每个选型一句"为什么不选另一个"）

| 选型 | 决策 | 为什么不选另一个 |
|---|---|---|
| 视图变换 | `SimpleBEVConstructer`（per-sample LUT + 单次 2D GridSample，fusion_mode 默认 max） | BEVFormer 每帧重算参考点 + MSDeformAttn，动态 reduce 与融合算子被工具链拒绝；gather 路线在无纹理单元板上是备选，但当前目标板有 GridSample 就用原生 |
| 车道注意力 | 12 物理锚点确定性读取 | LaneAttention 的 MSDeformAttn 是融合算子；锚点位置就是上一步回归的几何，无学习偏移 |
| 自注意力 | rank-32 线性注意力 | DETR 全配对 softmax 要 40×40 打分矩阵；线性注意力 KᵀV 仅 32KiB 驻留片上 |
| 归一化 | PreLinearNorm（训练 per-channel 统计 + 推理静态 affine） | nn.LayerNorm 导出成 ReduceMean/Pow/Sqrt/Div 链（J6 上 Pow 是 BPU-N） |
| 坐标更新 | `clamp(x+α·tanh(Δ))` 有界残差 | inverse_sigmoid 级联在 int8 下分辨率非均匀 27017×（最坏 2.31m/LSB） |
| 拓扑头 | rank-64 双线性 + 平方距离门 | 上游 200×200 配对 MLP 5.32 GMAC + 39.1MB 激活 |
| 骨干 | RegNet_X_800MF + SingleScalePAFPN | R50 更重且要 4 级 FPN；单尺度 stride-8 已是当前链唯一消费的 level |

## 3. 组件与数据流

```
OpenLane-V2 (data/)
   │ data_process.py
   ▼
*.pkl (data_dict) ──► Dataset ──► pipeline (crop/letterbox/pad 常数)
   │                                    │
   │                              BuildBEVGrid (loader, per sample) ──► bev_grid
   │                                    │
   │                              dump_img_metas.py / bake_bev_grid.py
   │                                    ▼
   │                           export reference LUT (explicit input)
   ▼
train.py ──► RegNet_X_800MF ──► SingleScalePAFPN ──► SimpleBEVConstructer
                 └─► HardwareFriendlyLaneDecoder (2层×40query×12锚点)
                        └─► LaneSegHead (分类/坐标/线型/mask)
                              └─► GatedRelationshipHead (40×40 拓扑)
   │
   ▼
export_end2end_onnx.py ──► 端到端 ONNX（6 输出）──► J6B/M57/QC8775 NPU
                              host 侧后处理：get_lanes / NMS / top-k
```

形状链路（256×704，7 相机，stride 8）：`img(1,7,3,256,704)` → backbone stride 8/16/32（128/288/672 ch）→ PAFPN 单 stride-8 map（256,32,88）→ SimpleBEV `(B,128,64,128)` → `(B,8192,128)` → decoder 3 层 40 query → head 40×72 维 → topology `(B,40,40)`。

## 4. 瓶颈定位与扩展性拐点

- **训练瓶颈**：完整反向（SimpleOCC 同栈实测约 82% 时间在反向，前向仅 7%）。删辅助模块对训练速度无效，加速要靠分布式/混合精度，不是减结构。
- **推理瓶颈（已被削的三处）**：BEV 采样（原 BEVFormer 每帧动态投影）、车道注意力（原 1.53 GMAC/层）、拓扑头（原 5.32 GMAC）。削后剩余大头是 RegNet_X_800MF + PAFPN 的卷积和 4 个 GridSample。
- **扩展性拐点**：query 数从 40 上调会平方级放大线性注意力与拓扑头；BEV 网格 64×128 上调会线性放大 GridSample 与 head 卷积。输入分辨率改变必须重烘 LUT（强耦合，见风险）。
- **单点**：烘焙 LUT。错了全错且输出"看着合理"——靠 shape guard + `check_cam_order` + 覆盖率检查硬失败兜底。

## 5. 风险与回滚

- **LUT 漂移/错配**：shape guard 硬失败。回滚 = 用 `dump_img_metas` 重烘后重导。
- **GridSample 在某板回退 CPU**：目标板若实测不支持，回退到 gather/baked 路线（历史实现已被删，需从 CHANGES 恢复）。这是 D1 的隐含风险，板端 profiling 必须第一个验证 GridSample 是否真在纹理单元上跑。
- **单尺度 FPN 掉精度**：这是模型容量改动，回滚 = 恢复多级 FPN 并重烘 stride-8 网格（`--stride 8`）。
