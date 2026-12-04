> [!IMPORTANT]
> 🌟 Stay up to date at [opendrivelab.com](https://opendrivelab.com/#news)!

<div align="center">

# LaneSegNet: Map Learning with Lane Segment Perception for Autonomous Driving

[![arXiv](https://img.shields.io/badge/arXiv-2312.16108-479ee2.svg)](https://arxiv.org/abs/2312.16108)
[![OpenLane-V2](https://img.shields.io/badge/GitHub-OpenLane--V2-blueviolet.svg)](https://github.com/OpenDriveLab/OpenLane-V2)
[![LICENSE](https://img.shields.io/badge/license-Apache_2.0-blue.svg)](./LICENSE)

![lanesegment](figs/lane_segment.jpg "Diagram of Lane Segment")

</div>

> - :mailbox_with_mail: Primary contact: [Tianyu Li](https://sephyli.github.io/) ( tianyu@opendrivelab.com )
> - [arXiv paper](https://arxiv.org/abs/2312.16108) | [OpenReview](https://openreview.net/forum?id=LsURkIPYR5), ICLR 2024
> - [Blog (Zhihu)](https://zhuanlan.zhihu.com/p/678596087)

## Highlights

:fire: We advocate **Lane Segment** as a map learning paradigm that seamlessly incorporates both map :motorway: geometry and :spider_web: topology information.

:checkered_flag: **Lane Segment** and **`OpenLane-V2 Map Element Bucket`** serve as a track in the **`CVPR 2024 Autonomous Grand Challenge`**.

> - Official website: :globe_with_meridians: [AGC2024 Mapless Driving](https://opendrivelab.com/challenge2024/#mapless_driving)
> - Evaluation server: :hugs: [Hugging Face](https://huggingface.co/spaces/AGC2024/mapless-driving-2024)

This repository can be used as a starting point for Mapless Driving track.



## News
- **`[2023/12]`** LaneSegNet [paper](https://arxiv.org/abs/2312.16108) is available on arXiv. Code is also released!

---

![method](figs/pipeline.png "Pipeline of LaneSegNet")

<div align="center">
<b>Overall pipeline of LaneSegNet</b>
</div>

## Edge-NPU port (this fork)

This fork is trimmed to one deployable baseline:
`projects/configs/lanesegnet_regx800m_olv2_subset_A.py` (RegNet_X_800MF + SingleScalePAFPN +
SimpleBEV + 3-layer 40-query hardware decoder + gated topology head). Every other config,
the BEVFormer package, the MapTR third-party tree and the baseline decoder/attention
paths have been removed. The remaining hardware-facing modules are:

- `SimpleBEVConstructer` — SimpleBEV back-projection fed directly to native
  `GridSample` (Horizon J6B / Axera M57 / Qualcomm QC8775 texture or bilinear
  unit). The current baseline is **BEV 64×128, `num_z=2`**, so the LUT is
  `(7,128,128,2)` where `128 = num_z * bev_h`; one 2D `GridSample` covers all
  cameras and height layers, then height layers are folded back into channels
  to produce `(1,128,64,128)`. Multi-camera overlap is fused with
  **elementwise MAX** by default (`fusion_mode` also supports `sum` and
  `masked_mean`; masked mean uses `<1.0` validity, a masked numerator and
  `EPS=1e-4`). For deployment export the per-sample LUT is **one extra model
  input** (`bev_grid`). Training/validation builds a per-sample `bev_grid` in
  the loader (`BuildBEVGrid`) from that sample's post-crop/letterbox
  calibration; there is no global static grid path in the model. No
  gather/baked/int16 alternative remains in this module.
- `NPULaneSegTransformer` / `NPULaneDecoder` — 40 queries split as **25 current
  + 15 temporal** when the temporal manager is enabled, **3 decoder layers**;
  cross attention is a deterministic read at 12 physical keypoints, self
  attention is **rank-32** linear attention (no 40×40 score matrix). The 4×4
  ego-motion warp and cold/hot state use multiplicative valid masks, not a
  Python `if` in the exported graph. `forward_train` now runs the queue frame
  by frame (`queue_length=3`) and returns the decoder `history_states` /
  `history_refs` into the temporal manager for the next frame. The dataset
  keeps per-frame GT in `gt_queue`; `forward_train` applies the lane and
  topology losses to every queue frame (averaged), so the temporal state gets
  direct supervision instead of only a final-frame gradient. A temporal-slot
  assignment-consistency penalty is added when both frames assign the slot.
- `PreLinearNorm` / `PreLinearNormDecoderLayer` — per-channel statistics during
  training with a static affine at inference, foldable into the neighbouring
  `Linear`; `deploy_fuse()` leaves no runtime normalisation node.
- `GatedRelationshipHead` — rank-64 bilinear topology head, per-lane
  `C→128→64` MLP, and a rank-64 pair MLP over the elementwise interaction
  `t_i * h_j` plus per-side linear terms, times a pure-arithmetic
  **quadratic** distance gate (`dist_cutoff=8.0`): no `NonZero` and no `Sqrt`.
- Bounded residual coordinate update — `clamp(x + alpha*tanh(delta), margin, 1-margin)`
  instead of the `sigmoid(inverse_sigmoid(x)+delta)` cascade: no `Log`, no division by `1-x`.
- Export-time conformance (J6B / M57 / QC8775): static inputs / native
  `GridSample` / no `NonZero` / no `ScatterND` / no `Pow` / no blocked op;
  `Pow(x,2)` is rewritten to `Mul(x,x)`. Every export runs strict ONNX shape
  inference, requires every inferred tensor rank<=4 and zero unranked values,
  then applies safe `onnxoptimizer` fusions (Conv+BN, consecutive
  transpose/squeeze/slice/concat, nop expand/reshape/cast).

Measured on the current tree (2026-12-03): **16.11 M parameters**; stateless
end-to-end ONNX **546 nodes** (256×704, QC8775), 4 `GridSample`, `Div=3`,
`Sqrt=0`, `Shape=0`, `rank>4=0`, conformance 5/5 PASS, ORT max|diff| ≤
1.42e-3 m. BEV input/output: `bev_grid (7,128,128,2)`,
`mask_prob (1,40,64,128)`. The 64×128 / `num_z=2` / FP32 grid is about
**0.875 MiB (≈0.9 MB)** when shipped as an external tensor. The optional
stateful export adds `prev_temp_queries`, `prev_temp_refs`, `ego_motion_mat`
and `temporal_valid` inputs, and returns `next_temp_queries` /
`next_temp_refs`; it is a separate graph, not the stateless deployment default.
No accuracy number exists yet (no real training run).

End-to-end export with random weights/input (dense predictions, all heads):

```bash
python tools/export_end2end_onnx.py projects/configs/lanesegnet_regx800m_olv2_subset_A.py \
    --grid work_dirs/bev_grid_hw_256x704_s8_nz2_64x128.npz \
    --img-h 256 --img-w 704 --bev-h 64 --bev-w 128 --deploy-fuse

# Optional stateful 25 current + 15 temporal graph (cold start: valid=0)
python tools/export_temporal_streaming_onnx.py \
    projects/configs/lanesegnet_regx800m_olv2_subset_A.py \
    --grid work_dirs/bev_grid_hw_256x704_s8_nz2_64x128.npz \
    --out work_dirs/full_onnx/simplelaneseg_temporal_streaming.onnx
```

The default target is QC8775; `--target j6b` and `--target m57` select the other targets.
The current graph I/O is:

```text
input   img       (7, 3, 256, 704)
input   bev_grid  (7, 128, 128, 2)   # H = num_z(2) * bev_h(64)
output  cls_prob        (1, 40, 2)
output  lane_coords     (1, 40, 72)
output  mask_prob       (1, 40, 64, 128)
output  left_type_prob  (1, 40, 3)
output  right_type_prob (1, 40, 3)
output  lsls_adj        (1, 40, 40)
```

The backbone is instantiated with torchvision `regnet_x_800mf` ImageNet weights
(`pretrained=True`). In an offline environment, pre-populate the torchvision
weight cache or set `pretrained=False` explicitly.

Quick self-checks that do not need real data:

```bash
python tools/verify_architecture_contract.py
python tools/check_hw_config.py --forward-test --deploy-fuse
python tools/smoke_train.py --steps 1
python tools/smoke_train_dataset.py --tiny --steps 1
python tools/verify_topology.py        # works without mmcv
python tools/verify_prelinear.py       # works without mmcv
python tools/verify_bev_fusion.py
python tools/test_temporal_query_pipeline.py
python tools/verify_npu_ops.py work_dirs/full_onnx/lanesegnet_r18_random_end2end.onnx
python tools/verify_dead_nodes.py work_dirs/full_onnx/lanesegnet_r18_random_end2end.onnx
```

Environment and target notes: [`docs/edge_npu/HW_FRIENDLY.md`](docs/edge_npu/HW_FRIENDLY.md).

Where to start reading:

- [`docs/system_design/README.md`](docs/system_design/README.md) — current system
  architecture, contract and verification index. **Read this first.**
- [`tools/README.md`](tools/README.md) — index of the scripts: dependencies, purpose,
  and the canonical command for each.
- [`docs/edge_npu/HW_FRIENDLY.md`](docs/edge_npu/HW_FRIENDLY.md) and
  [`docs/edge_npu/SIMPLE_BEV.md`](docs/edge_npu/SIMPLE_BEV.md) — NPU-facing module
  notes and current BEV/LUT behavior.
- [`docs/report/lanesegnet_ml_systems_review_2026-12.md`](docs/report/lanesegnet_ml_systems_review_2026-12.md)
  — code-backed ML-systems review, temporal gaps and prioritized fixes.
- [`CHANGES.md`](CHANGES.md) — change history (historical record, not current state).

## Table of Contents
- [Model Zoo](#model-zoo)
- [Prerequisites](#prerequisites)
- [Installation](#installation)
- [Prepare Dataset](#prepare-dataset)
- [Train and Evaluate](#train-and-evaluate)
- [License and Citation](#license-and-citation)

## Model Zoo

> [!NOTE]
> The evaluation results below are based on OpenLane-V2 devkit `v2.1.0`. In this version, we have addressed a loophole in the TOP metric, which caused the TOP<sub>lsls</sub> value to be significantly higher than what was reported in the paper.  
> For more details please see issue [#76](https://github.com/OpenDriveLab/OpenLane-V2/issues/76) of OpenLane-V2.

### Performance in LaneSegNet paper

|   Model    | Epoch |  mAP  | TOP<sub>lsls</sub> | Memory | Config | Download |
| :--------: | :---: | :---: | :----------------: | :----: | :----: | :------: |
| LaneSegNet (upstream R50) | 24 | 33.5 | 25.4 | 9.4G | [config](https://github.com/OpenDriveLab/LaneSegNet/blob/main/projects/configs/lanesegnet_r50_8x1_24e_olv2_subset_A.py) | [ckpt](https://huggingface.co/OpenDriveLab/lanesegnet_r50_8x1_24e_olv2_subset_A/resolve/main/lanesegnet_r50_8x1_24e_olv2_subset_A.pth) / [log](https://huggingface.co/OpenDriveLab/lanesegnet_r50_8x1_24e_olv2_subset_A/resolve/main/20231225_213951.log) |

> The mean AP is between lane segment and pedestrian crossing.

## Prerequisites

- Linux (training / full evaluation) or macOS arm64 (MPS smoke tests)
- Python 3.8+
- PyTorch 2.x (`tools/setup_env.sh` pins 2.4.1 on Linux; the macOS venv uses
  2.2.2 — both are verified)
- mmcv-full 1.7.x, mmdet 2.28.2, mmdet3d 1.0.0rc6, mmsegmentation 0.30.0

## Installation

Use the repository's pinned environment instead of installing upstream's
older mm-series pins:

```bash
bash tools/setup_env.sh          # install/refresh the verified stack
bash tools/setup_env.sh --check  # print versions
```

`setup_env.sh` builds `mmcv-full` 1.7.2 against the local torch, relaxes
mmdet3d 1.0.0rc6's mmcv cap, and installs the runtime extras (including
onnx/onnxruntime). `requirements.txt` is a reference list, not a blind
`pip install -r`: `openlanev2` pins an old ortools, while the script installs
a modern ortools plus a small `pywrapgraph` shim. For the macOS-arm64 specifics
(mmcv 1.7.0 build patches, evaluation limitation) see
[`docs/edge_npu/HW_FRIENDLY.md`](docs/edge_npu/HW_FRIENDLY.md).

## Prepare Dataset

Following [OpenLane-V2 repo](https://github.com/OpenDriveLab/OpenLane-V2/blob/v2.1.0/data) to download the **Image** and the **Map Element Bucket** data. Run the following script to collect data for this repo. 

> [!IMPORTANT]
> 
> :exclamation: Please note that the script for generating LaneSegNet data is not the same as the OpenLane-V2 Map Element Bucket. The `*_lanesegnet.pkl` is not the same as the `*_ls.pkl`.
> 
> :bell: The `Map Element Bucket` has been updated as of October 2023. Please ensure you download the most recent data.

```bash
cd LaneSegNet
mkdir data

ln -s {Path to OpenLane-V2 repo}/data/OpenLane-V2 ./data/
python ./tools/data_process.py
```

After setup, the hierarchy of folder `data` is described below:
```
data/OpenLane-V2
├── train
|   └── ...
├── val
|   └── ...
├── test
|   └── ...
├── data_dict_subset_A_train_lanesegnet.pkl
├── data_dict_subset_A_val_lanesegnet.pkl
├── ...
```

## Train and Evaluate

### Bake the constant BEV grid (required once)

There is no global grid path in the model. The deploy-time reference LUT used by
the examples is `work_dirs/bev_grid_hw_256x704_s8_nz2_64x128.npz`; the file in
`work_dirs/` is a **synthetic** 256×704 / stride-8, BEV 64×128 grid for
shape-level checks only. Before training on real data, bake the authoritative
grid from the real test pipeline:

```bash
python tools/dump_img_metas.py --config projects/configs/lanesegnet_regx800m_olv2_subset_A.py \
    --out work_dirs/img_metas_sample.pkl
python tools/bake_bev_grid.py --meta work_dirs/img_metas_sample.pkl \
    --out work_dirs/bev_grid_hw_256x704_s8_nz2_64x128.npz \
    --bev-h 64 --bev-w 128 --num-z 2 --stride 8
```

Any change to crop / scale / pad / input resolution is reflected by the
loader-side `BuildBEVGrid`; an export-time reference LUT must be regenerated.

### Per-sample BEV grid (loader-side)

The training/test loader builds `bev_grid` for each sample from the current
post-crop/letterbox `lidar2img`, `pad_shape`, BEV resolution and any
`bev_grid_affine` set by geometric augmentation. The model has no global
`grid_path`; export callers supply the grid explicitly.

The training pipeline collects both `ego_motion_mat` and the per-frame
`ego_motion_mats`: `get_data_info` emits an identity fallback, and `union2one`
replaces them with the queue's relative 4x4 poses derived from `can_bus`
(`p_curr = R(-yaw) @ (p_prev - t)`). `CustomCollect3D` stacks the per-frame
`bev_grid` and `ego_motion_mats`; `union2one` also carries each frame's GT in
`gt_queue`. `forward_train` walks the queue, carries `history_states/history_refs`
into the temporal manager, and applies per-frame lane/topology losses averaged
over the queue. Cold start is `temporal_valid=0`; hot frames use the previous
output state.



### Train

We recommend 8 GPUs. The launcher already selects the single config and
`work_dirs/lanesegnet_r18_olv2_subset_A`:

```bash
cd LaneSegNet
mkdir -p work_dirs/lanesegnet_r18_olv2_subset_A
./tools/dist_train.sh 8
```

Use `--autoscale-lr` if the GPU count differs from `auto_scale_lr.base_batch_size=8`.
On an Apple-silicon machine use `tools/train_mps.py` instead.

### Evaluate

```bash
./tools/dist_test.sh 8 [--show]
```

`--eval` needs the `openlanev2` evaluation stack. The macOS arm64 venv cannot
install it (old `ortools.pywrapgraph`); use the Linux environment for metrics.

## License and Citation
All assets and code are under the [Apache 2.0 license](./LICENSE) unless specified otherwise.

If this work is helpful for your research, please consider citing the following BibTeX entry.

``` bibtex
@inproceedings{li2023lanesegnet,
  title={LaneSegNet: Map Learning with Lane Segment Perception for Autonomous Driving},
  author={Li, Tianyu and Jia, Peijin and Wang, Bangjun and Chen, Li and Jiang, Kun and Yan, Junchi and Li, Hongyang},
  booktitle={ICLR},
  year={2024}
}

@inproceedings{wang2023openlanev2,
  title={OpenLane-V2: A Topology Reasoning Benchmark for Unified 3D HD Mapping}, 
  author={Wang, Huijie and Li, Tianyu and Li, Yang and Chen, Li and Sima, Chonghao and Liu, Zhenbo and Wang, Bangjun and Jia, Peijin and Wang, Yuting and Jiang, Shengyin and Wen, Feng and Xu, Hang and Luo, Ping and Yan, Junchi and Zhang, Wei and Li, Hongyang},
  booktitle={NeurIPS},
  year={2023}
}
```

## Related resources

We acknowledge all the open-source contributors for the following projects to make this work possible:

- [Openlane-V2](https://github.com/OpenDriveLab/OpenLane-V2)
- [BEVFormer](https://github.com/fundamentalvision/BEVFormer)
- [TopoNet](https://github.com/OpenDriveLab/TopoNet)
- [PersFormer](https://github.com/OpenDriveLab/PersFormer_3DLane)
- [OpenLane](https://github.com/OpenDriveLab/OpenLane)
- [MapTR](https://github.com/hustvl/MapTR)
