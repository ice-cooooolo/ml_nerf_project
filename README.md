# NeRF Truck 3D Reconstruction

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ice-cooooolo/ml_nerf_project/blob/main/run_colab.ipynb)

轻量级 Tiny-NeRF 在 Tanks and Temples **Truck** 场景（NSVF 预处理版）上的多视角与少视角对比实验，验证深度平滑正则项在 8 视角训练下的效果。

## 仓库结构

```text
ml_nerf_project/
├── configs/            # A / B / C 三组实验配置（YAML）
├── doc/                # 项目开题文档与团队协作 SOP
├── scripts/            # 辅助脚本（如固定 8 视角划分）
├── splits/             # 固定的少视角训练清单（fewshot_8.txt）
├── src/                # 核心模块（配置、数据集、模型、损失、训练、评估）
├── requirements.txt    # 依赖列表
└── run_colab.ipynb     # Colab 一键启动器
```

## 快速开始

1. 将预处理好的 `Truck.zip` 上传至 Google Drive 共享目录（默认 `MyDrive/nerf_truck_shared/`）。
2. 点击上方 **Open In Colab** 徽章直接打开 `run_colab.ipynb`，按顺序执行单元格即可自动拉取代码、解压数据并运行实验。
3. 完整协作规范与实验设计见：
   - [团队协作与运行 SOP](doc/COLLABORATION_SOP.md)
   - [实验方案（中文 v2）](doc/proposal_zh_v2.md)
