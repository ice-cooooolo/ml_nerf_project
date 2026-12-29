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
├── run_colab.ipynb     # Colab 一键启动器
└── AGENTS.md           # 给 AI Coding Agent 阅读的项目交接与约束规范
```

## 快速开始（队员接入 3 步）

1. **配置 Google Drive 共享目录（仅需一次）**
   - 在 Google Drive 左侧点 **「与我共享」**，找到共享文件夹 `nerf_truck_shared`（内含 `Truck.zip`）。
   - 右键该文件夹 → **「整理」→「添加快捷方式」** → 放到 **「我的云端硬盘（My Drive）」** 根目录。
   - 完成后，Colab 挂载的路径即为 `/content/drive/MyDrive/nerf_truck_shared`，无需修改任何代码。
2. **在 Colab 中一键运行**
   - 点击上方 **Open In Colab** 徽章打开 `run_colab.ipynb`，选择 **「代码执行程序 → 全部运行」** 拉取代码并解压数据。训练命令默认已注释，启动实验前请核对分支、配置和输出目录。
3. **让你的 AI Agent 一键接入本地开发（复制下方指令发给你的 Agent）**
   ```text
   请帮我执行 git clone https://github.com/ice-cooooolo/ml_nerf_project.git，然后阅读仓库里的 AGENTS.md、README.md 和 doc/COLLABORATION_SOP.md，总结当前项目进度、协作红线，并告诉我接下来我可以负责哪一部分。
   ```

## 验证 C 组深度平滑

在项目根目录运行 `python -m unittest discover -s tests -v`。测试使用合成图像，可在 CPU 上检查损失、梯度、射线预算、缓存和续训。

在 Colab 完成挂载和解压后，确认当前代码包含 `src/losses.py` 和新版 B 组配置。以下命令使用独立目录验证 C 组训练。先跑 250 步，再把 `--num_iters` 改为 `500` 重跑，检查是否从第 250 步恢复。

```python
!python -m src.train --config configs/exp_c.yaml \
    --data_dir /content/data/Truck --cache_dir "{DRIVE_SHARED_DIR}/cache" \
    --output_dir "{DRIVE_SHARED_DIR}/outputs/exp_c_smoke" \
    --num_iters 250 --save_every 250 --log_every 50 --resume
```

正式对照实验分别选用 `configs/exp_b.yaml` 和 `configs/exp_c.yaml`，使用各自的新目录，去掉测试用的步数、保存和日志间隔覆盖参数。两组默认都训练 10,000 步。旧版 B/C 使用随机单射线和纯 RGB 损失，即使指定了 C 配置也没有用到平滑项，不能沿用旧断点或直接对比旧结果。

检查 `train_log.csv` 中的 `loss = rgb_loss + 0.05 × depth_smooth_loss`（C 组）和同目录的 `latest.pt`、`final.pt`、`previews/`。训练 PSNR 仅根据 RGB 误差计算。`val_psnr` 只对应首个测试视角，完整评估需要覆盖 32 个视角。

## 文档索引

- [NeRF 全流程速查指南（流程图 + 代码映射）](doc/PIPELINE_GUIDE.md)
- [团队协作与运行 SOP](doc/COLLABORATION_SOP.md)
- [实验方案（中文 v2）](doc/proposal_zh_v2.md)
- [AI Agent 协作指南](AGENTS.md)
