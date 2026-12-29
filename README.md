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
   - 点击上方 **Open In Colab** 徽章打开 `run_colab.ipynb`，按菜单栏 **「代码执行程序 → 全部运行」** 即可自动拉取最新代码、解压数据并运行实验。
3. **让你的 AI Agent 一键接入本地开发（复制下方指令发给你的 Agent）**
   ```text
   请帮我执行 git clone https://github.com/ice-cooooolo/ml_nerf_project.git，然后阅读仓库里的 AGENTS.md、README.md 和 doc/COLLABORATION_SOP.md，总结当前项目进度、协作红线，并告诉我接下来我可以负责哪一部分。
   ```

## 文档索引

- [NeRF 全流程速查指南（流程图 + 代码映射）](doc/PIPELINE_GUIDE.md)
- [团队协作与运行 SOP](doc/COLLABORATION_SOP.md)
- [实验方案（中文 v2）](doc/proposal_zh_v2.md)
- [AI Agent 协作指南](AGENTS.md)
