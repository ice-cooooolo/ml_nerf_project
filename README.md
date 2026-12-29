# NeRF Truck 3D Reconstruction

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ice-cooooolo/ml_nerf_project/blob/main/run_colab.ipynb)

本项目用 Tiny-NeRF 重建 Tanks and Temples 的 Truck 场景。我们比较训练视角从 218 个减少到 8 个时的画质变化，并检验深度平滑能否改善少视角重建。

**当前进度**  三组训练流程均已实现。C 组已通过 500 步训练、断点续训及 Colab 权重加载验证。统一评估入口 `src/eval.py` 待实现，正式结果需使用三组各自的 10,000 步模型。

## 本地开发

```bash
git clone https://github.com/ice-cooooolo/ml_nerf_project.git
cd ml_nerf_project
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

已有仓库的队员可以在干净的 `main` 上执行 `git pull --ff-only`，再新建开发分支。合成数据测试可在 CPU 上运行，无需下载 Truck。使用 AI 助手开发时，请先阅读 [AGENTS.md](AGENTS.md) 和[协作说明](doc/COLLABORATION_SOP.md)。

## 实验设置

| 组别 | 训练图像 | 每步射线采样 | 训练损失 | 配置 |
| --- | --- | --- | --- | --- |
| A 多视角基线 | 218 张 | 1,024 条独立随机射线 | RGB MSE | [exp_a.yaml](configs/exp_a.yaml) |
| B 少视角基线 | 固定 8 张 | 256 个 2×2 像素块 | RGB MSE | [exp_b.yaml](configs/exp_b.yaml) |
| C 少视角改进 | 同 B | 同 B | RGB MSE + 0.05 × 深度平滑损失 | [exp_c.yaml](configs/exp_c.yaml) |

三组使用相同模型、随机种子 42、10,000 步训练和 10,000 步学习率衰减。B/C 共用[固定视角清单](splits/fewshot_8.txt)，可直接比较平滑项的影响。A/B 的采样方式也有差别，分析视角数量的影响时需说明这一点。

## 评估开发交接

**现在就能开始。** 先用 C 组 500 步权重跑通单视角渲染和指标计算，再扩展到 32 个测试视角。拿到三组正式权重后再生成对照表。实现细节与验收清单见 [AGENTS.md](AGENTS.md#评估模块交接)。

| 阶段 | 需要的文件 | 用途 |
| --- | --- | --- |
| 开发 | 本仓库、团队提供的 `Truck.zip`、`outputs/exp_c_smoke_local/final.pt` | 按断点配置构建模型，先检查首个测试视角 |
| 核对单图 | 同目录的 `train_log.csv`、`previews/step_000500.png` | 对照第 500 步的 `val_psnr` 和左右拼图。指标用原始浮点预测计算 |
| 正式比较 | `outputs/exp_a/final.pt`、`outputs/exp_b/final.pt`、`outputs/exp_c/final.pt` 及各组日志 | 确认组别和步数，汇总 PSNR、SSIM、训练与渲染耗时，生成 GT、A、B、C 并排图 |

文件名 `final.pt` 表示**本次运行的最后一步**，请读取 `step` 确认训练进度。`latest.pt` 用于续训，评估时不需要它，也无需分发预处理缓存。训练日志中的 `val_psnr` 只覆盖第一个测试视角。

### 在 Colab 验证权重

1. 在「我的云端硬盘」根目录添加团队共享目录 `nerf_truck_shared` 的快捷方式。如果分别收到数据和权重，请在个人云盘创建 `nerf_truck_shared/outputs/`，把 `Truck.zip` 的快捷方式放在 `nerf_truck_shared/` 下，把 `exp_c_smoke_local` 的快捷方式放在 `outputs/` 下。请分别确认数据和权重的访问权限。
2. 打开上方 Colab 入口，选择 GPU 后运行前三格，完成挂载、同步仓库、安装依赖和解压。确认当前目录为 `/content/nerf_project`，图像位于 `/content/data/Truck/rgb`。训练命令默认已注释。
3. 在临时单元运行以下加载检查。若共享文件夹的位置不同，只需要调整 `path`。断点里的路径来自训练机器，评估时需另外指定当前机器的数据、缓存和输出目录。

```python
from pathlib import Path
import torch
from src.model import build_model

path = Path(DRIVE_SHARED_DIR) / "outputs/exp_c_smoke_local/final.pt"
ckpt = torch.load(path, map_location="cpu", weights_only=True)
cfg = ckpt["config"]
model = build_model(cfg)
model.load_state_dict(ckpt["model_state_dict"], strict=True)
model.eval()
print(cfg["exp_name"], ckpt["step"], ckpt["sampling_config"])
```

这次测试权重应显示 `exp_c_fewshot_depth_smooth 500 (2, 0.05)`。若输入目录仅有查看权限，请使用自己的可写目录存放缓存和评估结果，避免覆盖他人的权重。

## 训练与断点

在 Colab 完成初始化后，以下命令使用独立目录验证 C 组。先跑 250 步，再把 `--num_iters` 改为 `500` 重跑，检查是否从第 250 步恢复。

```python
!python -m src.train --config configs/exp_c.yaml \
    --data_dir /content/data/Truck --cache_dir "{DRIVE_SHARED_DIR}/cache" \
    --output_dir "{DRIVE_SHARED_DIR}/outputs/exp_c_smoke" \
    --num_iters 250 --save_every 250 --log_every 50 --resume
```

正式训练时，选择对应组的 YAML 和独立输出目录，去掉测试用的步数、保存和日志间隔覆盖参数。三组默认每 1,000 步保存 `latest.pt` 和预览图，最后另存 `final.pt`。命令行的 `--save_every` 可覆盖默认间隔。使用旧版随机单射线训练的 B/C 断点或旧版 20,000 步预算的 A 组结果时，需另开目录按当前设置重训，避免混入正式对照。

C 组日志应满足 `loss = rgb_loss + 0.05 × depth_smooth_loss`。训练 PSNR 仅根据 RGB 误差计算。参见[损失实现](src/losses.py)和[训练脚本](src/train.py)。

## 项目文档

- [实验方案](doc/proposal_zh_v2.md)
- [NeRF 全流程与代码映射](doc/PIPELINE_GUIDE.md)
- [团队协作与运行 SOP](doc/COLLABORATION_SOP.md)
- [开发约束、当前进度与评估交接](AGENTS.md)
