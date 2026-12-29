# AGENTS.md — NeRF Truck 项目 AI Agent 协作指南

本文件供所有队员的 AI Coding Agent（Antigravity / Cursor / Claude Code / Codex 等）在接入仓库时优先阅读，用于统一规范与当前进度。

## 1. 项目目标

基于 Tanks and Temples 的 **Truck** 场景（NSVF 预处理版，218 张训练图 `0_*` + 32 张测试图 `1_*`，原图 `1920x1080`），用轻量级 **Tiny-NeRF** 对比三组实验（完整方案见 `doc/proposal_zh_v2.md`）：

- **A 组（多视角基线）**：全部 218 张训练图 + RGB 重建损失（`configs/exp_a.yaml`）
- **B 组（少视角基线）**：固定 8 张训练图 + RGB 重建损失（`configs/exp_b.yaml`）
- **C 组（少视角改进）**：同 B 组 8 张训练图 + RGB 重建损失 + 深度平滑正则项（`configs/exp_c.yaml`）

统一在 32 张测试视角上评估平均 **PSNR**、**SSIM**、并排渲染对比图及训练/渲染耗时。

## 2. 仓库结构与职责

```text
ml_nerf_project/
├── configs/            # A / B / C 三组 YAML 配置（统一管理超参数与随机种子）
├── doc/                # proposal_zh_v2.md, proposal_en_v2.tex, COLLABORATION_SOP.md
├── scripts/            # 辅助脚本（select_fewshot.py）
├── splits/             # fewshot_8.txt（按相机方位角均匀抽取的固定 8 视角清单）
├── src/                # config.py、dataset.py、model.py、losses.py、train.py，后续补充 eval.py
├── requirements.txt    # 依赖列表
├── run_colab.ipynb     # 极简 Colab 启动器（只负责挂载、拉代码、解压数据、调 CLI）
├── README.md           # 人类与 Agent 入口说明
└── AGENTS.md           # 本文件
```

## 3. 协作硬性约束（严禁违反）

1. **不要把核心代码写进 `run_colab.ipynb`**：所有模型、数据、损失、训练和评估逻辑必须写在 `src/*.py`，`run_colab.ipynb` 仅作极简启动入口。
2. **不要修改 `splits/fewshot_8.txt`**：8 张少视角训练集已锁定，B/C 组及所有成员必须共用同一份清单。
3. **不要提交大文件**：`data/`、`cache/`、`outputs/`、`*.pt`、`*.pth`、`*.npz` 均在 `.gitignore` 中，统一通过 Google Drive 共享目录 `nerf_truck_shared` 存取。
4. **保持两级缓存机制**：
   - 数据预处理缓存保存至 `cache/*.pt`（避免每次 Colab 重连重复缩放读图）；
   - 训练脚本需定期保存 `latest.pt` 到 Google Drive，并支持 `--resume` 断点续训。
5. **数据集路径与 I/O 规范**：在 Colab 上运行时，务必先将 `Truck.zip` 从 Drive 解压到 `/content/data/Truck`，严禁直接跨挂载网盘逐张读取训练图片。
6. **分步验证原则**：每次新增核心模块后应提供最小冒烟测试方法，方便在 Colab 上逐步验证后再推进下一步。

## 4. 当前进度（Status）

- [x] **Step 1**：仓库骨架、三组 YAML 配置、固定 8 视角划分（`splits/fewshot_8.txt`）、带缓存数据集加载器（`src/dataset.py`）与 Colab 启动器已就绪，Colab 挂载 + 拉代码 + 解压数据已测通。
- [x] **Step 2** 已实现 `src/model.py`，包括位置编码、Tiny-NeRF MLP 和 RGB、深度体渲染。
- [x] **Step 3** 已实现 `src/losses.py` 与 `src/train.py`。B/C 共用 2×2 块采样，C 增加深度平滑正则，支持 `--resume`。见 [C 组验证步骤](README.md#验证-c-组深度平滑)。
- [ ] **Step 4**：编写 `src/eval.py`（32 张测试视角渲染、PSNR/SSIM、耗时与并排对比图）并跑完三组实验。

## 5. 常用验证命令

```bash
# 本地语法检查（无需 GPU/PyTorch）
python -m py_compile src/*.py scripts/*.py

# 在 Colab 或具备 PyTorch 环境中验证数据集与缓存
python -c "from src.config import load_config; from src.dataset import TruckDataset; cfg=load_config('configs/exp_b.yaml'); ds=TruckDataset('/content/data/Truck', 'train', cfg['data']['split_file'], cfg['data']['img_scale'], cache_dir='/content/drive/MyDrive/nerf_truck_shared/cache'); print(len(ds), ds.H, ds.W)"
```
