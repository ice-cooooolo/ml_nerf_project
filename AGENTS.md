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
├── tests/              # CPU 上运行的合成数据测试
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
- [x] **Step 3** 已实现 `src/losses.py` 与 `src/train.py`。B/C 共用 2×2 块采样，C 增加深度平滑正则，支持 `--resume`。见 [训练与断点](README.md#训练与断点)。
- [x] **C 组冒烟测试** 已在真实 Truck 数据上从 250 步续训至 500 步，并在 Colab T4 严格加载两份断点。Drive 中的 `outputs/exp_c_smoke_local/` 仅用于开发验证。
- [ ] **Step 4a** 开发 `src/eval.py` 和评估测试。可先用上面的 500 步权重，无需等待正式训练。
- [ ] **Step 4b** 三组各自训练至 10,000 步，收齐三份正式 `final.pt`，再做统一评估。

## 评估模块交接

先读[实验方案第 4、5 节](doc/proposal_zh_v2.md)与 [README 中的加载示例](README.md#在-colab-验证权重)。评估逻辑放在 `src/eval.py`，启动器只调用 CLI。下面的接口和输出文件名是建议，当前仓库还没有评估命令。

### 输入与模型

- 支持单个断点独立评估，建议提供 `--checkpoint`、`--data_dir`、`--output_dir`，以及可选的 `--cache_dir`、`--max_views`。默认评估全部测试视角。单图调试和正式结果分目录保存。
- 用 [build_model](src/model.py) 和 `ckpt["config"]` 重建模型，严格加载 `ckpt["model_state_dict"]`。评估无需恢复优化器或调用训练入口。显式传入本机数据与输出路径，不要直接复用断点里的绝对路径。
- 正式汇总前检查 `ckpt["config"]["exp_name"]`、`ckpt["step"] == 10000`、`ckpt["sampling_config"]` 和训练配置。三组种子均为 42，每步 1,024 条射线，学习率衰减均为 10,000 步。A、B、C 的 `sampling_config` 依次为 `(1, 0.0)`、`(2, 0.0)`、`(2, 0.05)`，分别表示像素块边长和深度平滑权重。缺失组别或混入测试断点时，明确提示并保留单组评估能力。

### 渲染与指标

1. 用 [TruckDataset](src/dataset.py) 加载测试集，设置 `split="test"`、`split_file=None`、`img_scale=0.25`，核对 32 张 `1_*` 图像和 480×270 分辨率。用 `ds.filenames[i]` 对齐三组，按 `ds.rays_o[i]`、`ds.rays_d[i]` 和 `ds.images[i]` 取射线与真值，当前没有 `ds[i]` 接口。
2. 采用 `model.eval()` 和 `torch.inference_mode()`。用 `model.to(device)` 将模型移到射线所在的设备。复用 [render_rays](src/model.py)，从配置取 `near=0.5`、`far=4.5`、`n_samples=64` 和 `chunk_size=4096`，推理时固定 `perturb=False`、`white_bg=True`。可参考 [render_preview](src/train.py) 的渲染部分，该函数结束时会切回训练模式。
3. 将 `out["rgb"]` 裁到 `[0, 1]`，使用整张 RGB 图的浮点值逐图计算 PSNR 和 SSIM，再分别对 32 个值取算术平均。PSNR 可复用 `mse_to_psnr`。建议 SSIM 使用 `skimage.metrics.structural_similarity(gt, pred, channel_axis=-1, data_range=1.0)`，输入为 H×W×3 数组。只在保存图片时量化到 8 位。
4. 训练耗时读取 `ckpt["elapsed_sec"]`，注明包含训练期间的预览开销。渲染耗时建议先预热，在 CUDA 计时前后同步，排除加载数据、计算指标和写图时间。记录设备、总秒数和每张图的平均秒数。

### 验收与归档

- **单图验证** 用 `exp_c_smoke_local/final.pt` 渲染测试集索引 0，核对 `train_log.csv` 第 500 步的 `val_psnr`（约 11.62 dB，允许设备浮点误差）。这只是回归检查，不能代替完整评估。
- **自动测试** 建议覆盖相同图像的 SSIM 接近 1、已知 MSE 的 PSNR、逐图平均、视角缺失或错序，以及测试权重不能进入正式汇总。
- **正式输出** 建议在 `outputs/comparison/` 下按运行批次归档逐图指标 `per_view.csv`（3×32 行）、每组汇总 `summary.csv`（3 行）和 32 张按 `GT | A | B | C` 排列的并排图。记录代码版本、组别、步数、视角名与计时口径。输入权重只读，输出放到有写权限的目录。

## 常用验证命令

```bash
# 本地语法检查（无需 GPU/PyTorch）
python -m py_compile src/*.py scripts/*.py tests/*.py

# 合成数据回归测试（需要项目依赖，不需要 Truck.zip 或 GPU）
python -m unittest discover -s tests -v

# 在 Colab 或具备 PyTorch 环境中验证数据集与缓存
python -c "from src.config import load_config; from src.dataset import TruckDataset; cfg=load_config('configs/exp_b.yaml'); ds=TruckDataset('/content/data/Truck', 'train', cfg['data']['split_file'], cfg['data']['img_scale'], cache_dir='/content/drive/MyDrive/nerf_truck_shared/cache'); print(len(ds), ds.H, ds.W)"
```
