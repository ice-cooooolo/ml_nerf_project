# 小组项目协作与实验运行 SOP（NeRF Truck 项目）

> 本 SOP 用于规范小组在 **GitHub + Google Drive + Google Colab** 环境下的代码管理、数据存取、实验复现与 Agent 协作流程。实验设计依据见 [proposal_zh_v2.md](./proposal_zh_v2.md)。

---

## 1. 核心架构与职责划分

| 平台 / 工具 | 承担职责 | 存放内容 | 注意事项 |
| :--- | :--- | :--- | :--- |
| **GitHub** | 代码与配置版本控制 | `.py` 模块、YAML 配置、固定视角划分清单、`run_colab.ipynb` | **不要把核心逻辑堆在 `.ipynb` 中**，避免多人协作产生不可解的 JSON 冲突 |
| **Google Drive** | 共享数据与持久化产出 | 预处理 `Truck` 数据集压缩包、模型权重（checkpoints）、日志、测试渲染图、指标统计表 | 仅作“仓库存储”，训练前需拷贝到 Colab 本地临时盘，**不要直接跨网盘逐张读图** |
| **Google Colab** | GPU 训练与渲染执行 | 挂载 Drive、拉取 GitHub 代码、执行命令行训练与评估脚本 | 会话超时或断连会清空 `/content`，重要产物必须实时/及时写回 Drive |
| **本地 + Agent** | 代码编写、重构与排错 | 本地仓库开发、逻辑验证、通过 Google Drive 插件查看或整理云端实验产物 | Agent 不直接连接 Colab Runtime，代码通过 GitHub 同步，日志/产出可经 Drive 或聊天反馈 |

---

## 2. 推荐仓库目录结构

```text
nerf_project/
├── configs/
│   ├── exp_a.yaml          # A 组：218 张全量多视角 + RGB 损失
│   ├── exp_b.yaml          # B 组：固定 8 张少视角 + RGB 损失
│   └── exp_c.yaml          # C 组：固定 8 张少视角 + RGB 损失 + 深度平滑正则
├── splits/
│   └── fewshot_8.txt       # 固定 8 张少视角训练集文件名（按相机方位均匀选取）
├── src/
│   ├── dataset.py          # NSVF Truck 数据加载与射线采样
│   ├── model.py            # Tiny-NeRF 模型定义
│   ├── losses.py           # RGB 重建损失 + 深度平滑正则项
│   ├── train.py            # 训练入口（支持 --config）
│   └── eval.py             # 32 张测试视角渲染、PSNR/SSIM 计算、耗时与对比图生成
├── run_colab.ipynb         # 极简 Colab 启动器（挂载 Drive、拉代码、拷数据、跑命令）
├── README.md               # 项目入口说明与 Colab 一键打开链接
├── requirements.txt
└── doc/
    ├── COLLABORATION_SOP.md
    ├── proposal_zh_v2.md
    └── proposal_en_v2.tex
```

---

## 3. 标准协作与运行流程

### 阶段一：代码开发与同步（本地 / GitHub）
1. 所有模型、损失函数、数据管线和评估逻辑均编写在 `src/*.py` 中，超参数统一写在 `configs/*.yaml`。
2. 每次修改后在本地做基础检查（语法、导入、小规模维度测试），确认无误后提交并推送到 GitHub：
   - 建议按功能开分支或约定分工模块修改，提交前先 `git pull --rebase`。

### 阶段二：Colab 一键运行（GPU 训练与渲染）
在 `run_colab.ipynb` 中按顺序执行以下 4 个标准步骤：

1. **挂载 Google Drive**
   ```python
   from google.colab import drive
   drive.mount('/content/drive')
   ```
2. **拉取最新代码并安装依赖**
   ```bash
   %cd /content
   !git clone <REPO_URL> nerf_project || (cd nerf_project && git pull)
   %cd /content/nerf_project
   !pip install -r requirements.txt
   ```
3. **将数据集拷贝/解压到 Colab 本地盘**（关键：避免 Drive I/O 瓶颈）
   ```bash
   !mkdir -p /content/data
   !unzip -q /content/drive/MyDrive/nerf_truck_shared/Truck.zip -d /content/data/
   ```
4. **执行指定实验组并把结果写回 Drive**
   ```bash
   !python -m src.train --config configs/exp_b.yaml \
     --cache_dir /content/drive/MyDrive/nerf_truck_shared/cache \
     --data_dir /content/data/Truck \
     --output_dir /content/drive/MyDrive/nerf_truck_shared/outputs/exp_b
   ```

### 阶段三：统一评估与结果归档
- 评估入口待开发。先用 C 组 500 步断点做单图验证，再用三个 10,000 步的 `final.pt` 做正式对比。详见[评估模块交接](../AGENTS.md#评估模块交接)。
- 训练完成后，使用同一套 `src/eval.py` 对 A、B、C 三组模型在 **相同的 32 张测试视角和分辨率** 下进行渲染与指标计算：
  - 输出平均 **PSNR**、**SSIM** 及训练/渲染用时；
  - 生成真实图像与 A/B/C 三组渲染图的并排对比图，保存到 Drive 的 `outputs/comparison/` 目录。

---

## 4. 实验一致性规范（防踩坑清单）

1. **少视角子集必须锁定**：`splits/fewshot_8.txt` 一旦按相机方位均匀选定并提交到 GitHub，**B 组与 C 组严禁改动**，确保所有成员跑出的结果严格可比。
2. **控制变量**：B 组与 C 组必须复用相同的训练步数、每步射线采样数、学习率调度和随机种子。
3. **Checkpoint 断点续训**：Colab 免费版有运行时长和空闲断连限制，训练脚本应定期保存 `latest.pt` 到 Google Drive，并支持 `--resume` 恢复。
4. **不提交大文件到 GitHub**：`data/`、`.pth/.pt` 模型权重、渲染结果图片均应加入 `.gitignore`，统一通过 Google Drive 共享。

---

## 5. 小组分工建议

- **成员 A（数据与评估）**：负责 `src/dataset.py`、`splits/fewshot_8.txt` 生成，以及 `src/eval.py`（PSNR/SSIM、耗时记录、并排对比图）。
- **成员 B（基线模型）**：负责 `src/model.py` 与 `src/train.py`，跑通 **A 组（218 张）** 与 **B 组（8 张基线）**。
- **成员 C（方法改进）**：负责 `src/losses.py` 中的深度平滑正则项与超参配置，跑通 **C 组（8 张 + 深度平滑）** 并整理消融对比结论。

---

## 6. 与 Antigravity Agent 的日常配合方式

- **写代码与改 Bug**：直接在本地工作区让 Agent 编写或修改 `src/*.py`、`configs/*.yaml` 和 `run_colab.ipynb`，然后 `git push` 到 GitHub 供 Colab 拉取。
- **Colab 报错排查**：将 Colab 单元格的完整报错堆栈复制给 Agent，Agent 修改本地代码后由你 `git pull` 重跑。
- **云端数据与产出管理**：已安装 **Google Drive** 插件，需要查看云端实验日志、检查输出文件列表或下载/整理渲染对比图时，可直接让 Agent 通过 Drive 操作。
