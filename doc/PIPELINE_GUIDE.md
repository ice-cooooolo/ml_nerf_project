# NeRF Truck 全流程速查指南（原理 × 代码映射）

本文档梳理了本项目从 **读取图像与位姿** 到 **体渲染训练与评估** 的完整数据流、核心注意事项以及对应的代码位置，方便队员快速理解 NeRF 原理与仓库实现。

---

## 一、全流程流程图

```mermaid
flowchart TD
    S1["1. 数据与射线生成 — src/dataset.py\n读入图片(480x270) + 相机内参/位姿 c2w\n算出每像素世界坐标 rays_o 与方向向量 rays_d"]
    S1A["A 组随机抽 1024 条射线"]
    S1B["B/C 组各抽 256 个 2×2 相邻像素块\n每步共 1024 条射线"]
    S2["2. 射线上撒点 — src/model.py\n在 near=0.5 ~ far=4.5 间切 64 个点 (共 65,536 个 3D 点)\n训练开 perturb=True 随机抖动 / 测试关 perturb=False"]
    S3["3. 位置编码 — src/model.py\n3D 坐标 -> 高频 sin/cos 升至 63 维\n视线方向 -> 高频 sin/cos 升至 27 维\n(防止画面模糊, 分辨锐利边缘)"]
    S4["4. TinyNeRF 网络预测 — src/model.py\n4 层 128 维 MLP (第 2 层 Skip 拼回位置编码)"]
    S4A["密度分支: 只看位置 -> ReLU\n输出体密度 sigma >= 0\n(保证各角度 3D 形状一致)"]
    S4B["颜色分支: 拼入视角方向 -> Sigmoid\n输出颜色 RGB in [0, 1]\n(支持反光与高光)"]
    S5["5. 体渲染合成 — src/model.py\n算不透明度 alpha -> 透光率 T (前挡后) -> 权重 w = T * alpha\n加权求和出像素 RGB (加白底补偿 white_bg) 与 深度 depth"]
    S6A["RGB MSE Loss\n(对比真实像素颜色)"]
    S6B["仅 C 组加入深度平滑正则\n惩罚块内相邻像素深度差 (weight=0.05)"]
    S6["6. 反向传播与断点保存 — src/train.py\nAdam 更新权重 + 指数衰减学习率\n按 save_every 分块渲染预览图并保存 latest.pt"]
    S7["7. 统一测试评估 — Step 4 待开发 src/eval.py\n32 张测试图统一测 PSNR / SSIM / 耗时 + A/B/C 对比图"]

    S1 --> S1A
    S1 --> S1B
    S1A --> S2
    S1B --> S2
    S2 --> S3
    S3 --> S4
    S4 --> S4A
    S4 --> S4B
    S4A --> S5
    S4B --> S5
    S5 --> S6A
    S5 --> S6B
    S6A --> S6
    S6B --> S6
    S6 -.-> S7

    style S7 fill:#1e293b,stroke:#94a3b8,color:#ffffff,stroke-dasharray: 5 5
```

> 实线表示已实现的训练流程，虚线表示待开发的 32 视角评估。

---

## 二、7 步核心思路与代码对照表

| 阶段 | 核心思路（一步步干了什么） | 核心注意事项 | 对应代码 |
| :--- | :--- | :--- | :--- |
| **1. 数据与射线生成** | 读取缩放至 `480×270` 的图像、相机内参和位姿，计算每个像素的射线原点 `rays_o` 和单位方向 `rays_d`。 | A 每步抽取 1024 条独立射线。B/C 每步抽取 256 个 `2×2` 像素块，保留块内的空间顺序。 | [`src/dataset.py`](../src/dataset.py) |
| **2. 射线上撒点** | 在深度 `[near=0.5, far=4.5]` 之间，把每条射线切成 **64 个采样点**，用 $\mathbf{p} = \mathbf{o} + z\mathbf{d}$ 算出 `1024×64` 个 3D 世界坐标。 | • 训练开 `perturb=True`（小区间随机抖动），模拟连续射线<br>• 测试/评估关 `perturb=False`，保证渲染结果稳定可复现 | [`src/model.py`](../src/model.py) (`sample_points_along_rays`) |
| **3. 位置编码** | 把 3 维坐标乘以 $2^0 \dots 2^9$ 取 $\sin/\cos$ 升维成 **63 维**；把 3 维视线方向同样升维成 **27 维**。 | • 克服 MLP 低频偏好，让网络分辨紧挨着的高频纹理和锐利边缘，防止画面糊成一片灰 | [`src/model.py`](../src/model.py) (`PositionalEncoding`) |
| **4. TinyNeRF 预测** | 4 层 128 维 MLP（第 2 层 Skip 拼接 `pos_enc` 防止忘掉坐标），分叉输出每个点的**体密度 $\sigma$** 和 **颜色 RGB**。 | • **密度 $\sigma$ 只看位置**（用 `ReLU` 保证 $\ge 0$），避免不同角度物体凭空消失<br>• **颜色 RGB 拼入视角方向**（用 `Sigmoid` 压到 `[0,1]`），支持反光与高光 | [`src/model.py`](../src/model.py) (`TinyNeRF`) |
| **5. 体渲染合成** | 沿射线从近到远算不透明度 $\alpha$、透光率 $T$、权重 $w = T \cdot \alpha$，对 64 个点加权求和合成最终的 **像素 RGB** 和 **深度 `depth`**。 | • 前面实心物体会遮挡后面（后面 $T \to 0$）<br>• Truck 为白底抠图，必须加 `white_bg` 把穿透背景补成纯白，否则背景变纯黑 | [`src/model.py`](../src/model.py) (`volume_render`) |
| **6. 训练与断点保存** | 用 RGB MSE 训练，C 组额外加入深度平滑项。按 `save_every` 分块渲染预览图并存 `latest.pt`。 | `--resume` 恢复模型、优化器、学习率和 PyTorch 随机状态。 | [`src/train.py`](../src/train.py) 和 [`src/losses.py`](../src/losses.py) |
| **7. 统一测试评估** | *(Step 4 待开发)* 加载 `final.pt`，在固定 32 张测试图上统一算平均 PSNR、SSIM、渲染耗时，并拼出 A/B/C 对比图。 | • 三组实验严格共用同一份测试集与评估脚本，保证对比公平 | *(Step 4 待补 `src/eval.py`)* |

---

## 三、三组对照实验速览

| 实验组 | 配置文件 | 训练视角数 | 损失函数 | 实验目的 |
| :--- | :--- | :--- | :--- | :--- |
| **A 组（多视角基线）** | [`configs/exp_a.yaml`](../configs/exp_a.yaml) | 全部 218 张 | RGB MSE | 验证视角充足时的 Tiny-NeRF 效果上限 |
| **B 组（少视角基线）** | [`configs/exp_b.yaml`](../configs/exp_b.yaml) | 固定 8 张（[`splits/fewshot_8.txt`](../splits/fewshot_8.txt)） | RGB MSE | 复现视角稀缺时的过拟合与浮空噪点退化 |
| **C 组（少视角改进）** | [`configs/exp_c.yaml`](../configs/exp_c.yaml) | 同 B 组 8 张 | RGB MSE + 深度平滑正则（`weight=0.05`） | 利用 `2×2` 相邻像素深度平滑约束抑制浮空伪影 |

### C 组如何计算平滑项

B、C 的采样方式由 `patch_size=2` 决定。两组在同一次前向渲染中得到 RGB 和深度，深度张量形状为 `[256, 2, 2]`。每个块来自一张图像，块与块之间不计算深度差。每步射线数必须能被 `patch_size²` 整除。

对每个像素块的预测深度，分别计算水平、垂直相邻像素的绝对差。每个方向在整批有效邻接对上取均值，然后相加。C 组的总损失为 `RGB MSE + 0.05 × (水平平均绝对差 + 垂直平均绝对差)`。B 组权重为零，跳过平滑项。两组使用相同的模型、射线数、训练步数与学习率调度，无需额外的深度标签。
