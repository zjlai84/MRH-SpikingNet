# SpikeTransformer: 基于脉冲神经网络的遥感图像语义分割

基于 [SpikingJelly](https://github.com/fangwei123456/spikingjelly) 框架实现的**脉冲神经网络（SNN）遥感图像语义分割**项目。模型采用分层脉冲卷积编码器 + 脉冲 Transformer 瓶颈 + ANN 解码器的混合架构，以 **RGB 与 DSM（数字表面模型）双模态** 作为输入，支持 ISPRS Potsdam / Vaihingen 数据集，实现 6 类地物分割。

> **English documentation: [README.md](README.md)**

## 主要特点

- **SNN-ANN 混合架构**：脉冲卷积（IF 神经元 + SEW 残差）与脉冲自注意力（`SpikingSelfAttention`）负责编码，ANN 解码器输出分割结果，兼顾脉冲计算的低功耗潜力与分割精度
- **双模态早期融合**：RGB + DSM 通道拼接输入，并结合 DSM 高度引导调制（`DSMGuidedModulation`）与局部相对高度门控（`HeightContrastGate`）增强 trees/lowveg 等易混淆类别的判别
- **多尺度上下文**：空间金字塔池化（SPP）、多级空洞卷积（DilatedContext）分别针对 clutter、trees 与 lowveg 碎块
- **可学习时序读出**：softmax 归一化的可学习时序权重替代简单时间均值读出
- **双层深监督**：对 res2 / res3 特征附加辅助分割头，缩短深层梯度路径
- **复合损失**：带权交叉熵 + Lovász-Softmax（IoU 凸代理）+ 双层深监督损失
- **测试增强（TTA）**：多尺度（1.0× / 1.25×）× 水平翻转，在概率域集成

## 网络架构

```
输入: RGB(3ch) ⊕ DSM(3ch) → [T, N, 6, H, W]
        │
        ▼
┌─────────────────────────────────────────────┐
│ 脉冲编码器（step_mode='m'）                  │
│  stage1: SpikingConvBlock(6→64) + SEWRes   │  1/2
│  stage2: SpikingConvBlock(64→128) + SEWRes │  1/4
│  stage3: SpikingConvBlock(128→256)+ SEWRes │  1/8
│  stage4: SpikingConvBlock(256→256)+ SEWRes │  1/16
└─────────────────────────────────────────────┘
        │
        ▼
┌─────────────────────────────────────────────┐
│ 脉冲 Transformer 瓶颈                        │
│  SpikingTransformerBlock(256, 8 heads) × 3  │  16×16=256 tokens
└─────────────────────────────────────────────┘
        │
        ▼ 可学习时序加权发放率读出
┌─────────────────────────────────────────────┐
│ ANN 解码器（UNetFormer 风格）                │
│  DSM 高度调制 + 高度对比门控                 │
│  SPP / DilatedContext 多尺度上下文          │
│  WF 加权融合 → 特征细化头 → 分割头           │
└─────────────────────────────────────────────┘
        │
        ▼
输出: [N, 6, H, W] 逐像素类别概率（训练时附 aux/aux2 辅助输出）
```

## 文件结构

```
.
├── spike_transform.py   # 模型定义：SpikeTransformer 网络结构（含单图推理示例）
├── train.py             # 训练 / 验证 / 测试主流程，损失函数（CE + Lovász）
├── utils.py             # 数据集、数据增强、滑动窗口推理、评估指标等工具
├── README.md            # 英文文档
└── README_zh.md         # 中文文档（本文件）
```

## 环境依赖

- Python 3.8+
- PyTorch 1.12+（推荐 1.13 / 2.x，需 CUDA 支持）
- [SpikingJelly](https://github.com/fangwei123456/spikingjelly)（需包含 `spikformer` 与 `SpikingSelfAttention` 模块的版本，建议安装最新版）
- timm、einops、tqdm、opencv-python、scikit-image、scikit-learn、matplotlib、Pillow、ipython

安装示例：

```bash
# 按需从 https://pytorch.org 安装对应 CUDA 版本的 PyTorch
pip install torch torchvision
pip install spikingjelly timm einops tqdm opencv-python scikit-image scikit-learn matplotlib pillow ipython
```

## 数据准备

按需下载以下数据集并修改 `utils.py` 中的 `FOLDER`（默认为 `E:\data\`）：

### ISPRS Potsdam

```
Potsdam/
├── 4_Ortho_RGBIR/top_potsdam_{}_RGBIR.tif
├── 1_DSM_normalisation/dsm_potsdam_{}_normalized_lastools.jpg
├── 5_Labels_for_participants/top_potsdam_{}_label.tif
└── 5_Labels_for_participants_no_Boundary/top_potsdam_{}_label_noBoundary.tif
```

### ISPRS Vaihingen

```
Vaihingen/
├── top/top_mosaic_09cm_area{}.tif
├── dsm/dsm_09cm_matching_area{}.tif
├── gts_for_participants/top_mosaic_09cm_area{}.tif
└── gts_eroded_for_participants/top_mosaic_09cm_area{}_noBoundary.tif
```



## 使用方法

### 1. 配置

在 `utils.py` 顶部修改全局配置：

```python
DATASET = 'Potsdam'          # 'Potsdam' / 'Vaihingen' 
MODE = 'Train'               # 'Train' / 'Test'
FOLDER = "E:\\data\\"        # 数据集根目录
BATCH_SIZE = 4
```

### 2. 训练

```bash
python train.py
```

训练关键配置（`train.py`）：

- **优化器**：AdamW（`weight_decay=0.05`）
- **学习率**：从头训练 `5e-4`，微调 `1e-4`，配合 OneCycleLR（warmup + cosine）
- **训练轮数**：从头训练 50 epoch，微调 30 epoch
- **损失**：`CE + 0.75×Lovász-Softmax + 0.4×loss(aux) + 0.3×loss(aux2)`，梯度裁剪 `max_norm=1.0`
- **数据增强**：随机翻转 / 镜像 + 随机 rot90（补全 D4 对称群）
- **模型保存**：每轮验证 MIoU 最高时保存至 `./resultsp/`（Potsdam）、`./resultsv/`（Vaihingen）

**微调（Finetune）**：将上一轮最佳 checkpoint 路径填入 `train.py` 中的 `FINETUNE_FROM`，以低学习率继续训练（新增模块采用零初始化恒等映射，可兼容旧 checkpoint，`strict=False` 加载）。

### 3. 测试

```bash
# 将 utils.py 中 MODE 改为 'Test'，并把 train.py 中对应分支的
# './resultsp/YOUR_MODEL' 替换为实际 checkpoint 路径
python train.py
```

测试阶段使用滑窗推理 + 多尺度 TTA（1.0× / 1.25× × 水平翻转），输出混淆矩阵、总体精度、每类 F1、Kappa 与 MIoU，并保存彩色分割结果图。

### 4. 单图推理示例

`spike_transform.py` 中的 `main()` 提供了单张图像（RGB + DSM）推理与结果可视化的最小示例，运行前请修改其中的数据路径：

```bash
python spike_transform.py
```

## 评估指标

在测试集上输出以下指标（由 `utils.metrics` 计算）：

- Confusion Matrix（混淆矩阵）
- Total Accuracy（总体精度）
- Per-class Accuracy / F1 Score
- Kappa 系数
- MIoU（平均交并比）

## 致谢

本项目借鉴了以下工作：

- [UNetFormer](https://github.com/WangLibo1995/GeoSeg)：基于 Transformer 的遥感分割架构与训练流程参考
- [SpikingJelly](https://github.com/fangwei123456/spikingjelly)：脉冲神经网络训练框架
- [Lovász-Softmax](https://github.com/bermanmaxim/LovaszSoftmax)：IoU 凸代理损失
- ISPRS 2D Semantic Labeling Challenge（Potsdam / Vaihingen 数据集）

## 许可

本项目代码仅供研究学习使用，数据集版权归其原作者所有。
