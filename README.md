# SpikeTransformer: Remote Sensing Semantic Segmentation with Spiking Neural Networks

A remote sensing semantic segmentation project built on [SpikingJelly](https://github.com/fangwei123456/spikingjelly), powered by **Spiking Neural Networks (SNNs)**. The model follows a hierarchical spiking convolutional encoder, a spiking Transformer bottleneck, and an ANN decoder — taking **RGB and DSM (Digital Surface Model) bimodal** inputs. It supports the ISPRS Potsdam / Vaihingen datasets for 6-class land-cover segmentation.

Publish the code paper after its release

> **中文文档请见 [README_zh.md](README_zh.md)** (Chinese documentation: [README_zh.md](README_zh.md))

## Highlights

- **Hybrid SNN-ANN architecture**: spiking convolutions (IF neurons + SEW residual blocks) and spiking self-attention (`SpikingSelfAttention`) form the encoder, while an ANN decoder produces segmentation maps, balancing the low-power potential of spiking computation with segmentation accuracy
- **Bimodal early fusion**: RGB + DSM channel concatenation, combined with DSM-guided modulation (`DSMGuidedModulation`) and local relative-height gating (`HeightContrastGate`) to disambiguate confusable classes such as trees vs. low vegetation
- **Multi-scale context**: spatial pyramid pooling (SPP) and multi-level dilated convolutions (`DilatedContext`) targeting clutter, trees, and fragmented low vegetation respectively
- **Learnable temporal readout**: softmax-normalized learnable temporal weights replace naive temporal averaging
- **Two-level deep supervision**: auxiliary segmentation heads on res2 / res3 features shorten gradient paths for deep layers
- **Composite loss**: weighted cross-entropy + Lovász-Softmax (convex surrogate of IoU) + two-level deep supervision losses
- **Test-time augmentation (TTA)**: multi-scale (1.0× / 1.25×) × horizontal flip, ensembled in probability space

## Architecture

```
Input: RGB(3ch) ⊕ DSM(3ch) → [T, N, 6, H, W]
        │
        ▼
┌─────────────────────────────────────────────┐
│ Spiking Encoder (step_mode='m')             │
│  stage1: SpikingConvBlock(6→64) + SEWRes   │  1/2
│  stage2: SpikingConvBlock(64→128) + SEWRes │  1/4
│  stage3: SpikingConvBlock(128→256)+ SEWRes │  1/8
│  stage4: SpikingConvBlock(256→256)+ SEWRes │  1/16
└─────────────────────────────────────────────┘
        │
        ▼
┌─────────────────────────────────────────────┐
│ Spiking Transformer Bottleneck              │
│  SpikingTransformerBlock(256, 8 heads) × 3  │  16×16=256 tokens
└─────────────────────────────────────────────┘
        │
        ▼ learnable temporal-weighted firing-rate readout
┌─────────────────────────────────────────────┐
│ ANN Decoder (UNetFormer-style)              │
│  DSM-guided modulation + height-contrast    │
│  gating, SPP / DilatedContext, WF fusion,   │
│  feature refinement head → segmentation head│
└─────────────────────────────────────────────┘
        │
        ▼
Output: [N, 6, H, W] per-pixel class scores (aux/aux2 during training)
```

## Repository Structure

```
.
├── spike_transform.py   # Model definition: SpikeTransformer network (with a single-image inference demo)
├── train.py             # Training / validation / testing pipeline, loss functions (CE + Lovász)
├── utils.py             # Dataset, augmentation, sliding-window inference, evaluation metrics
├── README.md            # English documentation (this file)
└── README_zh.md         # 中文文档
```

## Requirements

- Python 3.8+
- PyTorch 1.12+ (1.13 / 2.x recommended, CUDA required)
- [SpikingJelly](https://github.com/fangwei123456/spikingjelly) (a version containing the `spikformer` and `SpikingSelfAttention` modules; latest release recommended)
- timm, einops, tqdm, opencv-python, scikit-image, scikit-learn, matplotlib, Pillow, ipython

Installation example:

```bash
# Install a CUDA-compatible PyTorch build from https://pytorch.org first
pip install torch torchvision
pip install spikingjelly timm einops tqdm opencv-python scikit-image scikit-learn matplotlib pillow ipython
```

## Dataset Preparation

Download the dataset of your choice and set `FOLDER` in `utils.py` accordingly (default: `E:\data\`).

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

### Hunan (LoveDA-style)


## Usage

### 1. Configuration

Edit the global configuration at the top of `utils.py`:

```python
DATASET = 'Potsdam'          # 'Potsdam' / 'Vaihingen'
MODE = 'Train'               # 'Train' / 'Test'
FOLDER = "E:\\data\\"        # dataset root directory
BATCH_SIZE = 4
```

### 2. Training

```bash
python train.py
```

Key training settings (`train.py`):

- **Optimizer**: AdamW (`weight_decay=0.05`)
- **Learning rate**: `5e-4` from scratch, `1e-4` for fine-tuning, with OneCycleLR (warmup + cosine)
- **Epochs**: 50 from scratch, 30 for fine-tuning
- **Loss**: `CE + 0.75×Lovász-Softmax + 0.4×loss(aux) + 0.3×loss(aux2)` with gradient clipping (`max_norm=1.0`)
- **Augmentation**: random flip / mirror + random rot90 (completes the D4 symmetry group)
- **Checkpoints**: saved to `./resultsp/` (Potsdam), `./resultsv/` (Vaihingen), whenever validation MIoU improves

**Fine-tuning**: set `FINETUNE_FROM` in `train.py` to the best checkpoint from a previous run and resume with a lower learning rate. Newly added modules use zero-initialized identity mappings, so old checkpoints load cleanly (`strict=False`).

### 3. Testing

```bash
# Set MODE = 'Test' in utils.py and replace './resultsp/YOUR_MODEL'
# in the corresponding branch of train.py with the actual checkpoint path
python train.py
```

Testing uses sliding-window inference with multi-scale TTA (1.0× / 1.25× × horizontal flip), and reports the confusion matrix, overall accuracy, per-class F1, Kappa, and MIoU, saving colorized prediction maps.

### 4. Single-Image Inference Demo

`main()` in `spike_transform.py` provides a minimal end-to-end example (RGB + DSM) with result visualization. Update the data paths inside before running:

```bash
python spike_transform.py
```

## Evaluation Metrics

Computed by `utils.metrics` on the test set:

- Confusion Matrix
- Total Accuracy
- Per-class Accuracy / F1 Score
- Kappa Coefficient
- MIoU (Mean Intersection over Union)

## Acknowledgements

This project draws on the following works:

- [UNetFormer](https://github.com/WangLibo1995/GeoSeg): Transformer-based remote sensing segmentation architecture and training pipeline reference
- [SpikingJelly](https://github.com/fangwei123456/spikingjelly): spiking neural network training framework
- [Lovász-Softmax](https://github.com/bermanmaxim/LovaszSoftmax): convex surrogate loss of IoU
- ISPRS 2D Semantic Labeling Challenge (Potsdam / Vaihingen datasets)

## License

The code is released for research and learning purposes. Dataset copyrights belong to their respective owners.
