# WDMFT-GAN: Wavelet-Decomposed Multi-Scale Fusion and Transfer Network for Multi-Modal Medical Image Synthesis

Official PyTorch implementation of **WDMFT-GAN** (*Wavelet-Decomposed Multi-Scale Fusion and Transfer Network for Multi-Modal Medical Image Synthesis*).

## 🌟 Highlights & Architecture

WDMFT-GAN is a structure-aware, dual-pathway generative adversarial network designed to preserve both macroscopic anatomical topology and fine-grained pathological details (e.g., microvasculature and lesion boundaries) in cross-modality medical image synthesis:

1. **Wavelet-based Feature Decomposition (`WFD` / `WaveletStreamEncoder`)**: Uses orthogonal 2D Haar Discrete Wavelet Transform (`HaarDWT2D`) to explicitly separate low-frequency global anatomical structures (`LL`) from directional high-frequency edge responses (`LH`, `HL`, `HH`), constructing learnable High-Frequency Guidances ($H_1, H_2$) to modulate multi-scale feature integration.
2. **Multi-Scale Cross-Domain Interaction Fusion (`MSCIF`)**: Bridges spatial and wavelet streams across scales via parallel **Multi-Head Cross-Attention (`MultiHeadCrossAttention`)** and **Complex FFT Frequency Fusion (`FFTFrequencyFusion`)**.
3. **Multi-Scale State Transfer Mixer (`MS-STM`)**: Refines bottleneck representations through a gated residual update mechanism combining multi-receptive-field depthwise convolutions (`3×3`, `5×5`, and dilated `3×3`).

---

## 🛠️ Environment Setup

- Python >= 3.8
- PyTorch >= 1.12 (with CUDA support)
- Dependencies:

```bash
pip install torch torchvision numpy scikit-image piq dominate visdom
```

---

## 📂 Project Structure

```text
WDMFT-GAN/
├── data/               # Dataset loaders (aligned 256×256 medical image pairs)
├── models/
│   ├── networks.py     # Core WDMFT-GAN architecture (WFD, MSCIF, MS-STM, PatchGAN)
│   └── ...             # Model wrapper & optimization logic
├── options/            # Training & testing argument parsers
├── util/               # Visualization & HTML report utilities
├── train.py            # Training script
├── test.py             # Evaluation script (PSNR, SSIM, FSIM)
└── README.md
```

---

## 📊 Datasets

All datasets are preprocessed into aligned `256×256` 2D axial slices normalized to `[-1, 1]`:

- **IXI Dataset**: Healthy brain MRI ($T1 \leftrightarrow T2$, $T1 \leftrightarrow PD$)
- **SynthRAD2023**: Brain MRI-to-CT synthesis ($MRI \rightarrow CT$)
- **BraTS2020**: Pathological glioma brain MRI ($T1 \rightarrow T2$, $T1 \rightarrow FLAIR$)

Organize paired images in aligned format (`A` = source modality, `B` = target modality):

```text
datasets/your_dataset/
├── train/
└── test/
```

---

## 🚀 Training & Evaluation

### 1. Training
The default training configuration in `train.py` follows the paper protocol (`batch_size=1`, `lr=0.0004`, `100 epochs`, exponential LR decay $\gamma=0.98$, seed `42`):

```bash
python train.py --dataroot ./datasets/IXI_T1_T2 --name wdmft_ixi_t1_t2 --model pix2pix --netG wdmft_gan --input_nc 1 --output_nc 1
```

### 2. Testing & Quantitative Evaluation
Evaluate the trained checkpoint and compute **PSNR**, **SSIM**, and **FSIM**:

```bash
python test.py --dataroot ./datasets/IXI_T1_T2 --name wdmft_ixi_t1_t2 --model pix2pix --netG wdmft_gan --input_nc 1 --output_nc 1 --epoch 100
```

---

## 📝 Citation

If you find this code or paper useful in your research, please consider citing:

```bibtex
@article{zhang2026wdmft,
  title={Wavelet-Decomposed Multi-Scale Fusion and Transfer Network for Multi-Modal Medical Image Synthesis},
  author={Zhang, Qianwen and Li, Biyuan and Ma, Jinying and Liu, Jiangtao and Yao, Xiaofeng},
  year={2026}
}
```