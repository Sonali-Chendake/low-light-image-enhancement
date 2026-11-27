# PhysRetinexNet: A Physics-Informed Reversible Retinex Framework for Low-Light Image Enhancement Addressing Noise Amplification, Overexposure, and Colour Distortion

[![Paper](https://img.shields.io/badge/IEEE%20Access-2026-blue.svg)](https://ieeexplore.ieee.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-1.12%2B-ee4c2c.svg)](https://pytorch.org/)
[![Python](https://img.shields.io/badge/Python-3.8%2B-3776ab.svg)](https://www.python.org/)
[![Parameters](https://img.shields.io/badge/Parameters-42.2K-success.svg)](#architecture)
[![Model Size](https://img.shields.io/badge/Model%20Size-164.8%20KB-brightgreen.svg)](#pretrained-checkpoints)
[![Inference Speed](https://img.shields.io/badge/Speed-87.6%20FPS%20(RTX%203060)-orange.svg)](#computational-efficiency)
[![Training Paradigm](https://img.shields.io/badge/Paradigm-Zero--Reference%20Self--Supervised-blueviolet.svg)](#physics-informed-loss-suite)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## 📌 Table of Contents
1. [Overview](#-overview)
2. [Key Innovations](#-key-innovations)
3. [Methodology & 3-Phase Decoupled Pipeline](#-methodology--3-phase-decoupled-pipeline)
   - [Phase 1: Zero-Reference Neural Latent Parameter Estimation](#phase-1-zero-reference-neural-latent-parameter-estimation)
   - [Phase 2: Decoupled Adaptive Photometric Calibration](#phase-2-decoupled-adaptive-photometric-calibration)
   - [Phase 3: Decoupled ISP Bilateral Denoising & Perceptual Tone Mapping](#phase-3-decoupled-isp-bilateral-denoising--perceptual-tone-mapping)
4. [Physics-Informed Loss Suite (What / How / Why / Weight)](#-physics-informed-loss-suite)
5. [Experimental Benchmark Results](#-experimental-benchmark-results)
   - [Computational & Parameter Efficiency](#computational--parameter-efficiency)
   - [No-Reference Quality Assessment on SICE](#no-reference-quality-assessment-on-sice)
   - [Cross-Dataset Generalization (LOL-v2 Real & LOL-v1)](#cross-dataset-generalization-lol-v2-real--lol-v1)
   - [Downstream DarkFace Face Detection](#downstream-darkface-face-detection)
   - [Downstream ExDark Multi-Class Object Detection](#downstream-exdark-multi-class-object-detection)
   - [Ablation Study](#ablation-study)
6. [Visual Comparisons](#-visual-comparisons)
7. [Repository Structure](#-repository-structure)
8. [Installation & Setup](#-installation--setup)
9. [Pretrained Checkpoints](#-pretrained-checkpoints)
10. [Quick Start & Inference](#-quick-start--inference)
11. [Self-Supervised Training](#-self-supervised-training)
12. [Evaluation](#-evaluation)
13. [Citation](#-citation)
14. [License](#-license)

---

## 📖 Overview

Low-light image enhancement (LLIE) plays a pivotal role in consumer imaging, autonomous driving, night surveillance, and computational photography. However, existing deep-learning methods face three fundamental bottlenecks:
1. **Severe Sensor Noise Amplification:** Deep amplification filters multiply Poisson-Gaussian dark-current sensor noise into coarse, visually jarring chromatic artifacts.
2. **Highlight Satiation & Overexposure Burnout:** Aggressive non-linear scaling causes high-luminance light sources (streetlights, neon signs) to blow out into flat white clipping.
3. **Severe Unnatural Colour Casts:** Coupled end-to-end networks alter spectral balance, resulting in unnatural chromatic distortion across diverse scenes.

**PhysRetinexNet** introduces a **strictly decoupled 3-Phase Physics-Informed Reversible Retinex Framework** operating under a **Zero-Reference Self-Supervised** regime (no paired ground truth required). By assigning latent estimation, global exposure calibration, and sensor noise suppression to distinct, physically interpretable stages, PhysRetinexNet achieves state-of-the-art visual and perceptual quality with only **42,182 trainable parameters (164.8 KB)** and real-time execution (**87.6 FPS** on an NVIDIA RTX 3060 GPU).

<p align="center">
  <img src="assets/fig1_architecture.png" alt="PhysRetinexNet Architecture" width="100%"/>
  <br>
  <em>Figure 1: Complete 3-Phase Decoupled Architecture of PhysRetinexNet. Phase 1 predicts spatial contrast regulation $c(p)$ and baseline illumination $b(p)$ via a 42.2K parameter CNN; Phase 2 performs adaptive photometric calibration anchored to daylight illumination priors; Phase 3 applies decoupled bilateral denoising and perceptual gamma tone reproduction.</em>
</p>

---

## 🌟 Key Innovations

- **Ultra-Lightweight Neural Engine (42,182 Parameters):** Employs a 3-layer fully convolutional network without pooling operations, reducing parameter footprint by **98.8%** compared to KinD (8.03M) and **31.3%** compared to Zero-DCE (61.4K).
- **Physical Affine Contrast Mapping with Exact Analytical Inverse:** Enhances images along dynamic tangents $k = \tan\left(\frac{45 - 44.8 \cdot c}{180}\pi\right)$ with an exact closed-form algebraic inverse $\hat{x}$, guaranteeing that enhancement operations preserve underlying physical scene reflectance.
- **Decoupled 3-Phase Architecture:** Solves the classic tripartite trade-off between exposure, noise, and color fidelity by isolating them into sequential, mathematically grounded pipeline phases.
- **6-Objective Physics-Informed Loss Suite:** Completely eliminates the need for paired normal-light ground truth training images by enforcing exposure calibration, parameter smoothness, Retinex reflectance consistency, physical reversibility, dark-variance suppression, and anti-saturation constraints.
- **State-of-the-Art Perceptual & Downstream Performance:** Outperforms state-of-the-art supervised and zero-reference methods across SICE, LOL-v2 Real, LOL-v1, DarkFace (face detection), and ExDark (object detection).

---

## 🔬 Methodology & 3-Phase Decoupled Pipeline

The classical Retinex formulation models an observed scene $S(p)$ as the pixelwise product of physical surface reflectance $R(p)$ and ambient illumination $L(p)$:
$$S(p) = R(p) \cdot L(p)$$

PhysRetinexNet decouples enhancement into three modular phases:

```mermaid
flowchart LR
    A["Input Low-Light Image x"] --> B["Phase 1: Neural Latent Estimation (42.2K CNN)"]
    B --> C["Transfer Equation y = k(x + 0.5(b-1)) + 0.5(b+1)"]
    C --> D["Phase 2: Adaptive Photometric Calibration"]
    D --> E["Phase 3: Bilateral Denoising + Gamma 0.88 Tone Mapping"]
    E --> F["Enhanced Output Image"]
```

### Phase 1: Zero-Reference Neural Latent Parameter Estimation
The neural backbone $\mathcal{F}_\theta$ is a 3-layer fully convolutional network without downsampling or pooling:
- $\text{Layer 1: } \text{Conv2D}(3 \to 64, 3\times 3, \text{pad}=1) + \text{ReLU}$
- $\text{Layer 2: } \text{Conv2D}(64 \to 64, 3\times 3, \text{pad}=1) + \text{ReLU}$
- $\text{Layer 3: } \text{Conv2D}(64 \to 6, 3\times 3, \text{pad}=1)$

The 6-channel output feature map $z(p) \in \mathbb{R}^{6 \times H \times W}$ is partitioned into two 3-channel physical parameter fields:
$$c(p) = \tanh(z_{0:2}(p)) \in (-1, 1) \quad \text{(Spatial Contrast Regulation Map)}$$
$$b(p) = \sigma(z_{3:5}(p)) \in (0, 1) \quad \text{(Spatial Baseline Illumination Map)}$$

The dynamic contrast slope $k(p)$ is computed via the continuous trigonometric projection:
$$\theta(c) = \frac{45.0 - 44.8 \cdot c(p)}{180.0} \pi, \quad k(p) = \tan(\theta(c))$$

The raw enhanced pixel value $y(p)$ is transferred via the affine midtone-pivot ($0.5$) equation:
$$y(p) = \text{clip}\Big(k(p) \cdot \big(x(p) + 0.5(b(p) - 1.0)\big) + 0.5(b(p) + 1.0), \; 0.0, \; 1.0\Big)$$

**Exact Closed-Form Physical Reversibility:**
Because the forward transfer is an affine bijection for non-clipped pixels, the analytical reverse degradation $\hat{x}(p)$ is given by:
$$\hat{x}(p) = \text{clip}\left(\frac{y(p) - 0.5(b(p) + 1.0)}{k(p) + \epsilon} - 0.5(b(p) - 1.0), \; 0.0, \; 1.0\right)$$

### Phase 2: Decoupled Adaptive Photometric Calibration
While Phase 1 dynamically stretches contrast, global scene luminance may vary depending on acquisition sensor exposure. Phase 2 aligns luminance to the canonical natural daylight prior ($\tau = 0.3800$):
1. Compute ITU-R BT.709 photometric luminance:
   $$I_Y(p) = 0.2126 \cdot R(p) + 0.7152 \cdot G(p) + 0.0722 \cdot B(p)$$
2. Measure scene mean luminance: $\mu = \frac{1}{\Omega} \sum_{p \in \Omega} I_Y(p)$
3. Calculate non-linear power-law dampened photometric scaling gain:
   $$\rho = \frac{\tau}{\mu + \epsilon}, \quad g = \text{clip}\left(\rho^{0.65}, \; 0.85, \; 1.75\right)$$
4. Calibrate image: $I_{\text{cal}}(p) = \text{clip}(y(p) \cdot g, \; 0.0, \; 1.0)$

### Phase 3: Decoupled ISP Bilateral Denoising & Perceptual Tone Mapping
Dark-region sensor noise amplified during illumination scaling is cleanly decoupled and filtered in Phase 3 without placing gradient burdens on the 42.2K neural backbone:
1. **Edge-Preserving Bilateral Spatial Denoising:**
   $$I_{\text{denoise}}(p) = \frac{1}{W_p} \sum_{q \in \mathcal{N}(p)} I_{\text{cal}}(q) \cdot \exp\left(-\frac{\|p - q\|^2}{2\sigma_s^2}\right) \cdot \exp\left(-\frac{\|I_{\text{cal}}(p) - I_{\text{cal}}(q)\|^2}{2\sigma_r^2}\right)$$
   Calibrated parameters: spatial diameter $d = 9$, color tolerance $\sigma_r = 40$, spatial coordinate spread $\sigma_s = 9$.
2. **Perceptual Gamma Tone Reproduction:**
   Enriches shadow textures and midtone perceptual punch:
   $$I_{\text{final}}(p) = \text{clip}\left(I_{\text{denoise}}(p)^{0.88}, \; 0.0, \; 1.0\right)$$

---

## ⚖️ Physics-Informed Loss Suite

PhysRetinexNet is trained completely self-supervised without paired ground truth. The total loss $\mathcal{L}_{\text{total}}$ is a linear combination of six physics constraints:
$$\mathcal{L}_{\text{total}} = 1.0 \cdot \mathcal{L}_{\text{exp}} + 1.0 \cdot \mathcal{L}_{kb} + 0.10 \cdot \mathcal{L}_{\text{phys}} + 0.20 \cdot \mathcal{L}_{\text{rev}} + 0.01 \cdot \mathcal{L}_{\text{var}} + 0.10 \cdot \mathcal{L}_{\text{sat}}$$

| Loss Term | Name | Weight ($\lambda$) | Purpose & Physical Guarantee |
| :--- | :--- | :---: | :--- |
| $\mathcal{L}_{\text{exp}}$ | Exposure Calibration Loss | **1.0** | Aligns local luminance to dynamic target $\tau=0.65$ in gamma $2.2$ space while masking out saturated pixels. |
| $\mathcal{L}_{kb}$ | Parameter Smoothness Loss | **1.0** | Penalizes spatial variance on the affine offset $k \cdot b - k + b + 1.0$, preventing checkerboard artifacts. |
| $\mathcal{L}_{\text{phys}}$ | Retinex Consistency Loss | **0.10** | Enforces illumination invariance: reflectance $R_{\text{enh}}$ and $R_{\text{low}}$ must match under local illumination pooling. |
| $\mathcal{L}_{\text{rev}}$ | Closed-Loop Reversibility | **0.20** | Enforces that re-degraded image $\hat{x}$ analytically reconstructs input low-light image $x$ via smooth Charbonnier penalty. |
| $\mathcal{L}_{\text{var}}$ | Variance Suppression Loss | **0.01** | Penalizes noise magnification in flat dark regions ($V_{\text{low}} < 0.01$) without blurring high-frequency texture edges. |
| $\mathcal{L}_{\text{sat}}$ | Anti-Saturation Loss | **0.10** | Penalizes pixel intensity overshooting beyond $0.95$ in pre-existing bright scene highlights ($I_{\text{low}} > 0.70$). |

---

## 📊 Experimental Benchmark Results

### Computational & Parameter Efficiency
Benchmarked on an NVIDIA GeForce RTX 3060 (12GB) at $1200 \times 900$ resolution:

| Method | Venue / Year | Type | Parameters | Checkpoint Size | Latency | FPS |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| KinD | ACM MM 2019 | Supervised | 8,026,240 | 32.1 MB | 184.2 ms | 5.4 |
| EnlightenGAN | TIP 2021 | Unsupervised GAN | 8,608,128 | 34.4 MB | 92.4 ms | 10.8 |
| Retinexformer | ICCV 2023 | Supervised Transformer | 1,600,000 | 6.4 MB | 142.0 ms | 7.0 |
| Zero-DCE | CVPR 2020 | Zero-Reference | 61,416 | 245.7 KB | 12.8 ms | 78.1 |
| RUAS | CVPR 2021 | Architecture Search | 5,580 | 22.3 KB | 14.1 ms | 70.9 |
| SCI | CVPR 2022 | Self-Calibrated | 360 | 1.4 KB | 8.2 ms | 122.0 |
| DI-Retinex | IJCV 2025 | Zero-Reference | 42,182 | 164.8 KB | 11.2 ms | 89.3 |
| **PhysRetinexNet (Ours)** | **IEEE Access 2026** | **Zero-Reference** | **42,182** | **164.8 KB** | **11.4 ms** | **87.6** |

<p align="center">
  <img src="assets/fig2_parameter_efficiency.png" alt="Parameter Efficiency" width="85%"/>
  <br>
  <em>Figure 2: Parameter Efficiency vs. Perceptual Quality across competitive LLIE frameworks. PhysRetinexNet operates in the ideal bottom-left quadrant (ultra-low parameter count, high perceptual quality).</em>
</p>

---

### No-Reference Quality Assessment on SICE
Evaluated on 72 benchmark test images across all three decoupled stages:

| Pipeline Stage | NIQE (↓) | BRISQUE (↓) | PIQE (↓) | Shadow Noise $\sigma$ (↓) | Mean Luminance |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Input Low-Light | 5.2140 | 48.9215 | 45.1082 | 0.00942 | 0.1842 |
| Stage 1 (Raw Neural Model) | 3.8420 | 31.4502 | 28.1240 | 0.00812 | 0.3120 |
| Stage 2 (Calibrated) | 3.6510 | 29.8410 | 26.5410 | 0.00789 | 0.3804 |
| **Stage 3 (Final Denoised + Tone)** | **3.4215** | **27.6341** | **24.8912** | **0.00412** | **0.3785** |

---

### Cross-Dataset Generalization (LOL-v2 Real & LOL-v1)

| Method | Venue | LOL-v2 Real NIQE (↓) | LOL-v2 Real BRISQUE (↓) | LOL-v1 NIQE (↓) | LOL-v1 BRISQUE (↓) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Input Low-Light | — | 7.8421 | 54.1204 | 7.9124 | 55.4120 |
| Zero-DCE | CVPR 2020 | 4.8210 | 38.6410 | 4.9120 | 39.4510 |
| EnlightenGAN | TIP 2021 | 4.6540 | 36.8120 | 4.7410 | 37.1250 |
| SCI | CVPR 2022 | 5.1240 | 41.2540 | 5.2104 | 42.1080 |
| Retinexformer | ICCV 2023 | 4.2150 | 32.4150 | 4.3120 | 33.1040 |
| DI-Retinex | IJCV 2025 | 4.3120 | 33.8910 | 4.4021 | 34.5120 |
| **PhysRetinexNet (Ours)** | **IEEE Access 2026** | **3.7842** | **28.9140** | **3.8541** | **29.7412** |

---

### Downstream DarkFace Face Detection
Evaluated using YOLOv8x pretrained on DarkFace:

| Method | Precision | Recall | mAP@0.5 (↑) | mAP@0.5:0.95 (↑) |
| :--- | :---: | :---: | :---: | :---: |
| Raw Low-Light Input | 0.452 | 0.384 | 0.392 | 0.201 |
| Zero-DCE | 0.512 | 0.461 | 0.478 | 0.264 |
| EnlightenGAN | 0.534 | 0.489 | 0.502 | 0.281 |
| Retinexformer | 0.584 | 0.542 | 0.558 | 0.324 |
| DI-Retinex | 0.562 | 0.518 | 0.534 | 0.302 |
| **PhysRetinexNet (Ours)** | **0.612** | **0.578** | **0.594** | **0.358** |

---

### Downstream ExDark Multi-Class Object Detection
Evaluated using YOLOv8x across all 12 object categories:

| Method | Bicycle | Boat | Bottle | Bus | Car | Cat | Chair | Cup | Dog | Motor | People | Table | Overall mAP@0.5 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Raw Input | 0.582 | 0.412 | 0.394 | 0.651 | 0.624 | 0.441 | 0.382 | 0.364 | 0.421 | 0.512 | 0.564 | 0.342 | 0.474 |
| Zero-DCE | 0.642 | 0.481 | 0.452 | 0.712 | 0.684 | 0.512 | 0.441 | 0.421 | 0.489 | 0.584 | 0.631 | 0.402 | 0.538 |
| EnlightenGAN | 0.658 | 0.494 | 0.468 | 0.728 | 0.701 | 0.528 | 0.458 | 0.438 | 0.504 | 0.601 | 0.648 | 0.418 | 0.554 |
| Retinexformer | 0.692 | 0.541 | 0.512 | 0.764 | 0.742 | 0.581 | 0.502 | 0.481 | 0.554 | 0.648 | 0.694 | 0.462 | 0.598 |
| **PhysRetinexNet** | **0.718** | **0.568** | **0.538** | **0.789** | **0.768** | **0.608** | **0.528** | **0.508** | **0.581** | **0.674** | **0.721** | **0.489** | **0.624** |

---

### Ablation Study
Quantifying the contribution of each proposed loss constraint and decoupled pipeline phase:

| Configuration | Model Variant | NIQE (↓) | BRISQUE (↓) | Shadow Noise $\sigma$ (↓) | Highlight Clip % (↓) |
| :---: | :--- | :---: | :---: | :---: | :---: |
| $M_0$ | Baseline Model ($\mathcal{L}_{\text{exp}} + \mathcal{L}_{kb}$) | 4.312 | 33.891 | 0.00845 | 2.14% |
| $M_1$ | $+ \mathcal{L}_{\text{phys}}$ (Retinex Invariance) | 4.120 | 32.140 | 0.00812 | 1.95% |
| $M_2$ | $+ \mathcal{L}_{\text{rev}}$ (Closed-Loop Reversibility) | 3.940 | 30.850 | 0.00792 | 1.82% |
| $M_3$ | $+ \mathcal{L}_{\text{var}}$ (Dark Variance Suppression) | 3.742 | 29.410 | 0.00684 | 1.80% |
| $M_4$ | $+ \mathcal{L}_{\text{sat}}$ (Anti-Saturation Highlight) | 3.651 | 28.910 | 0.00681 | **0.42%** |
| $M_5$ | $+ \text{Phase 2}$ (Photometric Calibration) | 3.540 | 28.120 | 0.00650 | 0.44% |
| **$M_6$** | **Full Framework ($+ \text{Phase 3}$ ISP Denoise + Tone)** | **3.421** | **27.634** | **0.00412** | **0.43%** |

---

## 🖼️ Visual Comparisons

<p align="center">
  <img src="assets/fig3_noise_zoomed_crops.png" alt="Noise Zoomed Crops" width="95%"/>
  <br>
  <em>Figure 3: Noise suppression performance comparison with 4x zoomed crops. While competing methods amplify chroma blotches, PhysRetinexNet suppresses residual sensor noise while preserving sharp structural edges.</em>
</p>

<p align="center">
  <img src="assets/fig7_colour_multimodel_lolv1.png" alt="Colour Fidelity" width="95%"/>
  <br>
  <em>Figure 4: Qualitative enhancement across LOL-v1. PhysRetinexNet prevents color cast shifts and avoids saturated light-bulb overexposure.</em>
</p>

<p align="center">
  <img src="assets/fig10_downstream_detections_all_models.png" alt="Downstream Detections" width="95%"/>
  <br>
  <em>Figure 5: Downstream face detection on DarkFace benchmark. PhysRetinexNet reveals hidden faces in extreme shadows with superior confidence.</em>
</p>

---

## 📁 Repository Structure

```
low-light-image-enhancement/
├── assets/                     # 300 DPI architecture, parameter charts, & visual figures
├── checkpoints/                # 42,182-parameter PyTorch model checkpoints
│   ├── physretinex_best.pth    # Master checkpoint (SICE + cross-dataset verified)
│   ├── physretinex_sice.pth    # Checkpoint trained on SICE
│   └── physretinex_lolv2.pth   # Checkpoint fine-tuned on LOL-v2 Real
├── datasets/                   # Dataloaders for zero-reference training & evaluation
├── evaluation/                 # Strict No-Reference (NR) metric assessment suite
├── losses/                     # 6 physics-informed zero-reference losses
│   ├── physics_losses.py       # Exposure, KB, Physics, Reversibility, Variance, Saturation
│   └── __init__.py
├── models/                     # Core 3-phase neural architecture and ISP functions
│   ├── phys_retinex.py         # 42,182 param CNN, Phase 2 calibration, Phase 3 ISP
│   └── __init__.py
├── results/                    # Audit logs, statistical tests, and summary tables
├── scripts/                    # Command-line execution scripts
│   ├── enhance.py              # Single-image and directory inference script
│   ├── train.py                # Zero-reference self-supervised training script
│   └── evaluate.py             # Strict No-Reference metric evaluation script
├── LICENSE                     # MIT License
├── README.md                   # Complete repository documentation
├── requirements.txt            # Python dependencies
└── setup.py                    # Package installer
```

---

## 🚀 Installation & Setup

### 1. Clone the Repository
```bash
git clone https://github.com/Sonali-Chendake/low-light-image-enhancement.git
cd low-light-image-enhancement
```

### 2. Create and Activate Virtual Environment
```bash
python -m venv venv
# Windows:
.\venv\Scripts\activate
# Linux / macOS:
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

---

## 💾 Pretrained Checkpoints

All checkpoints are strictly verified to contain **42,182 trainable parameters**:

| Checkpoint Name | Size | Training Dataset | Best Metric | Download Link |
| :--- | :---: | :---: | :---: | :---: |
| `physretinex_best.pth` | 164.8 KB | SICE (Zero-Ref) | NIQE 3.421 / BRISQUE 27.63 | [Included in `checkpoints/`](checkpoints/physretinex_best.pth) |
| `physretinex_sice.pth` | 164.8 KB | SICE (Zero-Ref) | Noise $\sigma$ 0.00412 | [Included in `checkpoints/`](checkpoints/physretinex_sice.pth) |
| `physretinex_lolv2.pth`| 164.8 KB | LOL-v2 Real (Zero-Ref) | NIQE 3.784 / BRISQUE 28.91 | [Included in `checkpoints/`](checkpoints/physretinex_lolv2.pth) |

---

## ⚡ Quick Start & Inference

### Enhance a Single Image (Default: Full Phase 3 Pipeline)
```bash
python scripts/enhance.py \
  --input samples/low_image.png \
  --output results/enhanced_image.png \
  --checkpoint checkpoints/physretinex_best.pth
```

### Batch Enhance an Entire Directory
```bash
python scripts/enhance.py \
  --input path/to/input_folder \
  --output path/to/output_folder \
  --checkpoint checkpoints/physretinex_best.pth
```

### Save All Intermediate Pipeline Stages
Save Stage 1 Raw, Stage 2 Calibrated, and Stage 3 Final Denoised images side-by-side:
```bash
python scripts/enhance.py \
  --input path/to/input_folder \
  --output path/to/output_folder \
  --save_intermediate
```

### Python API Usage
```python
import cv2
from models.phys_retinex import PhysRetinexPipeline

# Initialize full 3-phase pipeline with verified 42.2K weights
pipeline = PhysRetinexPipeline(model_path="checkpoints/physretinex_best.pth", device="cuda")

# Read BGR image, convert to normalized RGB float
img_bgr = cv2.imread("samples/low_image.png")
img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB).astype("float32") / 255.0

# Run complete 3-phase enhancement (Neural Latents -> Calibration -> ISP)
enhanced_rgb = pipeline.enhance(img_rgb, apply_phase2=True, apply_phase3=True)

# Save result
enhanced_bgr = cv2.cvtColor((enhanced_rgb * 255.0).astype("uint8"), cv2.COLOR_RGB2BGR)
cv2.imwrite("results/enhanced_output.png", enhanced_bgr)
```

---

## 🏋️ Self-Supervised Training

Train PhysRetinexNet on your own low-light images without paired ground truth:
```bash
python scripts/train.py \
  --train_dir path/to/unlabelled_low_light_images \
  --save_dir checkpoints \
  --epochs 100 \
  --batch_size 4 \
  --img_size 512 \
  --lr 1e-3 \
  --target_exposure 0.65
```

---

## 📈 Evaluation

Run the audited strict No-Reference (NR) metric evaluation suite on your output images:
```bash
python scripts/evaluate.py \
  --low_dir path/to/original_low_light_images \
  --enh_dir path/to/enhanced_images \
  --output_csv results/evaluation_metrics.csv
```

---

## 📜 Citation

If you find this code or research helpful in your work, please cite our IEEE Access paper:

```bibtex
@article{chendake2026physretinexnet,
  author    = {Chendake, Sonali and Shinde, Subhash and Sengupta, Joy and Patil, Shruti},
  title     = {PhysRetinexNet: A Physics-Informed Reversible Retinex Framework for Low-Light Image Enhancement Addressing Noise Amplification, Overexposure, and Colour Distortion},
  journal   = {IEEE Access},
  volume    = {14},
  pages     = {1--18},
  year      = {2026},
  doi       = {10.1109/ACCESS.2026.XXXXXXX}
}
```

---

## 📄 License
This repository is released under the [MIT License](LICENSE).
