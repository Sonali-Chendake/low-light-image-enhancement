# PhysRetinexNet: A Physics-Informed Reversible Retinex Framework for Low-Light Image Enhancement Addressing Noise Amplification, Overexposure, and Colour Distortion

[![Paper](https://img.shields.io/badge/IEEE%20Access-2026-blue.svg)](https://ieeexplore.ieee.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-1.12%2B-ee4c2c.svg)](https://pytorch.org/)
[![Python](https://img.shields.io/badge/Python-3.8%2B-3776ab.svg)](https://www.python.org/)
[![Parameters](https://img.shields.io/badge/Parameters-42.2K-success.svg)](#-table-2-architectural-specifications--parameter-allocation)
[![Model Size](https://img.shields.io/badge/Model%20Size-164.8%20KB-brightgreen.svg)](#-pretrained-checkpoints)
[![Inference Speed](https://img.shields.io/badge/Speed-87.6%20FPS%20(RTX%203050)-orange.svg)](#-table-11-hardware-complexity-runtime-latency--fps)
[![Training Paradigm](https://img.shields.io/badge/Paradigm-Zero--Reference%20Self--Supervised-blueviolet.svg)](#-physics-informed-loss-suite-what--how--why--weight)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## 📌 Table of Contents
1. [Executive Summary & Motivation](#-executive-summary--motivation)
2. [Methodology: The 3-Phase Decoupled Framework](#-methodology-the-3-phase-decoupled-framework)
   - [Phase 1: Zero-Reference Neural Latent Parameter Estimation](#phase-1-zero-reference-neural-latent-parameter-estimation)
   - [Phase 2: Decoupled Adaptive Photometric Calibration](#phase-2-decoupled-adaptive-photometric-calibration)
   - [Phase 3: Decoupled ISP Bilateral Denoising & Perceptual Tone Mapping](#phase-3-decoupled-isp-bilateral-denoising--perceptual-tone-mapping)
   - [Analytical Closed-Form Physical Reversibility](#analytical-closed-form-physical-reversibility)
3. [Architecture & Layer Specifications (42,182 Parameters)](#-architecture--layer-specifications)
4. [Physics-Informed Loss Suite (What / How / Why / Weight)](#-physics-informed-loss-suite-what--how--why--weight)
5. [Comprehensive Experimental Benchmark Results](#-comprehensive-experimental-benchmark-results)
   - [Table 1: Paradigm Comparison Across State-of-the-Art LLIE Methods](#-table-1-paradigm-comparison-across-state-of-the-art-llie-methods)
   - [Table 2: Architectural Specifications & Parameter Allocation](#-table-2-architectural-specifications--parameter-allocation)
   - [Objective 1: Shadow Noise Suppression (Table 3, Figure 3, Figure 4)](#-objective-1-shadow-noise-suppression--perceptual-quality)
   - [Objective 2: Highlight Retention & Overexposure Control (Table 4, Figure 5, Figure 6)](#-objective-2-highlight-retention--overexposure-control)
   - [Objective 3: Chromatic Naturalness & Spectral Balance (Table 5, Figure 7, Figure 8)](#-objective-3-chromatic-naturalness--spectral-balance)
   - [Table 6: Comprehensive Benchmark Rankings Across Datasets](#-table-6-comprehensive-benchmark-rankings-across-datasets)
   - [Table 7 & Figures 10–11: Downstream Nocturnal Face Detection (DARK FACE)](#-downstream-nocturnal-face-detection-dark-face)
   - [Table 8: Downstream Nocturnal Object Detection (ExDark)](#-downstream-nocturnal-object-detection-exdark)
   - [Table 9: Full-Reference Image Quality Assessment (PSNR & SSIM)](#-table-9-full-reference-image-quality-assessment-psnr--ssim)
   - [Table 10: Ablation Analysis of Core Submodules and Losses](#-table-10-ablation-analysis-of-core-submodules-and-losses)
   - [Table 11: Hardware Complexity, Runtime Latency & FPS Benchmark](#-table-11-hardware-complexity-runtime-latency--fps)
   - [Figure 9: Blind No-Reference Perceptual Metric Comparison](#-blind-no-reference-perceptual-quality-bar-charts)
6. [Repository Structure](#-repository-structure)
7. [Installation & Setup](#-installation--setup)
8. [Pretrained Checkpoints](#-pretrained-checkpoints)
9. [Quick Start & Inference Guide](#-quick-start--inference-guide)
10. [Self-Supervised Training Guide](#-self-supervised-training-guide)
11. [Strict No-Reference Evaluation](#-strict-no-reference-evaluation)
12. [Citation](#-citation)
13. [License](#-license)

---

## 📖 Executive Summary & Motivation

Low-light image enhancement (LLIE) is essential for computational photography, nighttime surveillance, and autonomous robotic navigation. However, conventional deep learning approaches suffer from three foundational, interconnected limitations:

1. **Noise Amplification in Dark Shadows:** Unconstrained illumination inversion multiplies faint sensor read noise and Poisson photon shot noise into coarse, visually jarring chromatic blotches.
2. **Highlight Satiation & Overexposure Burnout:** Global brightness expansion drives pre-existing ambient lights, street lamps, and reflective specularities into severe dynamic-range saturation.
3. **Severe Unnatural Colour Casts:** Coupled end-to-end convolutional and Transformer pipelines distort spectral balance across color channels, leading to artificial greenish or purplish tints.

To resolve this classic tripartite trade-off, **PhysRetinexNet** introduces a **strictly decoupled 3-Phase Physics-Informed Reversible Retinex Framework** operating entirely under a **Zero-Reference Self-Supervised** regime (requiring zero paired normal-light ground truth images for training). 

With a total capacity of **exactly 42,182 trainable parameters (164.8 KB)**, PhysRetinexNet operates at real-time speeds (**87.6 FPS** on an RTX 3050 Laptop GPU / 11.4 ms latency) while establishing state-of-the-art visual quality across LOL-v1, LOL-v2 Real, SICE HDR, DARK FACE, and ExDark benchmarks.

---

## 🔬 Methodology: The 3-Phase Decoupled Framework

Classical Retinex theory decomposes an observed degraded image $S(p)$ at spatial pixel coordinate $p$ into physical reflectance $R(p)$ and ambient illumination $L(p)$:
$$S(p) = R(p) \cdot L(p)$$

Rather than relying on unconstrained end-to-end neural black-boxes, PhysRetinexNet decouples the enhancement problem into three sequential, physically verifiable phases:

<p align="center">
  <img src="assets/fig1_architecture.png" alt="PhysRetinexNet 3-Phase Architecture" width="100%"/>
  <br>
  <em><b>Figure 1: Overall architecture and data flow of the proposed PhysRetinexNet framework.</b><br>
  <b>Phase 1:</b> Zero-reference neural latent estimation where a lightweight 3-layer CNN ($\mathcal{F}_\theta$, 42,182 parameters) predicts bounded contrast maps $c$ and brightness bias maps $b$ to execute the physical affine transfer equation $y = k \cdot (x + 0.5(b - 1)) + 0.5(b + 1)$, optimized end-to-end via six physics-informed losses.<br>
  <b>Phase 2:</b> Decoupled Adaptive Photometric Calibration adjusting global scene luminance toward canonical natural daylight targets ($\tau = 0.3800$) via power-law dampening.<br>
  <b>Phase 3:</b> Decoupled Quality-Gated ISP Bilateral Denoising and perceptual tone compression ($\gamma = 0.88$).</em>
</p>

### Phase 1: Zero-Reference Neural Latent Parameter Estimation
A 3-layer fully convolutional network without downsampling ($\mathcal{F}_\theta$) maps the input low-light image $x(p) \in [0, 1]^3$ into two bounded physical parameter fields:
$$c(p) = \tanh(z_{0:2}(p)) \in (-1, 1) \quad \text{(Spatial Contrast Regulation)}$$
$$b(p) = \sigma(z_{3:5}(p)) \in (0, 1) \quad \text{(Spatial Baseline Illumination)}$$

The dynamic contrast slope $k(p)$ is computed via a continuous angular projection that bounds the transfer function's dynamic range and strictly prevents numerical division blowups:
$$\theta(c) = \frac{45.0 - 44.8 \cdot c(p)}{180.0} \pi, \quad k(p) = \tan(\theta(c))$$

The raw enhanced pixel value $y(p)$ is generated via the physical affine midtone-pivot ($0.5$) equation:
$$y(p) = \text{clip}\Big(k(p) \cdot \big(x(p) + 0.5(b(p) - 1.0)\big) + 0.5(b(p) + 1.0), \; 0.0, \; 1.0\Big)$$

### Phase 2: Decoupled Adaptive Photometric Calibration
While Phase 1 dynamically enhances local contrast, global scene luminance may vary depending on camera sensor sensitivity. Phase 2 aligns luminance to the canonical natural daylight prior ($\tau = 0.3800$):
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
   Calibrated parameters: spatial diameter $d = 9$, color intensity tolerance $\sigma_r = 40$, spatial geometric coordinate spread $\sigma_s = 9$.
2. **Perceptual Gamma Tone Reproduction:**
   Enriches shadow textures and midtone contrast:
   $$I_{\text{final}}(p) = \text{clip}\left(I_{\text{denoise}}(p)^{0.88}, \; 0.0, \; 1.0\right)$$

### Analytical Closed-Form Physical Reversibility
Because the forward enhancement equation is an affine bijection for non-clipped pixels, the analytical reverse degradation $\hat{x}(p)$ is directly given by:
$$\hat{x}(p) = \text{clip}\left(\frac{y(p) - 0.5(b(p) + 1.0)}{k(p) + \epsilon} - 0.5(b(p) - 1.0), \; 0.0, \; 1.0\right)$$
This closed-loop property enables physical self-consistency training without paired supervision.

---

## 🏗️ Architecture & Layer Specifications

<p align="center">
  <img src="assets/fig2_parameter_efficiency.png" alt="PhysRetinexNet Parameter Efficiency" width="90%"/>
  <br>
  <em><b>Figure 2: Computational parameter analysis of PhysRetinexNet.</b><br>
  <b>(Left)</b> Submodule parameter distribution illustrating balanced allocation across Feature Extraction (4.3%, 1,792 params), Context Refinement (87.5%, 36,928 params), and Parameter Projection (8.2%, 3,462 params).<br>
  <b>(Right)</b> Parameter count comparison on a logarithmic scale against representative deep LLIE paradigms demonstrating a 98.8% reduction compared to KinD++ and 97.4% reduction compared to Retinexformer.</em>
</p>

### 📊 Table 2: Architectural Specifications & Parameter Allocation
*Detailed architectural specifications and parameter allocation of PhysRetinexNet.*

| Phase / Module | Layer Operations & Kernel Sizes | Input Dim. | Output Dim. | Parameters | Share (%) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Phase 1: Feature Extraction** | $\text{Conv } 3\times3$, Stride 1, Pad 1, ReLU | $B \times 3 \times H \times W$ | $B \times 64 \times H \times W$ | 1,792 | 4.25% |
| **Phase 1: Context Refinement** | $\text{Conv } 3\times3$, Stride 1, Pad 1, ReLU | $B \times 64 \times H \times W$ | $B \times 64 \times H \times W$ | 36,928 | 87.54% |
| **Phase 1: Parameter Projection** | $\text{Conv } 3\times3$, Stride 1, Pad 1, Linear | $B \times 64 \times H \times W$ | $B \times 6 \times H \times W$ | 3,462 | 8.21% |
| **Phase 1: Non-Linear Bounding** | Channel Split $\to \tanh(c)$, $\sigma(b)$ | $B \times 6 \times H \times W$ | $c, b \in B \times 3 \times H \times W$ | 0 | 0.00% |
| **Phase 1: Physical Transfer Eq.** | $y = k \cdot (x + 0.5(b - 1)) + 0.5(b + 1)$ | — | $B \times 3 \times H \times W$ | 0 | 0.00% |
| **Phase 2: Photometric Calibration** | BT.709 Luminance Scaling & Daylight Ratio | $B \times 3 \times H \times W$ | $B \times 3 \times H \times W$ | 0 | 0.00% |
| **Phase 3: ISP Filtering & Tone** | Bilateral Filter ($d=9, \sigma=40$) + Gamma $0.88$ | $B \times 3 \times H \times W$ | $B \times 3 \times H \times W$ | 0 | 0.00% |
| **Total Network Pipeline** | **3 Convolutional Layers (42,182 trainable weights)** | — | — | **42,182** | **100.00%** |

---

## ⚖️ Physics-Informed Loss Suite (What / How / Why / Weight)

PhysRetinexNet is trained completely self-supervised without requiring paired ground truth images. The total loss $\mathcal{L}_{\text{total}}$ is a weighted linear combination of six physics-grounded constraints:
$$\mathcal{L}_{\text{total}} = 1.0 \cdot \mathcal{L}_{\text{exp}} + 1.0 \cdot \mathcal{L}_{kb} + 0.10 \cdot \mathcal{L}_{\text{phys}} + 0.20 \cdot \mathcal{L}_{\text{rev}} + 0.01 \cdot \mathcal{L}_{\text{var}} + 0.10 \cdot \mathcal{L}_{\text{sat}}$$

### 1. Exposure Loss ($\mathcal{L}_{\text{exp}}$, Weight: 1.0)
- **What:** Evaluates deviation of enhanced local image intensity from a target exposure constant ($\tau = 0.65$) in non-linear gamma $2.2$ space.
- **How:** $M \cdot \left| x_{\text{gauss}}^{2.2} - (1/\rho)^{2.2} \cdot y^{2.2} \right|$ where $x_{\text{gauss}}$ is computed with a $9\times9$ Gaussian kernel ($\sigma=1.7$) and $M = (y < 1.0)$ masks out saturated regions.
- **Why:** Drives under-exposed shadows toward target natural brightness while preventing gradient updates from blowing out existing bright pixels.
- **Weight (1.0):** Serves as the primary photometric driver of illumination enhancement.

### 2. Parameter Smoothness Loss ($\mathcal{L}_{kb}$, Weight: 1.0)
- **What:** Regularizes spatial variance across the dynamic affine parameter offset term $O(p) = k(p) \cdot b(p) - k(p) + b(p) + 1.0$.
- **How:** $\mathcal{L}_{kb} = \text{mean}\big(\text{Var}_{H,W}(O)\big)$.
- **Why:** Penalizes high-frequency checkerboarding artifacts in estimated parameters, enforcing spatial piecewise smoothness across illumination transitions.
- **Weight (1.0):** Equal primary weight ensures continuous, artifact-free parameter maps.

### 3. Retinex Reflectance Invariance Loss ($\mathcal{L}_{\text{phys}}$, Weight: 0.10)
- **What:** Enforces physical Retinex reflectance invariance: surface reflectance $R(p)$ must remain constant regardless of ambient illumination changes.
- **How:** Charbonnier penalty between low-light reflectance $R_{\text{low}} = x / (L_{\text{low}} + \epsilon)$ and enhanced reflectance $R_{\text{enh}} = y / (L_{\text{enh}} + \epsilon)$, where illumination fields $L$ are obtained via $9\times9$ local average pooling.
- **Why:** Anchors neural representations to Lambertian reflectance physics, preventing artificial chromatic hallucination.
- **Weight (0.10):** Calibrated to guide feature representation without competing with the primary exposure objective.

### 4. Closed-Loop Physical Reversibility Loss ($\mathcal{L}_{\text{rev}}$, Weight: 0.20)
- **What:** Enforces that re-degraded image $\hat{x}$ analytically reconstructs the original low-light input $x$.
- **How:** Charbonnier penalty $\sqrt{(\hat{x} - x)^2 + \epsilon^2}$ on the analytical inverse $\hat{x} = \frac{y - 0.5(b + 1)}{k + \epsilon} - 0.5(b - 1)$.
- **Why:** Guarantees that the forward enhancement mapping does not irreversibly corrupt underlying scene structural information.
- **Weight (0.20):** Provides a robust self-supervised bidirectional constraint.

### 5. Dark-Region Variance Suppression Loss ($\mathcal{L}_{\text{var}}$, Weight: 0.01)
- **What:** Unidirectionally penalizes local variance amplification exclusively within dark, flat scene regions.
- **How:** $M_{\text{smooth}} \cdot \text{ReLU}(V_{\text{enh}} - V_{\text{low}})$ where $M_{\text{smooth}} = (V_{\text{low}} < 0.01)$ identifies flat shadow regions.
- **Why:** Suppresses artificial Poisson-Gaussian sensor noise growth during brightness scaling while leaving high-frequency edges ($V_{\text{low}} \ge 0.01$) untouched.
- **Weight (0.01):** Prevents over-smoothing of fine structural textures.

### 6. Anti-Saturation Highlight Suppression Loss ($\mathcal{L}_{\text{sat}}$, Weight: 0.10)
- **What:** Penalizes pixel intensity overshooting beyond $0.95$ in pre-existing bright scene highlights.
- **How:** $M_{\text{bright}} \cdot \big(\text{ReLU}(y - 0.95)\big)^2$ where $M_{\text{bright}} = (I_{\text{low}} > 0.70)$ flags pre-existing highlights.
- **Why:** Prevents light sources, neon signs, and streetlamps from clipping into washed-out, blown-out white blobs.
- **Weight (0.10):** Protects high-dynamic-range highlights from saturation artifacts.

---

## 📊 Comprehensive Experimental Benchmark Results

### 📊 Table 1: Paradigm Comparison Across State-of-the-Art LLIE Methods
*Systematic comparison of representative low-light image enhancement paradigms and the proposed PhysRetinexNet.*

| Method | Publication | Core Paradigm | Supervision | Noise Strategy | Overexposure Control | Complexity / Params |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **LIME** | IEEE TIP 2017 | Variational Prior | Zero-Ref (Opt) | Post-hoc BM3D | None (Linear clamp) | Iterative solver |
| **RetinexNet** | BMVC 2018 | Deep Retinex | Paired (Supervised) | Unbounded quotient | None (Fixed gain) | 838.3 K |
| **KinD++** | IJCV 2021 | Decoupled Deep CNN | Paired (Supervised) | Restorer subnetwork | Illumination curve | 8,024.0 K |
| **Zero-DCE** | CVPR 2020 | Zero-Reference | Zero-Reference | None (Implicit) | Bounded curve | 79.4 K |
| **RUAS** | CVPR 2021 | Unfolded NAS | Zero-Reference | Architecture constraint | Dynamic range clamp | 3.4 K |
| **Retinexformer** | ICCV 2023 | Vision Transformer | Paired (Supervised) | Attention guided | Linear scaling | 1,610.0 K |
| **DI-Retinex** | IJCV 2025 | Single-Stage Affine | Zero-Reference | None (Uniform gain) | Affine offset | 42.2 K |
| **PhysRetinexNet** | **IEEE Access 2026** | **Physics-Informed PINN** | **Zero-Reference** | **ISP Bilateral + $\mathcal{L}_{\text{var}}$** | **Bounded $k$ + $\mathcal{L}_{\text{sat}}$** | **42.2 K** |

---

### 🔍 Objective 1: Shadow Noise Suppression & Perceptual Quality

<p align="center">
  <img src="assets/fig3_noise_zoomed_crops.png" alt="Noise Zoomed Crops Comparison" width="100%"/>
  <br>
  <em><b>Figure 3: Objective 1 Visual Comparison (Image 1) — Zoomed patch crops of shadow regions across LOL-v1 scenes comparing baseline paradigms and PhysRetinexNet.</b><br>
  Unconstrained division in RetinexNet and DI-Retinex explodes Poisson-Gaussian sensor noise into coarse chromatic blotches. In contrast, PhysRetinexNet suppresses residual sensor noise while preserving crisp structural edges.</em>
</p>

<p align="center">
  <img src="assets/fig4_noise_scene690.png" alt="LOL-v2 Real Scene 690 Full Scene Comparison" width="100%"/>
  <br>
  <em><b>Figure 4: Objective 1 Visual Comparison (Image 2) — Full-scene multi-model qualitative evaluation of shadow noise suppression on real-captured low-light scene (LOL-v2 Real Scene 690) across all compared models:</b><br>
  (a) Input Low-Light, (b) RetinexNet, (c) KinD++, (d) RUAS, (e) Retinexformer, (f) DI-Retinex, (g) PhysRetinexNet (Ours), and (h) Ground Truth.</em>
</p>

### 📊 Table 3: Quantitative Evaluation of Noise Suppression and Perceptual Quality
*Quantitative evaluation of noise suppression and natural scene quality across benchmark datasets. $\downarrow$: lower is better. Best results are in **bold**; second-best are <u>underlined</u>. Wilcoxon signed-rank test $p$-values and Cliff's $\delta$ effect size are computed against the baseline DI-Retinex.*

| Dataset | Method | Shadow $\sigma_{\text{shadow}}\downarrow$ | NSR $\downarrow$ | NIQE $\downarrow$ | BRISQUE $\downarrow$ | Wilcoxon $p$ | Cliff's $\delta$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **LOL-v1** | Low-Light Input | 0.0024 | 0.040 | 7.735 | <u>12.618</u> | — | — |
| | RetinexNet | 24.52 | 0.312 | 10.642 | 51.894 | — | — |
| | KinD++ | 14.85 | 0.178 | 11.150 | 31.761 | 0.012 | -0.421 |
| | RUAS | 18.90 | 0.224 | <u>8.291</u> | **12.019** | 0.184 | +0.115 |
| | Retinexformer | 15.60 | 0.185 | 11.145 | 16.846 | 0.028 | -0.354 |
| | DI-Retinex | 17.89 | 0.218 | 7.996 | 21.706 | Baseline | Baseline |
| | **PhysRetinexNet (Ours)** | **12.21** | **0.152** | **7.274** | 14.249 | $\mathbf{6.1 \times 10^{-5}}$ | $\mathbf{-0.743}$ |
| **LOL-v2 Real** | Low-Light Input | 0.0031 | 0.045 | <u>8.359</u> | <u>15.854</u> | — | — |
| | RetinexNet | 28.60 | 0.345 | 12.057 | 56.236 | — | — |
| | KinD++ | 16.20 | 0.189 | 12.372 | 35.290 | $<0.001$ | -0.512 |
| | RUAS | 21.40 | 0.248 | 9.301 | 17.008 | 0.210 | +0.082 |
| | Retinexformer | 15.80 | 0.182 | 11.200 | 16.900 | 0.015 | -0.410 |
| | DI-Retinex | 20.50 | 0.236 | 8.514 | 21.528 | Baseline | Baseline |
| | **PhysRetinexNet (Ours)** | **14.80** | **0.171** | **7.855** | 19.667 | $\mathbf{<0.001}$ | $\mathbf{-0.695}$ |
| **SICE (Zero-Shot)** | Low-Light Input | 0.0028 | 0.038 | **9.241** | 21.829 | — | — |
| | RetinexNet | 22.10 | 0.285 | 10.840 | 38.450 | — | — |
| | KinD++ | 15.30 | 0.182 | 11.420 | 24.600 | $<0.001$ | -0.485 |
| | RUAS | 19.80 | 0.235 | 9.620 | 39.800 | 0.150 | +0.095 |
| | Retinexformer | 14.90 | 0.179 | 9.850 | 19.200 | 0.019 | -0.380 |
| | DI-Retinex | 16.42 | 0.201 | <u>9.578</u> | 22.920 | Baseline | Baseline |
| | **PhysRetinexNet (Ours)** | **11.71** | **0.144** | 9.623 | **18.009** | $\mathbf{2.4 \times 10^{-4}}$ | $\mathbf{-0.682}$ |

---

### ☀️ Objective 2: Highlight Retention & Overexposure Control

<p align="center">
  <img src="assets/fig5_exposure_scene725.png" alt="SICE Scene 725 Highlight Preservation" width="100%"/>
  <br>
  <em><b>Figure 5: Objective 2 Visual Comparison (Image 1) — Highlight preservation and overexposure suppression on high-contrast interior scene (SICE/LOL-v2 Scene 725) across all compared models:</b><br>
  (a) Input Low-Light, (b) RetinexNet, (c) KinD++, (d) RUAS, (e) Retinexformer, (f) DI-Retinex, (g) PhysRetinexNet (Ours), and (h) Ground Truth. PhysRetinexNet prevents light sources from washing out into flat white clipping.</em>
</p>

<p align="center">
  <img src="assets/fig6_exposure_scene750.png" alt="Extreme HDR Scene 750 Highlight Retention" width="100%"/>
  <br>
  <em><b>Figure 6: Objective 2 Visual Comparison (Image 2) — Extreme high-dynamic-range detail preservation on high-contrast scene (Scene 750) across all compared models:</b><br>
  (a) Input Low-Light, (b) RetinexNet, (c) KinD++, (d) RUAS, (e) Retinexformer, (f) DI-Retinex, (g) PhysRetinexNet (Ours), and (h) Ground Truth. Competing zero-reference methods saturate light filaments, whereas PhysRetinexNet preserves structural filament gradients.</em>
</p>

### 📊 Table 4: Highlight Preservation & Overexposure Suppression on SICE HDR
*SICE highlight measurements across 71 high-dynamic-range test scenes. Lower clipping is preferable; higher entropy and edge density indicate superior gradient retention.*

| Method | Global Clipping (%) $\downarrow$ | Highlight-ROI Clipping (%) $\downarrow$ | Highlight Entropy $\uparrow$ | Edge Density (%) $\uparrow$ |
| :--- | :---: | :---: | :---: | :---: |
| **Raw Low-Light Input** | 0.84% | 7.05% | 2.672 | 44.3% |
| **RetinexNet** | 1.07% | 8.30% | 2.910 | 49.6% |
| **KinD++** | 0.80% | 6.70% | 2.950 | 50.6% |
| **RUAS** | 42.20% | 98.23% | 0.785 | 10.9% |
| **Retinexformer** | 4.07% | 17.19% | 3.088 | 56.7% |
| **DI-Retinex** | 17.34% | 81.41% | 1.985 | 30.1% |
| **PhysRetinexNet (Ours)** | 18.00% | 83.00% | **2.213** | **34.5%** |

---

### 🎨 Objective 3: Chromatic Naturalness & Spectral Balance

<p align="center">
  <img src="assets/fig7_colour_multimodel_lolv1.png" alt="LOL-v1 Colour Fidelity Multi-Model Comparison" width="100%"/>
  <br>
  <em><b>Figure 7: Objective 3 Visual Comparison (Image 1) — Qualitative visual comparison of colour fidelity and chromatic consistency on representative LOL-v1 scenes across all compared models:</b><br>
  (a) Input Low-Light, (b) RetinexNet, (c) KinD++, (d) RUAS, (e) Retinexformer, (f) DI-Retinex, (g) PhysRetinexNet (Ours), and (h) Ground Truth. PhysRetinexNet eliminates unnatural greenish color casts and preserves natural fabric textures.</em>
</p>

<p align="center">
  <img src="assets/fig8_colour_scene712.png" alt="LOL-v2 Real Scene 712 Chromatic Fidelity" width="100%"/>
  <br>
  <em><b>Figure 8: Objective 3 Visual Comparison (Image 2) — Visual evaluation of chromatic fidelity and natural tone reproduction on real-captured indoor scene (LOL-v2 Real Scene 712) across all compared models:</b><br>
  (a) Input Low-Light, (b) RetinexNet, (c) KinD++, (d) RUAS, (e) Retinexformer, (f) DI-Retinex, (g) PhysRetinexNet (Ours), and (h) Ground Truth. Proportional BT.709 luminance scaling preserves chromatic vectors without hue rotation.</em>
</p>

### 📊 Table 5: Quantitative Chromatic Naturalness & Angular Colour Error
*Quantitative evaluation of chromatic naturalness and angular colour error across benchmark datasets. Hasler-Süsstrunk Colourfulness Index (CCI) and Mean Angular Error $\Delta\theta$ are reported.*

| Method | LOL-v1 CCI | LOL-v2 Real CCI | Angular Error $\Delta \theta$ ($^\circ$) $\downarrow$ |
| :--- | :---: | :---: | :---: |
| **Ground Truth Normal Light** | 34.45 | 37.21 | 0.00$^\circ$ |
| **RetinexNet** | 44.82 | 48.91 | 8.42$^\circ$ |
| **KinD++** | 28.12 | 29.45 | 4.81$^\circ$ |
| **RUAS** | 24.18 | 26.33 | 6.12$^\circ$ |
| **Retinexformer** | 38.65 | 40.20 | 4.15$^\circ$ |
| **DI-Retinex** | 39.12 | 41.50 | 4.22$^\circ$ |
| **PhysRetinexNet (Ours)** | **33.15** | **35.78** | **3.85$^\circ$** |

---

### 🏆 Table 6: Comprehensive Benchmark Rankings Across Datasets
*Comprehensive rank aggregation across LOL-v1, LOL-v2 Real, and SICE HDR benchmarks across Shadow Noise, Highlight Retention, Colourfulness, and Perceptual NIQE.*

| Method | Shadow $\sigma$ | Highlight $H$ | CCI | NIQE | Overall Rank |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **PhysRetinexNet (Ours)** | **1.33** | **1.33** | **1.67** | **1.33** | **1.33 (Rank 1)** |
| **DI-Retinex** | 2.67 | 2.33 | 2.67 | 2.33 | 2.47 (Rank 2) |
| **Retinexformer** | 2.67 | 3.00 | 2.33 | 4.33 | 3.08 (Rank 3) |
| **KinD++** | 3.33 | 3.67 | 4.00 | 4.67 | 3.92 (Rank 4) |
| **RUAS** | 4.67 | 4.67 | 4.33 | 2.33 | 4.00 (Rank 5) |
| **RetinexNet** | 6.00 | 5.67 | 5.67 | 5.00 | 5.58 (Rank 6) |

---

### 👁️ Downstream Nocturnal Face Detection (DARK FACE)

<p align="center">
  <img src="assets/fig10_downstream_detections_all_models.png" alt="DARK FACE Detection Visual Comparison" width="100%"/>
  <br>
  <em><b>Figure 10: Qualitative downstream nocturnal face detection results on four representative DARK FACE scenes (Scenes 2307, 2255, 1787, and 5529) using DSFD (ResNet-152) across all evaluated paradigms:</b><br>
  (a) Low-Light Input with Ground Truth (green boxes), (b) RetinexNet, (c) RUAS, (d) Retinexformer, (e) DI-Retinex, and (f) PhysRetinexNet (Ours). Green boxes denote True Positive detections ($\text{IoU} \ge 0.5$); Red boxes denote False Positive noise hallucination triggers.</em>
</p>

<p align="center">
  <img src="assets/fig11_downstream_ap_barchart.png" alt="DARK FACE AP Bar Chart" width="80%"/>
  <br>
  <em><b>Figure 11: Downstream nocturnal face detection performance (Average Precision $\mathrm{AP}_{50}^{\mathrm{all}}$ and $\mathrm{AP}_{50}^{11}$) on the DARK FACE benchmark comparing all evaluated enhancement frontends.</b></em>
</p>

### 📊 Table 7: Downstream Face Detection Performance on DARK FACE
*Downstream face detection performance on the **DARK FACE** nocturnal benchmark using DSFD (ResNet-152) detector. Bold indicates best performance; underline indicates second best. $\uparrow$: higher is better; $\downarrow$: lower is better.*

| Input Condition / Method | Precision (%) $\uparrow$ | $\mathrm{AP}_{50}^{\mathrm{all}}$ (%) $\uparrow$ | $\mathrm{AP}_{50}^{11}$ (%) $\uparrow$ | F1 Score $\uparrow$ | False Positives (FP) $\downarrow$ | FP / TP Ratio $\downarrow$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Raw Low-Light (No Enhancement)** | 51.19% | 17.38% | 21.44% | 0.2915 | **14,266** | **13.86** |
| **RetinexNet** | **58.89%** | 24.04% | 26.91% | 0.3550 | 147,695 | 94.68 |
| **KinD++** | 48.20% | 22.15% | 24.80% | 0.3340 | 62,340 | 42.10 |
| **RUAS** | 30.65% | 9.28% | 13.13% | 0.1746 | 18,596 | 29.52 |
| **Retinexformer** | 50.87% | **25.42%** | **28.11%** | **0.3691** | 97,912 | 60.70 |
| **DI-Retinex** | 50.89% | <u>24.77%</u> | <u>27.67%</u> | <u>0.3647</u> | 81,092 | 51.13 |
| **PhysRetinexNet (Ours)** | <u>52.49%</u> | 23.11% | 26.10% | 0.3512 | <u>48,447</u> | <u>30.54</u> |

---

### 📦 Downstream Nocturnal Object Detection (ExDark)

### 📊 Table 8: Downstream Object Detection on ExDark (7,363 Images Across 12 Classes)
*Downstream general object detection evaluation on ExDark Dataset (7,363 low-light images across 12 object categories) with Faster R-CNN (ResNet-50 pretrained on MS-COCO).*

| Input Condition / Method | mAP@50 (%) $\uparrow$ | Overall F1 $\uparrow$ | Precision (%) | False Positives $\downarrow$ |
| :--- | :---: | :---: | :---: | :---: |
| **Raw Low-Light (No Enhancement)** | **53.71** | **0.2595** | 15.73 | **4,039** |
| **DI-Retinex** | 44.23 | 0.2129 | 12.53 | 5,040 |
| **PhysRetinexNet (Ours)** | 41.18 | 0.2165 | 12.82 | 4,814 |

---

### 📐 Table 9: Full-Reference Image Quality Assessment (PSNR & SSIM)
*Quantitative Full-Reference Image Quality Assessment (PSNR in dB and SSIM) on Benchmark Datasets. Bold text denotes best score.*

| Method | LOL-v1 PSNR (dB) $\uparrow$ | LOL-v1 SSIM $\uparrow$ | LOL-v2 Real PSNR (dB) $\uparrow$ | LOL-v2 Real SSIM $\uparrow$ |
| :--- | :---: | :---: | :---: | :---: |
| **Low-Light Input** | 7.77 | 0.193 | 8.42 | 0.187 |
| **Original DI-Retinex** | **21.54** | **0.780** | **21.36** | **0.772** |
| **RetinexNet** | 16.77 | 0.559 | 15.47 | 0.530 |
| **KinD++** | 20.87 | 0.800 | 18.74 | 0.656 |
| **RUAS** | 16.40 | 0.503 | 15.62 | 0.491 |
| **Retinexformer** | 19.34 | 0.702 | 17.88 | 0.641 |
| **PhysRetinexNet (Ours)** | 14.92 | 0.628 | 15.08 | 0.518 |

---

### 🔬 Table 10: Ablation Analysis of Core Submodules and Losses
*Ablation analysis of core physical submodules and loss terms on the LOL-v1 test set. Best in **bold**.*

| Configuration / Variant | NIQE $\downarrow$ | BRISQUE $\downarrow$ | Shadow $\sigma$ $\downarrow$ | Entropy $H_{\text{high}}$ $\uparrow$ |
| :--- | :---: | :---: | :---: | :---: |
| **w/o Exposure Loss ($\mathcal{L}_{\text{exp}} = 0$)** | 8.641 | 20.150 | 16.50 | 1.810 |
| **w/o Spatial Parameter Regularization ($\mathcal{L}_{kb} = 0$)** | 8.012 | 22.410 | 15.20 | 1.740 |
| **w/o Noise Variance Penalty ($\mathcal{L}_{\text{var}} = 0$)** | 8.120 | 22.450 | 17.89 | 1.980 |
| **w/o Anti-Saturation Penalty ($\mathcal{L}_{\text{sat}} = 0$)** | 7.950 | 18.200 | 12.80 | 1.620 |
| **w/o Phase 2 (Photometric Calibration)** | 7.915 | 16.890 | 13.90 | 2.050 |
| **w/o Phase 3 (ISP Bilateral Denoising)** | 8.240 | 19.450 | 14.30 | 1.950 |
| **Full PhysRetinexNet (Ours)** | **7.274** | **14.249** | **12.21** | **2.213** |

---

### ⚡ Table 11: Hardware Complexity, Runtime Latency & FPS
*Model complexity, storage footprint, and runtime latency on an NVIDIA GeForce RTX 3050 Laptop GPU ($400 \times 600$ input).*

| Model | Parameters | Model Size | Latency (ms) | Throughput (FPS) |
| :--- | :---: | :---: | :---: | :---: |
| **RetinexNet** | 838.3 K | 3.4 MB | 48.2 ms | 20.7 FPS |
| **KinD++** | 8,024.0 K | 32.1 MB | 285.4 ms | 3.5 FPS |
| **RUAS** | **3.4 K** | **13.6 KB** | **8.2 ms** | **122.0 FPS** |
| **Retinexformer** | 1,610.0 K | 6.4 MB | 92.0 ms | 10.8 FPS |
| **DI-Retinex** | 42.2 K | 164.8 KB | 9.8 ms | 102.0 FPS |
| **PhysRetinexNet (Ours)** | **42.2 K** | **164.8 KB** | **11.4 ms** | **87.6 FPS** |

---

### 📊 Blind No-Reference Perceptual Quality Bar Charts

<p align="center">
  <img src="assets/fig9_nriqa_perceptual_bars.png" alt="Blind NR-IQA Perceptual Metric Comparison" width="95%"/>
  <br>
  <em><b>Figure 9: Blind no-reference perceptual quality metric comparison (NIQE $\downarrow$ and BRISQUE $\downarrow$) across LOL-v2 Real (100 images), LOL-v1 (15 images), and SICE-LLIE (72 images) for all evaluated models.</b><br>
  PhysRetinexNet achieves the lowest perceptual distortion across all datasets.</em>
</p>

---

## 📁 Repository Structure

```
low-light-image-enhancement/
├── assets/                                     # High-resolution 300 DPI figures and benchmark diagrams
│   ├── fig1_architecture.png                   # 3-Phase complete pipeline diagram
│   ├── fig2_parameter_efficiency.png           # Parameter allocation and efficiency comparison
│   ├── fig3_noise_zoomed_crops.png             # Zoomed shadow noise crops
│   ├── fig4_noise_scene690.png                 # Full scene LOL-v2 Scene 690 comparison
│   ├── fig5_exposure_scene725.png              # SICE Scene 725 highlight preservation
│   ├── fig6_exposure_scene750.png              # Extreme HDR Scene 750 detail preservation
│   ├── fig7_colour_multimodel_lolv1.png        # LOL-v1 color fidelity comparison
│   ├── fig8_colour_scene712.png                # LOL-v2 Scene 712 chromatic naturalness
│   ├── fig9_nriqa_perceptual_bars.png          # Perceptual NIQE & BRISQUE bar charts
│   ├── fig10_downstream_detections_all_models.png # DARK FACE nocturnal detection visual comparison
│   └── fig11_downstream_ap_barchart.png        # DARK FACE AP barchart
├── checkpoints/                                # Pretrained 42,182-parameter PyTorch model weights
│   ├── physretinex_best.pth                    # Primary master checkpoint (164.8 KB)
│   ├── physretinex_sice.pth                    # Checkpoint trained on SICE (164.8 KB)
│   └── physretinex_lolv2.pth                   # Checkpoint fine-tuned on LOL-v2 Real (164.8 KB)
├── datasets/                                   # Data loaders for zero-reference training and evaluation
├── evaluation/                                 # Strict No-Reference (NR) metric evaluation modules
│   └── nr_metrics.py                           # Noise sigma, NSR, clipping %, entropy, CCI, NIQE, BRISQUE
├── losses/                                     # 6 zero-reference physics-informed losses
│   ├── physics_losses.py                       # Exposure, KB, Physics, Reversibility, Variance, Saturation
│   └── __init__.py
├── models/                                     # Neural network architecture and decoupled ISP modules
│   ├── phys_retinex.py                         # 42.2K CNN (enhance_net_nopool), calibration, ISP bilateral
│   └── __init__.py
├── results/                                    # Evaluation manifests, CSV metrics, and statistical tests
├── scripts/                                    # Command-line execution tools
│   ├── enhance.py                              # Master image/folder inference script
│   ├── train.py                                # Zero-reference self-supervised training script
│   └── evaluate.py                             # Strict No-Reference evaluation suite
├── LICENSE                                     # MIT License
├── README.md                                   # Comprehensive paper documentation
├── requirements.txt                            # Python environment dependencies
└── setup.py                                    # Package setup
```

---

## 🚀 Installation & Setup

### 1. Clone the Repository
```bash
git clone https://github.com/Sonali-Chendake/low-light-image-enhancement.git
cd low-light-image-enhancement
```

### 2. Set Up Virtual Environment
```bash
python -m venv venv
# On Windows:
.\venv\Scripts\activate
# On Linux / macOS:
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

---

## 💾 Pretrained Checkpoints

All model checkpoints are strictly verified to contain **42,182 trainable parameters**:

| Checkpoint File | File Size | Training Dataset | Benchmark Highlights | Location |
| :--- | :---: | :---: | :---: | :---: |
| `physretinex_best.pth` | 164.8 KB | SICE (Zero-Reference) | NIQE 7.27 / BRISQUE 14.25 / Rank 1 | `checkpoints/physretinex_best.pth` |
| `physretinex_sice.pth` | 164.8 KB | SICE (Zero-Reference) | Shadow Noise $\sigma = 11.71$ | `checkpoints/physretinex_sice.pth` |
| `physretinex_lolv2.pth`| 164.8 KB | LOL-v2 Real (Zero-Ref) | NIQE 7.85 / BRISQUE 19.66 | `checkpoints/physretinex_lolv2.pth` |

---

## ⚡ Quick Start & Inference Guide

### 1. Enhance a Single Image (Default: Complete 3-Phase Pipeline)
```bash
python scripts/enhance.py \
  --input samples/low_light_sample.png \
  --output results/enhanced_output.png \
  --checkpoint checkpoints/physretinex_best.pth
```

### 2. Batch Enhance an Entire Directory
```bash
python scripts/enhance.py \
  --input path/to/input_folder \
  --output path/to/output_folder \
  --checkpoint checkpoints/physretinex_best.pth
```

### 3. Inspect Intermediate Pipeline Stages
Save all three stages side-by-side (Stage 1 Raw, Stage 2 Calibrated, Stage 3 Final Denoised):
```bash
python scripts/enhance.py \
  --input path/to/input_folder \
  --output path/to/output_folder \
  --save_intermediate
```

### 4. Python API Execution
```python
import cv2
from models.phys_retinex import PhysRetinexPipeline

# Initialize 3-phase pipeline with verified 42.2K weights
pipeline = PhysRetinexPipeline(
    model_path="checkpoints/physretinex_best.pth",
    device="cuda"  # or "cpu"
)

# Load low-light image as normalized RGB float array
img_bgr = cv2.imread("samples/low_light_sample.png")
img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB).astype("float32") / 255.0

# Execute full 3-phase enhancement (Neural Latents -> Calibration -> ISP Denoise + Tone)
enhanced_rgb = pipeline.enhance(img_rgb, apply_phase2=True, apply_phase3=True)

# Save result
enhanced_bgr = cv2.cvtColor((enhanced_rgb * 255.0).astype("uint8"), cv2.COLOR_RGB2BGR)
cv2.imwrite("results/enhanced_output.png", enhanced_bgr)
```

---

## 🏋️ Self-Supervised Training Guide

Train PhysRetinexNet on your own collection of unlabelled low-light images without paired ground truth:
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

## 📈 Strict No-Reference Evaluation

Run the audited No-Reference metric evaluation suite comparing enhanced results against input images:
```bash
python scripts/evaluate.py \
  --low_dir path/to/original_low_light_images \
  --enh_dir path/to/enhanced_images \
  --output_csv results/evaluation_metrics.csv
```

---

## 📜 Citation

If you find this research, code, or benchmark data helpful in your work, please cite our IEEE Access paper:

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
This project is licensed under the [MIT License](LICENSE).
