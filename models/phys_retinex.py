"""
PhysRetinexNet: A Physics-Informed Reversible Retinex Framework for Low-Light Image Enhancement
IEEE Access 2026 Formulation

Core Architecture:
  - 3-Layer Fully Convolutional Network without pooling (`enhance_net_nopool` / `PhysRetinexNet`)
  - Total Trainable Parameters: Exactly 42,182
  - Zero-Reference Self-Supervised Physics Latent Parameter Estimation (Phase 1)
  - Decoupled Adaptive Photometric Calibration (Phase 2)
  - Decoupled ISP Bilateral Denoising and Perceptual Tone Mapping (Phase 3)
"""

import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F


class enhance_net_nopool(nn.Module):
    """
    3-Layer Lightweight Fully Convolutional Neural Network.
    
    Total Trainable Parameters: 42,182
      - Layer 1: Conv2d(3, 64, kernel_size=3, padding=1) + ReLU  [1,792 params]
      - Layer 2: Conv2d(64, 64, kernel_size=3, padding=1) + ReLU [36,928 params]
      - Layer 3: Conv2d(64, 6, kernel_size=3, padding=1)          [3,462 params]
      
    Parameter Partition:
      - Channels 0..2: tanh(c) in (-1, 1) -> Spatial contrast regulation map c(p)
      - Channels 3..5: sigmoid(b) in (0, 1) -> Spatial baseline illumination map b(p)
    """
    def __init__(self, in_channels=3, hidden_dim=64, out_channels=6):
        super(enhance_net_nopool, self).__init__()
        self.e_conv1 = nn.Conv2d(in_channels, hidden_dim, kernel_size=3, stride=1, padding=1, bias=True)
        self.e_conv2 = nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, stride=1, padding=1, bias=True)
        self.e_conv3 = nn.Conv2d(hidden_dim, out_channels, kernel_size=3, stride=1, padding=1, bias=True)

    def forward(self, x):
        """
        Forward pass predicting spatial contrast regulation c and baseline illumination b.
        Args:
            x: Input low-light tensor [B, 3, H, W] in range [0, 1]
        Returns:
            c: Contrast regulation tensor [B, 3, H, W] in (-1, 1)
            b: Baseline illumination tensor [B, 3, H, W] in (0, 1)
        """
        x1 = F.relu(self.e_conv1(x))
        x2 = F.relu(self.e_conv2(x1))
        x3 = self.e_conv3(x2)

        c = torch.tanh(x3[:, :3, :, :])
        b = torch.sigmoid(x3[:, 3:, :, :])
        return c, b


# Alias for clean API naming convention
PhysRetinexNet = enhance_net_nopool


def compute_contrast_slope(c):
    """
    Nonlinear angular projection mapping parameter c to transfer slope k:
        theta(c) = (45.0 - 44.8 * c) / 180.0 * pi
        k = tan(theta(c))
    """
    theta = (45.0 - 44.8 * c) / 180.0 * np.pi
    return torch.tan(theta)


def brightness_contrast(x, c, b):
    """
    Physical Affine Transfer Mapping (Phase 1 Raw Enhancement):
        k = tan((45.0 - 44.8 * c) / 180.0 * pi)
        y = k * (x + 0.5 * (b - 1.0)) + 0.5 * (b + 1.0)
        y = clamp(y, 0.0, 1.0)
    
    Args:
        x: Input image tensor [B, 3, H, W]
        c: Contrast parameter tensor [B, 3, H, W]
        b: Illumination parameter tensor [B, 3, H, W]
    Returns:
        y: Enhanced raw image tensor [B, 3, H, W]
        k: Dynamic contrast slope tensor [B, 3, H, W]
    """
    k = compute_contrast_slope(c)
    mean_val = 0.5
    y = k * (x + mean_val * (b - 1.0)) + mean_val * (b + 1.0)
    y = torch.clamp(y, 0.0, 1.0)
    return y, k


def reverse_degradation(y, b, k, eps=1e-6):
    """
    Exact Analytical Inverse Degradation Mapping:
        x_hat = (y - 0.5 * (b + 1.0)) / (k + eps) - 0.5 * (b - 1.0)
        x_hat = clamp(x_hat, 0.0, 1.0)
    """
    mean_val = 0.5
    x_hat = (y - mean_val * (b + 1.0)) / (k + eps) - mean_val * (b - 1.0)
    return torch.clamp(x_hat, 0.0, 1.0)


def compute_luminance(img_rgb_float):
    """
    Standard ITU-R BT.709 photometric luminance:
        Y = 0.2126 * R + 0.7152 * G + 0.0722 * B
    """
    if isinstance(img_rgb_float, torch.Tensor):
        return 0.2126 * img_rgb_float[:, 0:1] + 0.7152 * img_rgb_float[:, 1:2] + 0.0722 * img_rgb_float[:, 2:3]
    return 0.2126 * img_rgb_float[:, :, 0] + 0.7152 * img_rgb_float[:, :, 1] + 0.0722 * img_rgb_float[:, :, 2]


def adaptive_photometric_calibration(img_rgb_float, target_lum=0.3800, alpha=0.65, min_gain=0.85, max_gain=1.75):
    """
    Phase 2: Adaptive Photometric Calibration.
    Aligns global scene luminance to canonical natural daylight prior (~0.3800)
    without altering network weights.
    
    Args:
        img_rgb_float: Normalized float image in [0, 1], RGB order (NumPy HxWxC or Tensor Bx3xHxW)
        target_lum: Canonical reference daylight luminance (default: 0.3800)
        alpha: Power-law dampening exponent (default: 0.65)
        min_gain: Minimum permissible gain clamp (default: 0.85)
        max_gain: Maximum permissible gain clamp (default: 1.75)
    Returns:
        calibrated_img: Photometrically calibrated image
        gain: Applied gain scalar
    """
    if isinstance(img_rgb_float, torch.Tensor):
        lum = compute_luminance(img_rgb_float)
        mu = lum.mean()
        ratio = target_lum / (mu + 1e-6)
        gain = torch.clamp(ratio ** alpha, min_gain, max_gain)
        calibrated = torch.clamp(img_rgb_float * gain, 0.0, 1.0)
        return calibrated, float(gain.item())
    else:
        lum = compute_luminance(img_rgb_float)
        mu = float(np.mean(lum))
        ratio = target_lum / (mu + 1e-6)
        gain = float(np.clip(ratio ** alpha, min_gain, max_gain))
        calibrated = np.clip(img_rgb_float * gain, 0.0, 1.0)
        return calibrated, gain


def isp_denoising_tone_mapping(img_rgb_float, gamma=0.88, d=9, sigma_color=40, sigma_space=9):
    """
    Phase 3: Decoupled Edge-Preserving Denoising & Perceptual Tone Mapping.
    Applies bilateral spatial filtering to suppress dark-region sensor noise,
    followed by gamma tone reproduction (gamma = 0.88) to enrich midtone contrast.
    
    Args:
        img_rgb_float: NumPy float array [H, W, 3] in range [0, 1], RGB order.
        gamma: Perceptual tone reproduction exponent (default: 0.88).
        d: Bilateral filter pixel neighbourhood diameter (default: 9).
        sigma_color: Filter sigma in the color intensity space (default: 40).
        sigma_space: Filter sigma in the coordinate space (default: 9).
    Returns:
        final_rgb_float: Final enhanced image [H, W, 3] in [0, 1].
    """
    img_u8 = (np.clip(img_rgb_float, 0.0, 1.0) * 255.0).astype(np.uint8)
    img_bgr = cv2.cvtColor(img_u8, cv2.COLOR_RGB2BGR)

    # Edge-preserving bilateral filter
    denoised_bgr = cv2.bilateralFilter(img_bgr, d=d, sigmaColor=sigma_color, sigmaSpace=sigma_space)
    denoised_rgb = cv2.cvtColor(denoised_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

    # Perceptual gamma tone mapping
    final_rgb = np.clip(np.power(denoised_rgb, gamma), 0.0, 1.0)
    return final_rgb


class PhysRetinexPipeline:
    """
    End-to-End 3-Phase Physics-Informed Reversible Retinex Enhancement Pipeline.
    Encapsulates Phase 1 (Neural Latents), Phase 2 (Calibration), and Phase 3 (ISP).
    """
    def __init__(self, model_path=None, device="cuda" if torch.cuda.is_available() else "cpu"):
        self.device = torch.device(device)
        self.model = PhysRetinexNet().to(self.device)
        if model_path is not None:
            state_dict = torch.load(model_path, map_location=self.device)
            if "model_state_dict" in state_dict:
                state_dict = state_dict["model_state_dict"]
            self.model.load_state_dict(state_dict)
            print(f"[PhysRetinexPipeline] Loaded weights from {model_path} (42,182 params)")
        self.model.eval()

    def enhance(self, img_rgb_float, apply_phase2=True, apply_phase3=True):
        """
        Enhance a single image [H, W, 3] in [0, 1].
        """
        tensor = torch.from_numpy(img_rgb_float).permute(2, 0, 1).unsqueeze(0).float().to(self.device)
        with torch.no_grad():
            c, b = self.model(tensor)
            raw_enh, k = brightness_contrast(tensor, c, b)
        
        raw_np = raw_enh.squeeze(0).permute(1, 2, 0).cpu().numpy()
        
        if not apply_phase2:
            return raw_np

        cal_np, gain = adaptive_photometric_calibration(raw_np)

        if not apply_phase3:
            return cal_np

        final_np = isp_denoising_tone_mapping(cal_np)
        return final_np
