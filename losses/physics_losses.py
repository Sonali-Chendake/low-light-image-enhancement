"""
Physics-Informed Zero-Reference Loss Suite for PhysRetinexNet
IEEE Access 2026 Formulation

Zero-reference self-supervised training without paired normal-light ground truth.
Includes the 6 rigorously validated physical constraints:
  1. L_exp:  Exposure Loss with Dynamic Target Calibration (lambda = 1.0)
  2. L_kb:   Parameter Smoothness / Variance Regularization (lambda = 1.0)
  3. L_phys: Retinex Reflectance Invariance Loss (lambda = 0.10)
  4. L_rev:  Closed-Loop Physical Reversibility Loss (lambda = 0.20)
  5. L_var:  Unidirectional Dark-Region Variance Suppression Loss (lambda = 0.01)
  6. L_sat:  Anti-Saturation Highlight Suppression Loss (lambda = 0.10)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms.functional as TF


def charbonnier_loss(x, eps=1e-3):
    """Smooth Charbonnier penalty function: sqrt(x^2 + eps^2)."""
    return torch.sqrt(x ** 2 + eps ** 2)


def local_mean(x, kernel_size=9):
    """Computes spatial local mean using average pooling."""
    pad = kernel_size // 2
    return F.avg_pool2d(x, kernel_size=kernel_size, stride=1, padding=pad, count_include_pad=False)


def local_variance(x, kernel_size=9):
    """Computes spatial local variance: Var(X) = E[X^2] - (E[X])^2."""
    m_x = local_mean(x, kernel_size)
    m_x2 = local_mean(x ** 2, kernel_size)
    return F.relu(m_x2 - m_x ** 2)


class PhysRetinexLoss(nn.Module):
    """
    Complete Zero-Reference Physics-Informed Multi-Objective Loss Suite.
    Formulated strictly without requiring paired normal-light ground truth.
    """
    def __init__(
        self,
        target_exposure=0.65,
        lambda_exp=1.0,
        lambda_kb=1.0,
        lambda_phys=0.10,
        lambda_rev=0.20,
        lambda_var=0.01,
        lambda_sat=0.10,
        eps=1e-6
    ):
        super(PhysRetinexLoss, self).__init__()
        self.target_exposure = target_exposure
        self.lambda_exp = lambda_exp
        self.lambda_kb = lambda_kb
        self.lambda_phys = lambda_phys
        self.lambda_rev = lambda_rev
        self.lambda_var = lambda_var
        self.lambda_sat = lambda_sat
        self.eps = eps

    def forward(self, img_lowlight, enhanced_image, c, b, k):
        """
        Calculates the 6 physical objective losses.
        
        Args:
            img_lowlight: Input low-light tensor [B, 3, H, W]
            enhanced_image: Phase 1 raw enhanced tensor [B, 3, H, W]
            c: Contrast regulation parameter tensor [B, 3, H, W]
            b: Baseline illumination parameter tensor [B, 3, H, W]
            k: Contrast scaling slope tensor [B, 3, H, W]
            
        Returns:
            loss_total: Weighted scalar total loss
            loss_dict: Dictionary containing individual component losses
        """
        # 1. Exposure Loss with dynamic gamma-space calibration
        # Suppresses over-exposure in saturated pixels via mask
        img_gauss = TF.gaussian_blur(img_lowlight, [9, 9], [1.7, 1.7])
        ratio = self.target_exposure / (img_lowlight.detach().mean() + self.eps)
        mask = (enhanced_image < 1.0).float()
        loss_exp = (mask * torch.abs(img_gauss ** 2.2 - (1.0 / ratio) ** 2.2 * enhanced_image ** 2.2)).mean()

        # 2. Parameter Smoothness Regularization (KB Loss)
        # Prevents high-frequency spatial checkerboarding on the affine offset term
        offset_val = k * b - k + b + 1.0
        loss_kb = offset_val.var(dim=(2, 3)).mean()

        # Convert RGB to Luminance (ITU-R BT.601)
        gray_low = 0.299 * img_lowlight[:, 0:1] + 0.587 * img_lowlight[:, 1:2] + 0.114 * img_lowlight[:, 2:3]
        gray_enh = 0.299 * enhanced_image[:, 0:1] + 0.587 * enhanced_image[:, 1:2] + 0.114 * enhanced_image[:, 2:3]

        # 3. Retinex Reflectance Invariance Loss (Physics Consistency)
        # Reflectance R must remain invariant across varying illumination fields
        L_low = local_mean(gray_low, kernel_size=9)
        L_enh = local_mean(gray_enh, kernel_size=9)
        R_low = img_lowlight / (L_low + self.eps)
        R_enh = enhanced_image / (L_enh + self.eps)
        loss_phys = charbonnier_loss(R_enh - R_low, eps=1e-3).mean()

        # 4. Closed-Loop Physical Reversibility Loss
        # Enforces that re-degraded image X_hat analytically recovers input low-light image
        X_hat = (enhanced_image - 0.5 * (b + 1.0)) / (k + self.eps) - 0.5 * (b - 1.0)
        X_hat = torch.clamp(X_hat, 0.0, 1.0)
        loss_rev = charbonnier_loss(X_hat - img_lowlight, eps=1e-3).mean()

        # 5. Unidirectional Local Variance Suppression Loss
        # Penalizes artificial noise magnification in dark flat regions
        V_low = local_variance(gray_low, kernel_size=9)
        V_enh = local_variance(gray_enh, kernel_size=9)
        smooth_mask = (V_low < 0.01).float().detach()
        variance_increase = F.relu(V_enh - V_low)
        loss_var = (smooth_mask * variance_increase).mean()

        # 6. Anti-Saturation Loss
        # Prevents highlight blowout in pre-existing bright scene highlights (> 0.70)
        bright_mask = (gray_low > 0.70).float().detach()
        excess = F.relu(enhanced_image - 0.95)
        loss_sat = (bright_mask * (excess ** 2)).mean()

        # Total Weighted Multi-Objective Loss
        loss_total = (
            self.lambda_exp * loss_exp
            + self.lambda_kb * loss_kb
            + self.lambda_phys * loss_phys
            + self.lambda_rev * loss_rev
            + self.lambda_var * loss_var
            + self.lambda_sat * loss_sat
        )

        loss_dict = {
            "total_loss": float(loss_total.item()),
            "exposure_loss": float(loss_exp.item()),
            "kb_loss": float(loss_kb.item()),
            "physics_loss": float(loss_phys.item()),
            "reverse_loss": float(loss_rev.item()),
            "variance_loss": float(loss_var.item()),
            "saturation_loss": float(loss_sat.item()),
        }

        return loss_total, loss_dict
