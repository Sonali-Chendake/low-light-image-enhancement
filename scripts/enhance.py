"""
enhance.py - Master Inference Script for PhysRetinexNet (IEEE Access 2026)

Enhances low-light images using the 3-Phase Physics-Informed Reversible Retinex Framework:
  - Phase 1: Zero-Reference Neural Latent Parameter Estimation (42,182 parameters)
  - Phase 2: Decoupled Adaptive Photometric Calibration (daylight prior target ~0.38)
  - Phase 3: Decoupled Edge-Preserving Denoising (bilateral filter) + Tone Mapping (gamma 0.88)

Usage:
  # Single image (Full Phase 3 Pipeline by default)
  python scripts/enhance.py --input path/to/low.png --output path/to/enhanced.png

  # Batch processing an entire folder
  python scripts/enhance.py --input path/to/input_dir --output path/to/output_dir

  # Save all intermediate stages (Stage 1 Raw, Stage 2 Calibrated, Stage 3 Final)
  python scripts/enhance.py --input path/to/input_dir --output path/to/output_dir --save_intermediate
"""

import os
import sys
import argparse
from pathlib import Path
import numpy as np
import cv2
from PIL import Image
import torch

# Ensure repository root is on sys.path
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from models.phys_retinex import (
    PhysRetinexNet,
    brightness_contrast,
    adaptive_photometric_calibration,
    isp_denoising_tone_mapping
)


def load_model(checkpoint_path, device):
    """Initializes the 42,182 parameter PhysRetinexNet and loads weights."""
    model = PhysRetinexNet().to(device)
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    ckpt_p = Path(checkpoint_path)
    if not ckpt_p.is_absolute():
        ckpt_p = REPO_ROOT / ckpt_p

    if ckpt_p.exists():
        state_dict = torch.load(ckpt_p, map_location=device)
        if "model_state_dict" in state_dict:
            state_dict = state_dict["model_state_dict"]
        elif "state_dict" in state_dict:
            state_dict = state_dict["state_dict"]
        model.load_state_dict(state_dict)
        print(f"[Model] Loaded weights from {ckpt_p.name} ({total_params:,} parameters)")
    else:
        print(f"[Warning] Checkpoint not found at {ckpt_p}. Running with default initialized weights.")

    model.eval()
    return model


def process_image(model, img_bgr, device, stage=3, save_intermediate=False):
    """
    Executes the 3-Phase PhysRetinexNet pipeline on a single BGR image.
    
    Returns:
        dict: {'stage1_raw': ..., 'stage2_calibrated': ..., 'stage3_final': ...}
    """
    # RGB conversion and normalization
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    tensor = torch.from_numpy(img_rgb).permute(2, 0, 1).unsqueeze(0).to(device)

    # Phase 1: Forward neural inference
    with torch.no_grad():
        c, b = model(tensor)
        raw_enh, k = brightness_contrast(tensor, c, b)

    raw_np = raw_enh.squeeze(0).permute(1, 2, 0).cpu().numpy()
    raw_np = np.clip(raw_np, 0.0, 1.0)
    raw_u8 = (raw_np * 255.0).astype(np.uint8)
    raw_bgr = cv2.cvtColor(raw_u8, cv2.COLOR_RGB2BGR)

    if stage == 1 and not save_intermediate:
        return {"final": raw_bgr, "stage1": raw_bgr}

    # Phase 2: Decoupled Adaptive Photometric Calibration
    cal_np, gain = adaptive_photometric_calibration(raw_np, target_lum=0.3800, alpha=0.65)
    cal_u8 = (cal_np * 255.0).astype(np.uint8)
    cal_bgr = cv2.cvtColor(cal_u8, cv2.COLOR_RGB2BGR)

    if stage == 2 and not save_intermediate:
        return {"final": cal_bgr, "stage1": raw_bgr, "stage2": cal_bgr}

    # Phase 3: Decoupled Edge-Preserving Denoising & Perceptual Tone Mapping
    final_np = isp_denoising_tone_mapping(cal_np, gamma=0.88, d=9, sigma_color=40, sigma_space=9)
    final_u8 = (final_np * 255.0).astype(np.uint8)
    final_bgr = cv2.cvtColor(final_u8, cv2.COLOR_RGB2BGR)

    return {
        "final": final_bgr,
        "stage1": raw_bgr,
        "stage2": cal_bgr,
        "stage3": final_bgr
    }


def main():
    parser = argparse.ArgumentParser(description="PhysRetinexNet Low-Light Image Inference")
    parser.add_argument("--input", type=str, required=True, help="Path to input image or directory")
    parser.add_argument("--output", type=str, required=True, help="Path to output image or directory")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/physretinex_best.pth", help="Path to model weights")
    parser.add_argument("--stage", type=int, choices=[1, 2, 3], default=3, help="Pipeline stage to output (1=Raw, 2=Calibrated, 3=Final Denoised+Toned)")
    parser.add_argument("--save_intermediate", action="store_true", help="Save intermediate images for all 3 stages")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu", help="Device (cuda or cpu)")
    args = parser.parse_args()

    device = torch.device(args.device)
    print(f"[Device] Using {device}")

    model = load_model(args.checkpoint, device)

    in_path = Path(args.input)
    out_path = Path(args.output)

    if in_path.is_file():
        img = cv2.imread(str(in_path))
        if img is None:
            raise ValueError(f"Failed to load image from {in_path}")

        res = process_image(model, img, device, stage=args.stage, save_intermediate=args.save_intermediate)

        out_path.parent.mkdir(parents=True, exist_ok=True)
        if args.save_intermediate:
            stem = out_path.stem
            ext = out_path.suffix
            cv2.imwrite(str(out_path.parent / f"{stem}_stage1_raw{ext}"), res["stage1"])
            cv2.imwrite(str(out_path.parent / f"{stem}_stage2_calibrated{ext}"), res["stage2"])
            cv2.imwrite(str(out_path.parent / f"{stem}_stage3_final{ext}"), res["stage3"])
            print(f"[Saved] All 3 stages saved to: {out_path.parent}")
        else:
            cv2.imwrite(str(out_path), res["final"])
            print(f"[Saved] Enhanced image saved to: {out_path}")

    elif in_path.is_dir():
        out_path.mkdir(parents=True, exist_ok=True)
        valid_exts = {".png", ".jpg", ".jpeg", ".bmp"}
        files = sorted([f for f in in_path.glob("*.*") if f.suffix.lower() in valid_exts])
        if not files:
            print(f"[Warning] No image files found in {in_path}")
            return

        print(f"[Processing] Enhancing {len(files)} images from {in_path} (Output Stage: {args.stage})...")

        if args.save_intermediate:
            s1_dir = out_path / "stage1_raw"
            s2_dir = out_path / "stage2_calibrated"
            s3_dir = out_path / "stage3_final"
            for d in [s1_dir, s2_dir, s3_dir]:
                d.mkdir(parents=True, exist_ok=True)

        for idx, f in enumerate(files, 1):
            img = cv2.imread(str(f))
            if img is None:
                continue
            res = process_image(model, img, device, stage=args.stage, save_intermediate=args.save_intermediate)

            if args.save_intermediate:
                cv2.imwrite(str(s1_dir / f.name), res["stage1"])
                cv2.imwrite(str(s2_dir / f.name), res["stage2"])
                cv2.imwrite(str(s3_dir / f.name), res["stage3"])
            else:
                cv2.imwrite(str(out_path / f.name), res["final"])

            if idx % 10 == 0 or idx == len(files):
                print(f"[{idx:03d}/{len(files):03d}] Enhanced {f.name}")

        print(f"[Complete] Enhanced images saved to: {out_path}")
    else:
        raise FileNotFoundError(f"Path does not exist: {in_path}")


if __name__ == "__main__":
    main()
