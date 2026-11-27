"""
train.py - Self-Supervised Training Script for PhysRetinexNet (IEEE Access 2026)

Trains the 42,182 parameter PhysRetinexNet architecture under the Zero-Reference
Self-Supervised paradigm using the 6 physics-informed loss suite:
  1. L_exp:  Exposure Loss with calibrated dynamic target (weight 1.0)
  2. L_kb:   Parameter Smoothness / Variance Loss (weight 1.0)
  3. L_phys: Retinex Reflectance Invariance Loss (weight 0.10)
  4. L_rev:  Closed-Loop Physical Reversibility Loss (weight 0.20)
  5. L_var:  Unidirectional Dark-Region Variance Suppression Loss (weight 0.01)
  6. L_sat:  Anti-Saturation Highlight Loss (weight 0.10)

No paired normal-light ground truth is required.

Usage:
  python scripts/train.py --train_dir path/to/low_light_images --epochs 100 --batch_size 4 --lr 1e-3
"""

import os
import sys
import time
import argparse
import random
from pathlib import Path
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset

# Ensure repo root is on sys.path
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from models.phys_retinex import PhysRetinexNet, brightness_contrast
from losses.physics_losses import PhysRetinexLoss


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


class ZeroReferenceDataset(Dataset):
    """
    Zero-Reference Low-Light Training Dataset.
    Loads raw low-light images without paired ground truth.
    Supports random horizontal/vertical flipping and random patch cropping.
    """
    def __init__(self, train_dir, img_size=(512, 512), cache_in_ram=False):
        self.train_dir = Path(train_dir)
        valid_exts = {".jpg", ".jpeg", ".png", ".bmp"}
        self.files = sorted([p for p in self.train_dir.iterdir() if p.suffix.lower() in valid_exts])
        if not self.files:
            raise FileNotFoundError(f"No valid images found in {train_dir}")
        self.img_size = img_size
        self.cache_in_ram = cache_in_ram
        self.cached_images = []

        print(f"[Dataset] Found {len(self.files)} training images in {train_dir}")
        if self.cache_in_ram:
            print(f"[Dataset] Pre-loading and caching {len(self.files)} images to RAM...")
            for p in self.files:
                with Image.open(p) as img:
                    img_rgb = img.convert("RGB").resize(self.img_size, Image.Resampling.BILINEAR)
                    arr = np.asarray(img_rgb, dtype=np.float32) / 255.0
                    tensor = torch.from_numpy(arr).permute(2, 0, 1).float()
                    self.cached_images.append(tensor)

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        if self.cache_in_ram:
            tensor = self.cached_images[idx].clone()
        else:
            with Image.open(self.files[idx]) as img:
                img_rgb = img.convert("RGB")
                if self.img_size is not None:
                    img_rgb = img_rgb.resize(self.img_size, Image.Resampling.BILINEAR)
                arr = np.asarray(img_rgb, dtype=np.float32) / 255.0
                tensor = torch.from_numpy(arr).permute(2, 0, 1).float()

        # Data augmentation
        if random.random() > 0.5:
            tensor = torch.flip(tensor, dims=[2])  # Horizontal flip
        if random.random() > 0.5:
            tensor = torch.flip(tensor, dims=[1])  # Vertical flip

        return tensor, self.files[idx].name


def train(args):
    set_seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"[Device] Using {device}")

    # Directories
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    # Dataset & Dataloader
    dataset = ZeroReferenceDataset(
        args.train_dir,
        img_size=(args.img_size, args.img_size),
        cache_in_ram=args.cache_ram
    )
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        drop_last=True
    )

    # Initialize Model (42,182 parameters)
    model = PhysRetinexNet().to(device)
    param_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[Model] PhysRetinexNet initialized with {param_count:,} trainable parameters.")

    # Multi-Objective Loss Suite
    criterion = PhysRetinexLoss(
        target_exposure=args.target_exposure,
        lambda_exp=1.0,
        lambda_kb=1.0,
        lambda_phys=0.10,
        lambda_rev=0.20,
        lambda_var=0.01,
        lambda_sat=0.10
    ).to(device)

    # Optimizer & Scheduler
    optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-5)

    print("\n" + "=" * 80)
    print(f"STARTING ZERO-REFERENCE SELF-SUPERVISED TRAINING ({args.epochs} EPOCHS)")
    print("=" * 80)

    best_loss = float("inf")
    start_time = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_loss = 0.0
        comp_sums = {
            "exp": 0.0, "kb": 0.0, "phys": 0.0, "rev": 0.0, "var": 0.0, "sat": 0.0
        }
        num_batches = 0

        for img_low, _ in dataloader:
            img_low = img_low.to(device)

            optimizer.zero_grad()
            c, b = model(img_low)
            y, k = brightness_contrast(img_low, c, b)

            loss, loss_dict = criterion(img_low, y, c, b, k)
            loss.backward()

            # Gradient clipping to ensure stable convergence
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            epoch_loss += loss.item()
            comp_sums["exp"] += loss_dict["exposure_loss"]
            comp_sums["kb"] += loss_dict["kb_loss"]
            comp_sums["phys"] += loss_dict["physics_loss"]
            comp_sums["rev"] += loss_dict["reverse_loss"]
            comp_sums["var"] += loss_dict["variance_loss"]
            comp_sums["sat"] += loss_dict["saturation_loss"]
            num_batches += 1

        scheduler.step()

        avg_loss = epoch_loss / max(num_batches, 1)
        if epoch % args.print_freq == 0 or epoch == 1:
            dur = time.time() - start_time
            print(
                f"Epoch [{epoch:03d}/{args.epochs:03d}] | "
                f"Total: {avg_loss:.4f} | "
                f"Exp: {comp_sums['exp']/num_batches:.4f} | "
                f"KB: {comp_sums['kb']/num_batches:.4f} | "
                f"Phys: {comp_sums['phys']/num_batches:.4f} | "
                f"Rev: {comp_sums['rev']/num_batches:.4f} | "
                f"Var: {comp_sums['var']/num_batches:.4f} | "
                f"Sat: {comp_sums['sat']/num_batches:.4f} | "
                f"LR: {optimizer.param_groups[0]['lr']:.6f} | "
                f"Elapsed: {dur:.1f}s"
            )

        # Save best model
        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "loss": best_loss,
                    "optimizer_state_dict": optimizer.state_dict(),
                },
                save_dir / "physretinex_best.pth"
            )

        if epoch % args.save_freq == 0 or epoch == args.epochs:
            torch.save(
                model.state_dict(),
                save_dir / f"physretinex_epoch_{epoch}.pth"
            )

    print("\n" + "=" * 80)
    print(f"TRAINING COMPLETE in {time.time() - start_time:.2f}s | Best Loss: {best_loss:.4f}")
    print(f"Best checkpoint saved to: {save_dir / 'physretinex_best.pth'}")
    print("=" * 80)


def main():
    parser = argparse.ArgumentParser(description="Zero-Reference Training for PhysRetinexNet")
    parser.add_argument("--train_dir", type=str, required=True, help="Directory of unlabelled low-light training images")
    parser.add_argument("--save_dir", type=str, default="checkpoints", help="Directory to save checkpoints")
    parser.add_argument("--epochs", type=int, default=100, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=4, help="Batch size")
    parser.add_argument("--img_size", type=int, default=512, help="Training crop / resize resolution")
    parser.add_argument("--lr", type=float, default=1e-3, help="Initial learning rate")
    parser.add_argument("--target_exposure", type=float, default=0.65, help="Calibrated target exposure constant")
    parser.add_argument("--cache_ram", action="store_true", help="Cache dataset in RAM for faster epoch transitions")
    parser.add_argument("--num_workers", type=int, default=0, help="Dataloader worker count")
    parser.add_argument("--print_freq", type=int, default=5, help="Epoch print frequency")
    parser.add_argument("--save_freq", type=int, default=25, help="Checkpoint saving frequency")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    parser.add_argument("--device", type=str, default="cuda", help="Target device")
    args = parser.parse_args()

    train(args)


if __name__ == "__main__":
    main()
