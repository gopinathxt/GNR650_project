import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T
from pathlib import Path
from typing import Optional, Tuple
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from tqdm import tqdm
import json
from datetime import datetime

# Import model classes (assuming they are in models.py)
# from models import ViTEncoder, UNetDecoder, DenoiseNet, SRNet, build_models


class LRHRDataset(Dataset):
    """Dataset for paired LR-HR images (SR task)."""

    def __init__(
        self,
        root: Path,
        split: str = "train",
        train_ratio: float = 0.8,
        lr_size: int = 128,
        hr_size: int = 256,
        seed: int = 42,
    ):
        """
        root: Path to master_dataset
        split: 'train' or 'val'
        lr_size: LR image size (e.g., 128)
        hr_size: HR image size (e.g., 256 for 2x upscaling)
        """
        self.root = Path(root)
        self.hr_folder = self.root / "sr" / "hr"
        self.lr_folder = self.root / "sr" / "lr"
        self.hr_paths = sorted(self.hr_folder.glob("*.png"))
        self.lr_paths = sorted(self.lr_folder.glob("*.png"))

        assert len(self.hr_paths) == len(self.lr_paths), "Mismatch between HR and LR"

        # Split dataset
        np.random.seed(seed)
        total = len(self.hr_paths)
        train_count = int(total * train_ratio)
        indices = np.random.permutation(total)

        if split == "train":
            indices = indices[:train_count]
        else:
            indices = indices[train_count:]

        self.hr_paths = [self.hr_paths[i] for i in indices]
        self.lr_paths = [self.lr_paths[i] for i in indices]

        # SEPARATE transforms for LR and HR
        self.transform_lr = T.Compose([T.Resize((lr_size, lr_size)), T.ToTensor()])
        self.transform_hr = T.Compose([T.Resize((hr_size, hr_size)), T.ToTensor()])

    def __len__(self):
        return len(self.hr_paths)

    def __getitem__(self, idx):
        hr = Image.open(self.hr_paths[idx]).convert("RGB")
        lr = Image.open(self.lr_paths[idx]).convert("RGB")

        # Apply different transforms
        lr = self.transform_lr(lr)  # 128×128
        hr = self.transform_hr(hr)  # 256×256

        return lr, hr


class DenoiseDataset(Dataset):
    """Dataset for denoising task (noisy input -> clean output)."""

    def __init__(
        self,
        root: Path,
        noise_type: str = "gaussian_sigma10",
        split: str = "train",
        train_ratio: float = 0.8,
        transform=None,
        seed: int = 42,
    ):
        """
        noise_type: e.g., 'gaussian_sigma10', 'saltpepper_p0.01'
        """
        self.root = Path(root)
        self.clean_folder = self.root / "denoise" / "clean"
        self.noisy_folder = self.root / "denoise" / f"noisy_{noise_type}"

        self.clean_paths = sorted(self.clean_folder.glob("*.png"))
        self.noisy_paths = sorted(self.noisy_folder.glob("*.png"))

        assert len(self.clean_paths) == len(
            self.noisy_paths
        ), "Mismatch between clean and noisy counts"

        # Split dataset
        np.random.seed(seed)
        total = len(self.clean_paths)
        train_count = int(total * train_ratio)
        indices = np.random.permutation(total)

        if split == "train":
            indices = indices[:train_count]
        else:
            indices = indices[train_count:]

        self.clean_paths = [self.clean_paths[i] for i in indices]
        self.noisy_paths = [self.noisy_paths[i] for i in indices]
        self.transform = transform

    def __len__(self):
        return len(self.clean_paths)

    def __getitem__(self, idx):
        clean = Image.open(self.clean_paths[idx]).convert("RGB")
        noisy = Image.open(self.noisy_paths[idx]).convert("RGB")

        if self.transform:
            clean = self.transform(clean)
            noisy = self.transform(noisy)
        else:
            clean = T.ToTensor()(clean)
            noisy = T.ToTensor()(noisy)

        return noisy, clean


class Trainer:
    """General trainer class for SR and Denoising models."""

    def __init__(
        self,
        model: nn.Module,
        device: torch.device,
        checkpoint_dir: str = "./checkpoints",
        model_name: str = "model",
    ):
        self.model = model
        self.device = device
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.model_name = model_name
        self.history = {"train_loss": [], "val_loss": []}
        self.best_val_loss = float("inf")

    def train_epoch(
        self, train_loader: DataLoader, optimizer: optim.Optimizer, criterion: nn.Module
    ) -> float:
        """Train for one epoch."""
        self.model.train()
        total_loss = 0.0
        pbar = tqdm(train_loader, desc="Train")

        for batch_idx, (x, y) in enumerate(pbar):
            x = x.to(self.device)
            y = y.to(self.device)

            optimizer.zero_grad()
            output = self.model(x)
            loss = criterion(output, y)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            pbar.set_postfix({"loss": loss.item()})

        avg_loss = total_loss / len(train_loader)
        return avg_loss

    def validate(self, val_loader: DataLoader, criterion: nn.Module) -> float:
        """Validate the model."""
        self.model.eval()
        total_loss = 0.0

        with torch.no_grad():
            pbar = tqdm(val_loader, desc="Val")
            for x, y in pbar:
                x = x.to(self.device)
                y = y.to(self.device)

                output = self.model(x)
                loss = criterion(output, y)
                total_loss += loss.item()
                pbar.set_postfix({"loss": loss.item()})

        avg_loss = total_loss / len(val_loader)
        return avg_loss

    def save_checkpoint(
        self, epoch: int, optimizer: optim.Optimizer, is_best: bool = False
    ):
        """Save model checkpoint."""
        checkpoint = {
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "history": self.history,
        }

        filename = self.checkpoint_dir / f"{self.model_name}_epoch_{epoch}.pt"
        torch.save(checkpoint, filename)

        if is_best:
            best_filename = self.checkpoint_dir / f"{self.model_name}_best.pt"
            torch.save(checkpoint, best_filename)
            print(f"Best model saved: {best_filename}")

    def load_checkpoint(
        self, checkpoint_path: str, optimizer: Optional[optim.Optimizer] = None
    ):
        """Load model checkpoint."""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])

        if optimizer is not None:
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

        self.history = checkpoint.get("history", {"train_loss": [], "val_loss": []})
        print(f"Checkpoint loaded from {checkpoint_path}")
        return checkpoint.get("epoch", 0)

    def fit(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        optimizer: optim.Optimizer,
        criterion: nn.Module,
        epochs: int = 50,
        save_every: int = 5,
    ):
        """Train the model."""
        print(f"Starting training for {epochs} epochs...")

        for epoch in range(epochs):
            print(f"\nEpoch {epoch + 1}/{epochs}")

            train_loss = self.train_epoch(train_loader, optimizer, criterion)
            val_loss = self.validate(val_loader, criterion)

            self.history["train_loss"].append(train_loss)
            self.history["val_loss"].append(val_loss)

            print(f"Train Loss: {train_loss:.6f} | Val Loss: {val_loss:.6f}")

            # Save best model
            is_best = val_loss < self.best_val_loss
            if is_best:
                self.best_val_loss = val_loss

            if (epoch + 1) % save_every == 0 or is_best:
                self.save_checkpoint(epoch + 1, optimizer, is_best=is_best)


def plot_training_history(history: dict, save_path: Optional[str] = None):
    """Plot training and validation losses."""
    plt.figure(figsize=(10, 6))
    plt.plot(history["train_loss"], label="Train Loss", marker="o")
    plt.plot(history["val_loss"], label="Validation Loss", marker="s")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.title("Training History")
    plt.grid(True, alpha=0.3)

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Training history plot saved to {save_path}")

    plt.show()


def visualize_predictions(
    model: nn.Module,
    val_loader: DataLoader,
    device: torch.device,
    num_samples: int = 4,
    task: str = "SR",
    save_path: Optional[str] = None,
):
    """Visualize model predictions on validation data."""
    model.eval()

    with torch.no_grad():
        samples = []
        for x, y in val_loader:
            x = x.to(device)
            y = y.to(device)
            output = model(x)

            for i in range(min(x.shape[0], num_samples - len(samples))):
                samples.append(
                    {
                        "input": x[i].cpu(),
                        "output": output[i].cpu(),
                        "target": y[i].cpu(),
                    }
                )

            if len(samples) >= num_samples:
                break

    # Create figure
    fig, axes = plt.subplots(num_samples, 3, figsize=(12, 4 * num_samples))
    if num_samples == 1:
        axes = axes.reshape(1, -1)

    for i, sample in enumerate(samples):
        # Input
        input_img = sample["input"].permute(1, 2, 0).numpy()
        input_img = np.clip(input_img, 0, 1)
        axes[i, 0].imshow(input_img)
        axes[i, 0].set_title(f"Input ({task})")
        axes[i, 0].axis("off")

        # Output
        output_img = sample["output"].permute(1, 2, 0).numpy()
        output_img = np.clip(output_img, 0, 1)
        axes[i, 1].imshow(output_img)
        axes[i, 1].set_title("Model Output")
        axes[i, 1].axis("off")

        # Target
        target_img = sample["target"].permute(1, 2, 0).numpy()
        target_img = np.clip(target_img, 0, 1)
        axes[i, 2].imshow(target_img)
        axes[i, 2].set_title("Ground Truth")
        axes[i, 2].axis("off")

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Prediction visualization saved to {save_path}")

    plt.show()


def main_sr_training(
    dataset_root: str = "./master_dataset",
    model_name: str = "sr_model",
    batch_size: int = 8,
    epochs: int = 50,
    learning_rate: float = 1e-4,
    checkpoint_dir: str = "./checkpoints",
    sr_scale: int = 2,
):
    """Main training function for Super-Resolution."""

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    lr_size = 128
    hr_size = lr_size * sr_scale  # 256 for sr_scale=2

    # Dataset now handles separate transforms internally
    train_dataset = LRHRDataset(
        dataset_root, split="train", lr_size=lr_size, hr_size=hr_size
    )
    val_dataset = LRHRDataset(
        dataset_root, split="val", lr_size=lr_size, hr_size=hr_size
    )

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, num_workers=4
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False, num_workers=4
    )

    print(f"Train samples: {len(train_dataset)}, Val samples: {len(val_dataset)}")
    print(f"LR: {lr_size}×{lr_size} → HR: {hr_size}×{hr_size}")

    # Create model
    try:
        from models import build_models

        _, model = build_models(
            vit_model_name="vit_base_patch16_224",
            pretrained=False,  # Set to False to avoid auto-download
            sr_scale=sr_scale,
        )
    except ImportError as e:
        print(f"Error importing models: {e}")
        raise

    model = model.to(device)
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Setup training
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    criterion = nn.MSELoss()

    trainer = Trainer(
        model, device, checkpoint_dir=checkpoint_dir, model_name=model_name
    )

    # Train
    trainer.fit(
        train_loader, val_loader, optimizer, criterion, epochs=epochs, save_every=5
    )

    # Visualize results
    print("\nGenerating visualizations...")
    plot_training_history(
        trainer.history, save_path=Path(checkpoint_dir) / f"{model_name}_history.png"
    )
    visualize_predictions(
        model,
        val_loader,
        device,
        num_samples=4,
        task="SR",
        save_path=Path(checkpoint_dir) / f"{model_name}_predictions.png",
    )

    print("Training completed!")


def main_denoise_training(
    dataset_root: str = "./master_dataset",
    model_name: str = "denoise_model",
    noise_type: str = "gaussian_sigma10",
    batch_size: int = 8,
    epochs: int = 50,
    learning_rate: float = 1e-4,
    checkpoint_dir: str = "./checkpoints",
):
    """Main training function for Denoising."""

    # Setup device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load datasets - both same size for denoising
    img_size = 256
    transform = T.Compose(
        [
            T.Resize((img_size, img_size)),
            T.ToTensor(),
        ]
    )

    train_dataset = DenoiseDataset(
        dataset_root, noise_type=noise_type, split="train", transform=transform
    )
    val_dataset = DenoiseDataset(
        dataset_root, noise_type=noise_type, split="val", transform=transform
    )

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, num_workers=4
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False, num_workers=4
    )

    print(f"Train samples: {len(train_dataset)}, Val samples: {len(val_dataset)}")
    print(f"Image size: {img_size}x{img_size}, Noise type: {noise_type}")

    # Create model
    try:
        from models import build_models

        model, _ = build_models(
            vit_model_name="vit_base_patch16_224", pretrained=False, sr_scale=1
        )
    except ImportError as e:
        print(f"Error importing models: {e}")
        raise

    model = model.to(device)
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Setup training
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    criterion = nn.MSELoss()

    trainer = Trainer(
        model, device, checkpoint_dir=checkpoint_dir, model_name=model_name
    )

    # Train
    trainer.fit(
        train_loader, val_loader, optimizer, criterion, epochs=epochs, save_every=5
    )

    # Visualize results
    print("\nGenerating visualizations...")
    plot_training_history(
        trainer.history, save_path=Path(checkpoint_dir) / f"{model_name}_history.png"
    )
    visualize_predictions(
        model,
        val_loader,
        device,
        num_samples=4,
        task="Denoise",
        save_path=Path(checkpoint_dir) / f"{model_name}_predictions.png",
    )

    print("Training completed!")


if __name__ == "__main__":
    # Train SR model
    print("=" * 50)
    print("Training Super-Resolution Model")
    print("=" * 50)
    main_sr_training(
        dataset_root="./master_dataset",
        model_name="sr_model",
        batch_size=8,
        epochs=30,
        learning_rate=1e-4,
        checkpoint_dir="./checkpoints",
        sr_scale=2,
    )

    # Train Denoising model
    print("\n" + "=" * 50)
    print("Training Denoising Model")
    print("=" * 50)
    main_denoise_training(
        dataset_root="./master_dataset",
        model_name="denoise_model",
        noise_type="gaussian_sigma10",
        batch_size=8,
        epochs=30,
        learning_rate=1e-4,
        checkpoint_dir="./checkpoints",
    )
