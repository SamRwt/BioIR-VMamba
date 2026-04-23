import os
import json
import argparse
import random
from typing import Any, List, Set

import torch
import torch.nn as nn
import torch.optim as optim
import lightning.pytorch as pl

from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from lightning.pytorch.callbacks import ModelCheckpoint, EarlyStopping, LearningRateMonitor
from lightning.pytorch.loggers import CSVLogger

# Change this import only if needed
try:
    from net.model import BioIR 
except ImportError:
    from net.bioir import BioIR


torch.set_float32_matmul_precision("high")


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class FFTLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.criterion = nn.L1Loss()

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred = pred.float()
        target = target.float()

        pred_fft = torch.fft.fft2(pred, dim=(-2, -1), norm="ortho")
        target_fft = torch.fft.fft2(target, dim=(-2, -1), norm="ortho")

        pred_fft = torch.view_as_real(pred_fft)
        target_fft = torch.view_as_real(target_fft)

        return self.criterion(pred_fft, target_fft)


def load_labels_json(labels_json_path: str) -> Set[str]:
    with open(labels_json_path, "r") as f:
        data: Any = json.load(f)

    class_names: List[str] = []

    if isinstance(data, list):
        for item in data:
            if isinstance(item, str):
                class_names.append(item)
            elif isinstance(item, dict):
                for key in ["class_name", "folder", "synset", "wnid", "id"]:
                    if key in item and isinstance(item[key], str):
                        class_names.append(item[key])
                        break

    elif isinstance(data, dict):
        if "classes" in data and isinstance(data["classes"], list):
            class_names.extend([x for x in data["classes"] if isinstance(x, str)])
        elif "labels" in data and isinstance(data["labels"], list):
            class_names.extend([x for x in data["labels"] if isinstance(x, str)])
        else:
            class_names.extend([k for k in data.keys() if isinstance(k, str)])

    class_names = sorted(set(class_names))
    if not class_names:
        raise ValueError(f"Could not parse class names from {labels_json_path}")

    return set(class_names)


def make_subset(dataset: datasets.ImageFolder, allowed_classes: Set[str]) -> Subset:
    selected_indices = []
    idx_to_class = {v: k for k, v in dataset.class_to_idx.items()}

    for i, (_, class_idx) in enumerate(dataset.samples):
        class_name = idx_to_class[class_idx]
        if class_name in allowed_classes:
            selected_indices.append(i)

    if len(selected_indices) == 0:
        raise ValueError("No samples matched labels_json classes. Check labels.json folder names.")

    return Subset(dataset, selected_indices)


def get_loaders(
    data_dir: str,
    labels_json: str,
    image_size: int,
    batch_size: int,
    num_workers: int
):
    train_dir = os.path.join(data_dir, "train")
    val_dir = os.path.join(data_dir, "val")

    if not os.path.isdir(train_dir):
        raise FileNotFoundError(f"Missing train dir: {train_dir}")
    if not os.path.isdir(val_dir):
        raise FileNotFoundError(f"Missing val dir: {val_dir}")

    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(image_size),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
    ])

    val_tf = transforms.Compose([
        transforms.Resize(int(image_size * 256 / 224)),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
    ])

    full_train = datasets.ImageFolder(train_dir, transform=train_tf)
    full_val = datasets.ImageFolder(val_dir, transform=val_tf)

    if labels_json is not None:
        allowed_classes = load_labels_json(labels_json)
        train_dataset = make_subset(full_train, allowed_classes)
        val_dataset = make_subset(full_val, allowed_classes)
    else:
        train_dataset = full_train
        val_dataset = full_val

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=(num_workers > 0),
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=(num_workers > 0),
    )

    return train_loader, val_loader, train_dataset, val_dataset


class BioIRTrainer(pl.LightningModule):
    def __init__(self, lr=2e-4, weight_decay=1e-6, lambda_fft=0.1):
        super().__init__()
        self.save_hyperparameters()

        self.model = BioIR()
        self.rec_loss_fn = nn.L1Loss()
        self.fft_loss_fn = FFTLoss()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)

    def _shared_step(self, batch, stage: str):
        x, _ = batch

        # Clean reconstruction: clean input -> clean target
        x_hat = self.model(x)

        rec_loss = self.rec_loss_fn(x_hat, x)
        fft_loss = self.fft_loss_fn(x_hat, x)
        total_loss = rec_loss + self.hparams.lambda_fft * fft_loss

        # Show both step and epoch values
        self.log(
            f"{stage}_loss",
            total_loss,
            prog_bar=True,
            on_step=True,
            on_epoch=True,
            sync_dist=False,
            batch_size=x.size(0),
        )
        self.log(
            f"{stage}_rec",
            rec_loss,
            prog_bar=True,
            on_step=True,
            on_epoch=True,
            sync_dist=False,
            batch_size=x.size(0),
        )
        self.log(
            f"{stage}_fft",
            fft_loss,
            prog_bar=True,
            on_step=True,
            on_epoch=True,
            sync_dist=False,
            batch_size=x.size(0),
        )

        return total_loss

    def training_step(self, batch, batch_idx):
        return self._shared_step(batch, "train")

    def validation_step(self, batch, batch_idx):
        return self._shared_step(batch, "val")

    def configure_optimizers(self):
        optimizer = optim.AdamW(
            self.parameters(),
            lr=self.hparams.lr,
            weight_decay=self.hparams.weight_decay,
        )

        scheduler = {
            "scheduler": optim.lr_scheduler.ReduceLROnPlateau(
                optimizer,
                mode="min",
                factor=0.8,
                patience=3,
                min_lr=1e-6,
            ),
            "monitor": "val_loss_epoch",
            "interval": "epoch",
            "frequency": 1,
        }

        return {
            "optimizer": optimizer,
            "lr_scheduler": scheduler,
        }


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--data_dir", type=str, required=True, help="Path containing train/ and val/")
    parser.add_argument("--labels_json", type=str, default=None, help="ImageNet-100 subset JSON")
    parser.add_argument("--save_dir", type=str, default="./runs/bioir_clean_run1")

    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--image_size", type=int, default=224)

    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-6)
    parser.add_argument("--lambda_fft", type=float, default=0.1)
    parser.add_argument("--patience", type=int, default=5)

    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()
    set_seed(args.seed)

    checkpoint_dir = os.path.join(args.save_dir, "checkpoints")
    os.makedirs(checkpoint_dir, exist_ok=True)

    train_loader, val_loader, train_dataset, val_dataset = get_loaders(
        data_dir=args.data_dir,
        labels_json=args.labels_json,
        image_size=args.image_size,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )

    print(f"Train samples: {len(train_dataset)}")
    print(f"Val samples:   {len(val_dataset)}")
    print(f"Checkpoint dir: {checkpoint_dir}")
    print(f"CSV log dir:    {os.path.join(args.save_dir, 'csv_logs')}")
    print(f"Batch size: {args.batch_size}")
    print(f"lambda_fft: {args.lambda_fft}")

    model = BioIRTrainer(
        lr=args.lr,
        weight_decay=args.weight_decay,
        lambda_fft=args.lambda_fft,
    )

    checkpoint_callback = ModelCheckpoint(
        dirpath=checkpoint_dir,
        filename="best-epoch{epoch:02d}-val_loss{val_loss_epoch:.6f}",
        monitor="val_loss_epoch",
        mode="min",
        save_top_k=1,
        save_last=False,
        save_weights_only=False,
    )

    early_stop_callback = EarlyStopping(
        monitor="val_loss_epoch",
        patience=args.patience,
        mode="min",
        min_delta=1e-4,
        verbose=True,
    )

    lr_monitor = LearningRateMonitor(logging_interval="epoch")

    csv_logger = CSVLogger(
        save_dir=args.save_dir,
        name="csv_logs",
    )

    trainer = pl.Trainer(
        max_epochs=args.epochs,
        accelerator="gpu" if torch.cuda.is_available() else "cpu",
        devices=1,
        callbacks=[checkpoint_callback, early_stop_callback, lr_monitor],
        logger=csv_logger,
        log_every_n_steps=20,
        precision="16-mixed" if torch.cuda.is_available() else 32,
        benchmark=True,
    )

    trainer.fit(model, train_loader, val_loader)

    print("\nTraining finished.")
    print(f"Best checkpoint saved in: {checkpoint_dir}")
    print(f"CSV logs saved in: {os.path.join(args.save_dir, 'csv_logs')}")


if __name__ == "__main__":
    main()