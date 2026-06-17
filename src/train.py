from __future__ import annotations

import argparse
import copy
import json
import math
import random
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from src.competition import discover_class_names, save_class_names
from src.metrics import compute_classification_metrics
from src.models import ModelSpec, count_parameters, create_model


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class ModelEma:
    def __init__(self, model: nn.Module, decay: float) -> None:
        self.module = copy.deepcopy(model).eval()
        self.decay = decay
        for parameter in self.module.parameters():
            parameter.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        model_state = model.state_dict()
        ema_state = self.module.state_dict()
        for key, value in ema_state.items():
            model_value = model_state[key].detach()
            if value.dtype.is_floating_point:
                value.mul_(self.decay).add_(model_value, alpha=1.0 - self.decay)
            else:
                value.copy_(model_value)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train crop disease classifier")
    parser.add_argument("--data-root", default="Pest_classification_dataset")
    parser.add_argument("--output-dir", default="outputs/convnext_tiny_384")
    parser.add_argument("--export-dir", default="src/checkpoints")
    parser.add_argument("--model", default="convnext_tiny")
    parser.add_argument("--input-size", type=int, default=384)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=5e-2)
    parser.add_argument("--warmup-epochs", type=int, default=5)
    parser.add_argument("--label-smoothing", type=float, default=0.1)
    parser.add_argument("--mixup", type=float, default=0.2)
    parser.add_argument("--cutmix", type=float, default=1.0)
    parser.add_argument("--ema-decay", type=float, default=0.9998)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--no-amp", action="store_true")
    return parser.parse_args()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


def build_transforms(input_size: int) -> tuple[transforms.Compose, transforms.Compose]:
    train_transform = transforms.Compose(
        [
            transforms.RandomResizedCrop(input_size, scale=(0.65, 1.0), ratio=(0.75, 1.333)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(p=0.2),
            transforms.RandAugment(num_ops=2, magnitude=9),
            transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.1, hue=0.02),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            transforms.RandomErasing(p=0.2, scale=(0.02, 0.15), ratio=(0.3, 3.3)),
        ]
    )
    val_transform = transforms.Compose(
        [
            transforms.Resize(int(input_size * 1.14)),
            transforms.CenterCrop(input_size),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )
    return train_transform, val_transform


def build_loaders(args: argparse.Namespace) -> tuple[DataLoader, DataLoader, list[str]]:
    data_root = Path(args.data_root)
    class_names = discover_class_names(data_root, split="train")
    train_transform, val_transform = build_transforms(args.input_size)
    train_dataset = datasets.ImageFolder(data_root / "train", transform=train_transform)
    val_dataset = datasets.ImageFolder(data_root / "Val", transform=val_transform)

    if train_dataset.classes != class_names:
        raise ValueError("Unexpected class ordering from ImageFolder")
    if val_dataset.classes != class_names:
        raise ValueError("Train and Val class directories do not match")

    loader_kwargs = {
        "batch_size": args.batch_size,
        "num_workers": args.workers,
        "pin_memory": torch.cuda.is_available(),
        "persistent_workers": args.workers > 0,
    }
    train_loader = DataLoader(train_dataset, shuffle=True, drop_last=True, **loader_kwargs)
    val_loader = DataLoader(val_dataset, shuffle=False, drop_last=False, **loader_kwargs)
    return train_loader, val_loader, class_names


def build_mixup_and_loss(args: argparse.Namespace, num_classes: int) -> tuple[object | None, nn.Module]:
    if args.mixup > 0 or args.cutmix > 0:
        from timm.data.mixup import Mixup
        from timm.loss import SoftTargetCrossEntropy

        mixup_fn = Mixup(
            mixup_alpha=args.mixup,
            cutmix_alpha=args.cutmix,
            prob=1.0,
            switch_prob=0.5,
            mode="batch",
            label_smoothing=args.label_smoothing,
            num_classes=num_classes,
        )
        return mixup_fn, SoftTargetCrossEntropy()

    from timm.loss import LabelSmoothingCrossEntropy

    return None, LabelSmoothingCrossEntropy(smoothing=args.label_smoothing)


def cosine_lr(base_lr: float, epoch: int, step: int, steps_per_epoch: int, epochs: int, warmup_epochs: int) -> float:
    current = epoch * steps_per_epoch + step
    warmup_steps = warmup_epochs * steps_per_epoch
    total_steps = epochs * steps_per_epoch
    if warmup_steps > 0 and current < warmup_steps:
        return base_lr * float(current + 1) / float(warmup_steps)
    progress = float(current - warmup_steps) / float(max(1, total_steps - warmup_steps))
    return base_lr * 0.5 * (1.0 + math.cos(math.pi * progress))


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.cuda.amp.GradScaler,
    ema: ModelEma | None,
    mixup_fn: object | None,
    device: torch.device,
    args: argparse.Namespace,
    epoch: int,
) -> dict[str, float]:
    model.train()
    total_loss = 0.0
    total_seen = 0
    steps = len(loader)
    amp_enabled = device.type == "cuda" and not args.no_amp

    for step, (images, targets) in enumerate(loader):
        lr = cosine_lr(args.lr, epoch, step, steps, args.epochs, args.warmup_epochs)
        for group in optimizer.param_groups:
            group["lr"] = lr

        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        if mixup_fn is not None:
            images, targets = mixup_fn(images, targets)

        optimizer.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast(enabled=amp_enabled):
            logits = model(images)
            loss = criterion(logits, targets)

        scaler.scale(loss).backward()
        if args.grad_clip > 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        scaler.step(optimizer)
        scaler.update()
        if ema is not None:
            ema.update(model)

        batch_size = images.size(0)
        total_loss += loss.item() * batch_size
        total_seen += batch_size

    return {"loss": total_loss / max(1, total_seen)}


@torch.no_grad()
def validate(model: nn.Module, loader: DataLoader, criterion: nn.Module, device: torch.device) -> dict[str, float]:
    model.eval()
    total_loss = 0.0
    total_seen = 0
    y_true: list[int] = []
    y_pred: list[int] = []

    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        logits = model(images)
        loss = criterion(logits, targets)
        preds = logits.argmax(dim=1)

        total_loss += loss.item() * images.size(0)
        total_seen += images.size(0)
        y_true.extend(targets.cpu().tolist())
        y_pred.extend(preds.cpu().tolist())

    report = compute_classification_metrics(y_true, y_pred, loader.dataset.classes)
    return {
        "loss": total_loss / max(1, total_seen),
        "acc": float(report["accuracy"]),
        "macro_f1": float(report["macro_f1"]),
        "balanced_accuracy": float(report["balanced_accuracy"]),
    }


def save_checkpoint(
    path: Path,
    model: nn.Module,
    class_names: list[str],
    args: argparse.Namespace,
    metrics: dict[str, float],
    epoch: int,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": model.state_dict(),
            "model_name": args.model,
            "input_size": args.input_size,
            "class_names": class_names,
            "parameter_limit": 38_000_000,
            "metrics": metrics,
            "epoch": epoch,
        },
        path,
    )


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)

    output_dir = Path(args.output_dir)
    export_dir = Path(args.export_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    export_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader, val_loader, class_names = build_loaders(args)
    spec = ModelSpec(name=args.model, num_classes=len(class_names), pretrained=not args.no_pretrained)
    model = create_model(spec).to(device)
    if device.type == "cuda":
        model = model.to(memory_format=torch.channels_last)

    parameter_count = count_parameters(model)
    mixup_fn, train_criterion = build_mixup_and_loss(args, len(class_names))
    val_criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scaler = torch.cuda.amp.GradScaler(enabled=device.type == "cuda" and not args.no_amp)
    ema = ModelEma(model, args.ema_decay) if args.ema_decay > 0 else None

    history: list[dict[str, float | int]] = []
    best_acc = -1.0
    best_path = output_dir / "best_model.pth"
    print(f"Device: {device}")
    print(f"Model: {args.model} | params: {parameter_count:,} | classes: {len(class_names)}")

    for epoch in range(args.epochs):
        start = time.time()
        train_metrics = train_one_epoch(
            model,
            train_loader,
            train_criterion,
            optimizer,
            scaler,
            ema,
            mixup_fn,
            device,
            args,
            epoch,
        )
        eval_model = ema.module if ema is not None else model
        val_metrics = validate(eval_model, val_loader, val_criterion, device)
        elapsed = time.time() - start
        record = {
            "epoch": epoch + 1,
            "train_loss": train_metrics["loss"],
            "val_loss": val_metrics["loss"],
            "val_acc": val_metrics["acc"],
            "val_macro_f1": val_metrics["macro_f1"],
            "seconds": elapsed,
        }
        history.append(record)
        print(
            f"Epoch {epoch + 1:03d}/{args.epochs} "
            f"train_loss={record['train_loss']:.4f} "
            f"val_loss={record['val_loss']:.4f} "
            f"val_acc={record['val_acc']:.5f} "
            f"val_f1={record['val_macro_f1']:.5f} "
            f"time={elapsed:.1f}s"
        )

        if val_metrics["acc"] > best_acc:
            best_acc = val_metrics["acc"]
            save_checkpoint(best_path, eval_model, class_names, args, val_metrics, epoch + 1)
            shutil.copy2(best_path, export_dir / "best_model.pth")
            save_class_names(export_dir / "class_names.json", class_names)

        (output_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")

    print(f"Best validation accuracy: {best_acc:.5f}")
    print(f"Exported checkpoint: {export_dir / 'best_model.pth'}")


if __name__ == "__main__":
    main()
