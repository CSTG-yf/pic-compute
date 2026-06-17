from __future__ import annotations

import argparse
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from src.metrics import compute_classification_metrics, write_evaluation_outputs
from src.models import load_checkpoint_model
from src.train import IMAGENET_MEAN, IMAGENET_STD


class LabeledImageDataset(Dataset):
    def __init__(self, data_dir: str | Path, class_names: list[str], input_size: int) -> None:
        self.data_dir = Path(data_dir)
        self.class_names = class_names
        self.class_to_idx = {class_name: index for index, class_name in enumerate(class_names)}
        self.samples: list[tuple[Path, int]] = []
        for class_name in class_names:
            class_dir = self.data_dir / class_name
            if not class_dir.exists():
                raise FileNotFoundError(f"Missing class directory: {class_dir}")
            for path in sorted(class_dir.iterdir(), key=lambda item: item.name.lower()):
                if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
                    self.samples.append((path, self.class_to_idx[class_name]))
        if not self.samples:
            raise ValueError(f"No labeled images found under: {self.data_dir}")

        self.transform = transforms.Compose(
            [
                transforms.Resize(int(input_size * 1.14)),
                transforms.CenterCrop(input_size),
                transforms.ToTensor(),
                transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            ]
        )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int, str]:
        path, target = self.samples[index]
        image = Image.open(path).convert("RGB")
        rel_path = path.relative_to(self.data_dir).as_posix()
        return self.transform(image), target, rel_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a trained crop disease classifier")
    parser.add_argument("--data-dir", default="Pest_classification_dataset/Val")
    parser.add_argument("--checkpoint", default="src/checkpoints/best_model.pth")
    parser.add_argument("--output-dir", default="outputs/eval")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--tta", action="store_true")
    return parser.parse_args()


@torch.no_grad()
def evaluate(args: argparse.Namespace) -> dict[str, object]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, checkpoint = load_checkpoint_model(args.checkpoint, device)
    class_names = checkpoint["class_names"]
    input_size = int(checkpoint.get("input_size", 384))
    dataset = LabeledImageDataset(args.data_dir, class_names, input_size)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
        persistent_workers=args.workers > 0,
    )

    y_true: list[int] = []
    y_pred: list[int] = []
    mistakes: list[dict[str, object]] = []

    for images, targets, filenames in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        logits = model(images)
        if args.tta:
            logits = (logits + model(torch.flip(images, dims=[3]))) / 2.0
        probs = torch.softmax(logits, dim=1)
        confidence, preds = probs.max(dim=1)

        y_true.extend(targets.cpu().tolist())
        y_pred.extend(preds.cpu().tolist())
        for filename, target, pred, conf in zip(
            filenames,
            targets.cpu().tolist(),
            preds.cpu().tolist(),
            confidence.cpu().tolist(),
            strict=True,
        ):
            if target != pred:
                mistakes.append(
                    {
                        "filename": filename,
                        "true_label": class_names[target],
                        "pred_label": class_names[pred],
                        "confidence": f"{conf:.8f}",
                    }
                )

    report = compute_classification_metrics(y_true, y_pred, class_names)
    write_evaluation_outputs(args.output_dir, report, mistakes)
    return report


def main() -> None:
    args = parse_args()
    report = evaluate(args)
    print(f"Samples: {report['num_samples']}")
    print(f"Accuracy: {report['accuracy']:.5f}")
    print(f"Macro F1: {report['macro_f1']:.5f}")
    print(f"Balanced accuracy: {report['balanced_accuracy']:.5f}")
    print(f"Wrote evaluation outputs to {args.output_dir}")


if __name__ == "__main__":
    main()

