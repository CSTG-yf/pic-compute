from __future__ import annotations

import argparse
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from src.competition import collect_image_paths, write_predictions_csv
from src.models import load_checkpoint_model
from src.train import IMAGENET_MEAN, IMAGENET_STD


class InferenceDataset(Dataset):
    def __init__(self, image_root: str | Path, input_size: int) -> None:
        self.image_root = Path(image_root)
        self.paths = collect_image_paths(self.image_root)
        self.transform = transforms.Compose(
            [
                transforms.Resize(int(input_size * 1.14)),
                transforms.CenterCrop(input_size),
                transforms.ToTensor(),
                transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            ]
        )

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, str]:
        path = self.paths[index]
        image = Image.open(path).convert("RGB")
        rel_path = path.relative_to(self.image_root).as_posix()
        return self.transform(image), rel_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Competition inference entrypoint")
    parser.add_argument("--test-dir", default="/testdata")
    parser.add_argument("--checkpoint", default="src/checkpoints/best_model.pth")
    parser.add_argument("--output", default="cla_pre.csv")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--tta", action="store_true", help="Use horizontal-flip test-time augmentation")
    return parser.parse_args()


@torch.no_grad()
def predict(args: argparse.Namespace) -> list[tuple[str, str]]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, checkpoint = load_checkpoint_model(args.checkpoint, device)
    input_size = int(checkpoint.get("input_size", 384))
    class_names = checkpoint["class_names"]

    dataset = InferenceDataset(args.test_dir, input_size)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
        persistent_workers=args.workers > 0,
    )
    rows: list[tuple[str, str]] = []
    for images, filenames in loader:
        images = images.to(device, non_blocking=True)
        logits = model(images)
        if args.tta:
            logits = (logits + model(torch.flip(images, dims=[3]))) / 2.0
        preds = logits.argmax(dim=1).cpu().tolist()
        rows.extend((filename, class_names[pred]) for filename, pred in zip(filenames, preds, strict=True))
    return rows


def main() -> None:
    args = parse_args()
    rows = predict(args)
    write_predictions_csv(args.output, rows)
    print(f"Wrote {len(rows)} predictions to {args.output}")


if __name__ == "__main__":
    main()

