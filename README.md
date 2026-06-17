# Crop Disease Classification

This repository contains a training and inference pipeline for the AI image
classification track. The local dataset is organized as ImageFolder classes:

```text
Pest_classification_dataset/
  train/<class_name>/*.JPG
  Val/<class_name>/*.JPG
```

The implemented high-score baseline uses `convnext_tiny` with ImageNet
pretraining. It has about 28M parameters, so it fits the competition limit of
38M parameters while leaving enough capacity for the 17-class crop disease
classification task.

## Recommended Training Command

On the RTX 4090 machine, use Python 3.10-3.12 and install dependencies first.
If `uv` is available:

```bash
uv sync
```

Then train:

```bash
python -m src.train \
  --data-root Pest_classification_dataset \
  --model convnext_tiny \
  --input-size 384 \
  --batch-size 64 \
  --epochs 50 \
  --lr 3e-4 \
  --mixup 0.2 \
  --cutmix 1.0
```

The best checkpoint is exported to:

```text
src/checkpoints/best_model.pth
src/checkpoints/class_names.json
```

## Competition Inference

The official entry point is:

```bash
python src/main.py
```

By default it reads images from `/testdata` and writes:

```text
cla_pre.csv
```

For local validation-style inference:

```bash
python -m src.main \
  --test-dir Pest_classification_dataset/Val \
  --checkpoint src/checkpoints/best_model.pth \
  --output cla_pre.csv \
  --tta
```

## Evaluation Outputs

After training, evaluate the validation split and write files for tuning:

```bash
python -m src.evaluate \
  --data-dir Pest_classification_dataset/Val \
  --checkpoint src/checkpoints/best_model.pth \
  --output-dir outputs/eval \
  --tta
```

This writes:

```text
outputs/eval/metrics.json
outputs/eval/per_class_metrics.csv
outputs/eval/confusion_matrix.csv
outputs/eval/mistakes.csv
```

Use these files to judge model quality:

- `accuracy`: main overall score for this classification-shaped dataset.
- `macro_f1`: whether small classes are also learned well.
- `balanced_accuracy`: class-balanced recall, useful when class counts differ.
- `per_class_metrics.csv`: find weak disease classes.
- `confusion_matrix.csv`: see which classes are confused with each other.
- `mistakes.csv`: inspect high-confidence wrong predictions first.

## Strategy Notes

- Model: ConvNeXt-Tiny, selected for accuracy under the 38M parameter limit.
- Input: 384 pixels, practical on RTX 4090 and better for leaf disease details.
- Optimizer: AdamW with cosine learning rate and warmup.
- Regularization: label smoothing, Mixup, CutMix, RandAugment, RandomErasing.
- Robustness: exponential moving average model is used for validation/export.

The PDF mentions detection/segmentation scoring, but the local files do not
include bounding boxes, masks, XML, JSON, or TXT annotations. Therefore the
landed solution optimizes the available supervised signal: image-level class
labels. If the platform later requires segmentation outputs, add a Grad-CAM
pseudo-mask stage on top of the trained classifier.
