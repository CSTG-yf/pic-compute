# Solution Description

## Task Understanding

The provided local dataset is an image-level crop disease classification
dataset with 17 folder classes and 17,537 images. The PDF text mentions
detection and segmentation, but no box or mask annotation files are present in
the local data. The implemented solution therefore focuses on the supervised
classification target and keeps the submission entry simple and robust.

## Model

The primary model is `convnext_tiny` from `timm`.

- Parameters: about 28M, below the 38M competition limit.
- Initialization: ImageNet pretrained weights.
- Input resolution: 384 x 384.
- Output: 17 crop/health/disease classes.

ConvNeXt-Tiny is selected because it is stronger than classic ResNet baselines
while still staying safely within the parameter budget. With one RTX 4090, the
384-pixel setting is practical and improves fine-grained leaf disease details.

## Training

Training uses:

- AdamW optimizer.
- Cosine learning rate schedule with warmup.
- Automatic mixed precision.
- Label smoothing.
- Mixup and CutMix.
- RandAugment, random crop, random flips, color jitter, and random erasing.
- Exponential moving average model for validation and export.

Recommended command:

```bash
python -m src.train --data-root Pest_classification_dataset --epochs 50 --batch-size 64
```

## Inference

The official entry is `src/main.py`. It reads `/testdata` by default and writes
`cla_pre.csv` with two columns:

```text
filename,label
```

The script also supports local arguments for testing:

```bash
python -m src.main --test-dir Pest_classification_dataset/Val --output cla_pre.csv --tta
```

