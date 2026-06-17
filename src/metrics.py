from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Sequence


def compute_classification_metrics(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    class_names: Sequence[str],
) -> dict[str, Any]:
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have the same length")
    if not class_names:
        raise ValueError("class_names must not be empty")

    num_classes = len(class_names)
    confusion = [[0 for _ in range(num_classes)] for _ in range(num_classes)]
    for target, pred in zip(y_true, y_pred, strict=True):
        if target < 0 or target >= num_classes or pred < 0 or pred >= num_classes:
            raise ValueError(f"Class index out of range: target={target}, pred={pred}")
        confusion[target][pred] += 1

    total = len(y_true)
    correct = sum(confusion[i][i] for i in range(num_classes))
    per_class: dict[str, dict[str, float | int]] = {}
    f1_values: list[float] = []
    recall_values: list[float] = []

    for index, class_name in enumerate(class_names):
        tp = confusion[index][index]
        support = sum(confusion[index])
        predicted = sum(confusion[row][index] for row in range(num_classes))
        precision = tp / predicted if predicted else 0.0
        recall = tp / support if support else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class[class_name] = {
            "support": support,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }
        f1_values.append(f1)
        recall_values.append(recall)

    return {
        "num_samples": total,
        "num_classes": num_classes,
        "accuracy": correct / total if total else 0.0,
        "macro_f1": sum(f1_values) / num_classes,
        "balanced_accuracy": sum(recall_values) / num_classes,
        "confusion_matrix": confusion,
        "class_names": list(class_names),
        "per_class": per_class,
    }


def write_evaluation_outputs(
    output_dir: str | Path,
    report: dict[str, Any],
    mistakes: Sequence[dict[str, Any]],
) -> None:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    with (out / "per_class_metrics.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["class", "support", "precision", "recall", "f1"])
        for class_name in report["class_names"]:
            row = report["per_class"][class_name]
            writer.writerow(
                [
                    class_name,
                    row["support"],
                    f"{row['precision']:.8f}",
                    f"{row['recall']:.8f}",
                    f"{row['f1']:.8f}",
                ]
            )

    with (out / "confusion_matrix.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["true\\pred", *report["class_names"]])
        for class_name, row in zip(report["class_names"], report["confusion_matrix"], strict=True):
            writer.writerow([class_name, *row])

    with (out / "mistakes.csv").open("w", newline="", encoding="utf-8") as f:
        fieldnames = ["filename", "true_label", "pred_label", "confidence"]
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for mistake in mistakes:
            writer.writerow(mistake)

