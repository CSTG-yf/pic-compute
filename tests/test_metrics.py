import csv
import json
import tempfile
import unittest
from pathlib import Path

from src.metrics import compute_classification_metrics, write_evaluation_outputs


class MetricsTest(unittest.TestCase):
    def test_computes_overall_and_per_class_metrics(self):
        report = compute_classification_metrics(
            y_true=[0, 0, 1, 1],
            y_pred=[0, 1, 1, 1],
            class_names=["healthy", "disease"],
        )

        self.assertEqual(report["num_samples"], 4)
        self.assertEqual(report["num_classes"], 2)
        self.assertAlmostEqual(report["accuracy"], 0.75)
        self.assertEqual(report["confusion_matrix"], [[1, 1], [0, 2]])
        self.assertAlmostEqual(report["per_class"]["healthy"]["recall"], 0.5)
        self.assertAlmostEqual(report["per_class"]["disease"]["precision"], 2 / 3)

    def test_writes_json_csv_and_confusion_matrix_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            output_dir = Path(tmp)
            report = compute_classification_metrics(
                y_true=[0, 1],
                y_pred=[0, 0],
                class_names=["a", "b"],
            )
            write_evaluation_outputs(
                output_dir=output_dir,
                report=report,
                mistakes=[{"filename": "b.jpg", "true_label": "b", "pred_label": "a", "confidence": 0.9}],
            )

            metrics = json.loads((output_dir / "metrics.json").read_text(encoding="utf-8"))
            with (output_dir / "per_class_metrics.csv").open("r", newline="", encoding="utf-8") as f:
                per_class_rows = list(csv.reader(f))
            with (output_dir / "mistakes.csv").open("r", newline="", encoding="utf-8") as f:
                mistake_rows = list(csv.reader(f))

        self.assertEqual(metrics["accuracy"], 0.5)
        self.assertEqual(per_class_rows[0], ["class", "support", "precision", "recall", "f1"])
        self.assertEqual(mistake_rows[1][0], "b.jpg")


if __name__ == "__main__":
    unittest.main()
