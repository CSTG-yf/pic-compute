import csv
import tempfile
import unittest
from pathlib import Path

from src.competition import collect_image_paths, discover_class_names, write_predictions_csv


class CompetitionUtilsTest(unittest.TestCase):
    def test_discovers_sorted_classes_from_split_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "train" / "Grape___healthy").mkdir(parents=True)
            (root / "train" / "Apple___Black_rot").mkdir(parents=True)

            classes = discover_class_names(root, split="train")

        self.assertEqual(classes, ["Apple___Black_rot", "Grape___healthy"])

    def test_collects_supported_images_recursively_in_stable_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "nested").mkdir()
            (root / "b.PNG").write_bytes(b"image")
            (root / "nested" / "a.jpg").write_bytes(b"image")
            (root / "ignore.txt").write_text("not an image", encoding="utf-8")

            paths = collect_image_paths(root)

        self.assertEqual([path.name for path in paths], ["b.PNG", "a.jpg"])

    def test_writes_submission_csv_with_filename_and_label(self):
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "cla_pre.csv"

            write_predictions_csv(csv_path, [("image1.jpg", "Apple___healthy")])

            with csv_path.open("r", newline="", encoding="utf-8") as f:
                rows = list(csv.reader(f))

        self.assertEqual(rows, [["filename", "label"], ["image1.jpg", "Apple___healthy"]])


if __name__ == "__main__":
    unittest.main()
