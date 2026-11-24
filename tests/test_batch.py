import sys
import tempfile
import threading
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from batch import image_files, output_path, process_folder
from document import RecipeStep
from engine import load_image, save_image


class BatchTests(unittest.TestCase):
    def test_folder_is_processed_and_broken_files_are_reported(self):
        steps = [RecipeStep("negative", {}), RecipeStep("flip_h", {})]
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "in"
            target = Path(folder) / "çıktı"
            source.mkdir()
            image = np.arange(12, dtype=np.uint8).reshape(3, 4)
            save_image(source / "a.png", image)
            save_image(source / "b.jpg", np.dstack((image,) * 3))
            (source / "broken.png").write_bytes(b"not an image")
            (source / "notes.txt").write_text("ignored")
            files = image_files(source)
            self.assertEqual([file.name for file in files], ["a.png", "b.jpg", "broken.png"])
            report = process_folder(steps, files, target, ".png", "_out")
            self.assertEqual(sorted(path.name for path in report.written), ["a_out.png", "b_out.png"])
            self.assertEqual([path.name for path, _ in report.failed], ["broken.png"])
            self.assertTrue(np.array_equal(load_image(target / "a_out.png"), (255 - image)[:, ::-1]))
            self.assertTrue(np.array_equal(load_image(source / "a.png"), image), "input must stay untouched")

    def test_cancel_and_overwrite_protection(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder)
            save_image(source / "a.png", np.zeros((2, 2), np.uint8))
            cancel = threading.Event()
            cancel.set()
            report = process_folder([RecipeStep("negative", {})], image_files(source), source, None, "", cancel)
            self.assertTrue(report.cancelled)
            report = process_folder([RecipeStep("negative", {})], image_files(source), source, None, "")
            self.assertEqual(len(report.failed), 1)                  # same path as the input
            self.assertEqual(int(load_image(source / "a.png").max()), 0)
        self.assertEqual(output_path(Path("x/photo.JPG"), Path("y"), None, "_p").name, "photo_p.jpg")


if __name__ == "__main__":
    unittest.main()
