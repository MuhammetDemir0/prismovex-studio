import csv
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import make_samples
from analysis import AnalysisSettings, Calibration
from batch import InspectJob, MeasureJob, process_folder, image_files
from document import RecipeStep
from engine import save_image
from inspection import InspectionSettings


def read_csv(path: Path) -> list[dict[str, str]]:
    with open(path, encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


class BatchReportTests(unittest.TestCase):
    def test_measurement_batch_writes_summary_objects_and_html(self):
        with tempfile.TemporaryDirectory() as folder:
            source, target = Path(folder) / "in", Path(folder) / "out"
            source.mkdir()
            for count in (1, 3):
                image = np.zeros((120, 200), np.uint8)
                for index in range(count):
                    cv2.circle(image, (30 + index * 60, 60), 15, 255, -1)
                save_image(source / f"plate_{count}.png", image)
            (source / "broken.png").write_bytes(b"not an image")
            job = MeasureJob(AnalysisSettings(min_area=10), Calibration(0.1, "mm"))
            report = process_folder([RecipeStep("gaussian", {"kernel": 3, "sigma": 0.0})], image_files(source), target,
                                    ".png", "_p", measure_job=job, write_report=True)
            self.assertEqual(sorted(path.name for path in report.report_files), ["objects.csv", "report.html", "summary.csv"])
            summary = read_csv(target / "summary.csv")
            self.assertEqual([row["file"] for row in summary], ["broken.png", "plate_1.png", "plate_3.png"])
            self.assertEqual([row["objects"] for row in summary], ["", "1", "3"])
            self.assertEqual(summary[0]["status"], "error")
            self.assertIn("mean_area_mm2", summary[0])
            objects = read_csv(target / "objects.csv")
            self.assertEqual(len(objects), 4)
            self.assertEqual({row["file"] for row in objects}, {"plate_1.png", "plate_3.png"})
            self.assertIn("area_mm2", objects[0])
            page = (target / "report.html").read_text(encoding="utf-8")
            self.assertIn("data:image/png;base64,", page)
            self.assertIn("plate_3.png", page)
            self.assertIn("1 px = 0.1 mm", page)

    def test_inspection_batch_reports_verdicts_without_saving_images(self):
        with tempfile.TemporaryDirectory() as folder:
            source, target = Path(folder) / "lot", Path(folder) / "report"
            source.mkdir()
            save_image(source / "a_good.png", make_samples.part(displaced=True))
            save_image(source / "b_bad.png", make_samples.part(defective=True, displaced=True))
            job = InspectJob(make_samples.part(), InspectionSettings(), Calibration(), reference_name="golden.png")
            report = process_folder([], image_files(source), target, None, "", inspect_job=job,
                                    save_images=False, write_report=True, language="tr")
            self.assertEqual(report.written, [])
            rows = read_csv(target / "summary.csv")
            self.assertEqual([row["verdict"] for row in rows], ["PASS", "FAIL"])
            self.assertEqual(rows[1]["defects"], "3")
            page = (target / "report.html").read_text(encoding="utf-8")
            self.assertIn("Geçme oranı", page)                       # Turkish report
            self.assertIn("50% (1/2)", page)
            self.assertFalse((target / "objects.csv").exists())


if __name__ == "__main__":
    unittest.main()
