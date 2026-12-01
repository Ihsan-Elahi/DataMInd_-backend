import json
import tempfile
import unittest
import zipfile
from pathlib import Path

import main


class ResultZipTests(unittest.TestCase):
    def test_result_zip_adds_readme_and_preserves_existing_entries(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            out_dir = Path(temporary_directory)
            annotated_dir = out_dir / "annotated_images"
            annotated_dir.mkdir()
            annotated_image = annotated_dir / "00001_sample.jpg"
            annotated_image.write_bytes(b"temporary annotated image fixture")

            predictions = [
                {
                    "image": "images/sample.jpg",
                    "detections": [
                        {
                            "class_id": 2,
                            "class_name": "vehicle",
                            "confidence": 0.8765,
                            "box": [1.25, 2.5, 30.75, 40.0],
                        }
                    ],
                }
            ]
            summary = {
                "job_id": "job-fixture",
                "model": "Project Model",
                "options": {
                    "confidence_threshold": 0.35,
                    "image_size": 1280,
                },
                "total_images": 1,
                "processed_images": 1,
                "failed_images": 0,
                "images_with_detections": 1,
                "total_detections": 1,
                "class_counts": {"vehicle": 1},
            }
            manifest = {
                "job_id": "job-fixture",
                "model_id": "local-map89",
                "created_at": "2026-01-01T00:00:00+00:00",
                "generated_at": "2026-01-01T00:01:00+00:00",
                "files": [
                    "results/predictions.json",
                    "report/summary.json",
                    "results/annotated_images/00001_sample.jpg",
                ],
            }
            existing_files = {
                out_dir / "predictions.json": json.dumps(predictions).encode(),
                out_dir / "summary.json": json.dumps(summary).encode(),
                out_dir / "manifest.json": json.dumps(manifest).encode(),
            }
            for path, content in existing_files.items():
                path.write_bytes(content)

            main.package_result_zip(
                out_dir,
                {"options": summary["options"]},
                [annotated_image],
                summary,
            )
            self.assertFalse((out_dir / "README.md").exists())

            expected_entries = {
                "results/predictions.json",
                "report/summary.json",
                "manifest.json",
                "results/annotated_images/00001_sample.jpg",
                "README.md",
            }
            with zipfile.ZipFile(out_dir / "result.zip") as archive:
                self.assertEqual(set(archive.namelist()), expected_entries)
                self.assertIsNone(archive.testzip())
                for archive_path, source_path in (
                    ("results/predictions.json", out_dir / "predictions.json"),
                    ("report/summary.json", out_dir / "summary.json"),
                    ("manifest.json", out_dir / "manifest.json"),
                    (
                        "results/annotated_images/00001_sample.jpg",
                        annotated_image,
                    ),
                ):
                    self.assertEqual(
                        archive.read(archive_path), source_path.read_bytes()
                    )

                readme = archive.read("README.md").decode("utf-8")
                self.assertTrue(readme.strip())
                for expected_text in (
                    "results/predictions.json",
                    "report/summary.json",
                    "manifest.json",
                    "results/annotated_images/",
                    "`image`",
                    "`detections`",
                    "`class_id`",
                    "`class_name`",
                    "`confidence`",
                    "`box`",
                    "`error`",
                    "`model_id`",
                    "`created_at`",
                    "`generated_at`",
                    "`files`",
                    "`job_id`",
                    "`model`",
                    "`options`",
                    "`total_images`",
                    "`processed_images`",
                    "`failed_images`",
                    "`images_with_detections`",
                    "`total_detections`",
                    "`class_counts`",
                    "Confidence threshold (`confidence_threshold`): `0.35`",
                    "Image size (`image_size`): `1280`",
                ):
                    self.assertIn(expected_text, readme)


if __name__ == "__main__":
    unittest.main()
