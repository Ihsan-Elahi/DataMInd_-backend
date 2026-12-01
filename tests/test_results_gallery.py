import io
import json
import tempfile
import unittest
import uuid
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient
from PIL import Image

import database
import main
from database import User


class ResultsGalleryTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.temp_path = Path(self.temp_dir.name)
        database.configure_database(
            "sqlite:///" + (self.temp_path / "isolated.db").as_posix()
        )
        self.original_upload_dir = main.UPLOAD_DIR
        self.original_results_dir = main.RESULTS_DIR
        self.original_model_path = main.MODEL_PATH
        main.UPLOAD_DIR = self.temp_path / "uploads"
        main.RESULTS_DIR = self.temp_path / "results"
        main.UPLOAD_DIR.mkdir()
        main.RESULTS_DIR.mkdir()
        main.MODEL_PATH = self.temp_path / "test-model.pt"
        main.MODEL_PATH.touch()
        main.model = None
        self.yolo_patcher = patch.object(main, "YOLO", return_value=object())
        self.yolo_patcher.start()
        self.client = TestClient(main.app)
        self.client.__enter__()
        self.owner = self.add_user("owner@example.com")
        self.other_user = self.add_user("other@example.com")
        self.job_id = str(uuid.uuid4())
        self.results_path = main.RESULTS_DIR / self.job_id
        self.annotated_path = self.results_path / "annotated_images"
        self.annotated_path.mkdir(parents=True)
        main.write_job(
            {
                "id": self.job_id,
                "owner_id": self.owner["id"],
                "model_id": "local-map89",
                "model_name": "Test model",
                "status": "COMPLETED",
                "progress": 100,
                "created_at": datetime.now(timezone.utc).isoformat(),
                "completed_at": datetime.now(timezone.utc).isoformat(),
                "file_name": "dataset.zip",
                "options": {},
                "total_images": 25,
                "summary": {},
            }
        )
        self.predictions = self.make_predictions()
        (self.results_path / "predictions.json").write_text(
            json.dumps(self.predictions), encoding="utf-8"
        )

    def tearDown(self):
        self.client.__exit__(None, None, None)
        self.yolo_patcher.stop()
        main.model = None
        main.UPLOAD_DIR = self.original_upload_dir
        main.RESULTS_DIR = self.original_results_dir
        main.MODEL_PATH = self.original_model_path
        database.engine.dispose()
        database.configure_database(database.DATABASE_URL)
        self.temp_dir.cleanup()

    def add_user(self, email):
        user = User(
            id=str(uuid.uuid4()),
            email=email,
            name="Gallery User",
            password_hash="test-hash",
            created_at=datetime.now(timezone.utc),
        )
        with database.session_scope() as session:
            session.add(user)
        return {"id": user.id, "email": user.email, "name": user.name}

    @staticmethod
    def auth_headers(user):
        token = main.make_session(user)["token"]
        return {"Authorization": f"Bearer {token}"}

    @staticmethod
    def image_bytes():
        buffer = io.BytesIO()
        Image.new("RGB", (640, 480), "purple").save(buffer, format="JPEG")
        return buffer.getvalue()

    def make_predictions(self):
        predictions = []
        image_bytes = self.image_bytes()
        for index in range(1, 26):
            filename = f"image-{index:02d}.jpg"
            if index == 1:
                detections = [
                    {
                        "class_id": 0,
                        "class_name": "cat",
                        "confidence": 0.91,
                        "box": [1.0, 2.0, 30.0, 40.0],
                    }
                ]
                record = {"image": f"dataset/{filename}", "detections": detections}
            elif index == 3:
                record = {
                    "image": f"dataset/{filename}",
                    "detections": [],
                    "error": "Could not process image",
                }
            else:
                record = {"image": f"dataset/{filename}", "detections": []}
            predictions.append(record)
            if index != 3:
                (self.annotated_path / f"{index:05d}_{filename}").write_bytes(
                    image_bytes
                )
        return predictions

    def test_gallery_paginates_results(self):
        response = self.client.get(
            f"/api/jobs/{self.job_id}/gallery?page=2&limit=10",
            headers=self.auth_headers(self.owner),
        )
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["total"], 25)
        self.assertEqual(data["page"], 2)
        self.assertEqual(data["limit"], 10)
        self.assertEqual(data["pages"], 3)
        self.assertEqual(len(data["items"]), 10)
        self.assertEqual(data["items"][0]["filename"], "image-11.jpg")

    def test_gallery_filters_and_filename_search(self):
        headers = self.auth_headers(self.owner)
        cases = [
            ("with_detections", 1, "image-01.jpg"),
            ("no_detections", 23, "image-02.jpg"),
            ("failed", 1, "image-03.jpg"),
        ]
        for filter_name, total, expected_filename in cases:
            with self.subTest(filter=filter_name):
                response = self.client.get(
                    f"/api/jobs/{self.job_id}/gallery?filter={filter_name}",
                    headers=headers,
                )
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.json()["total"], total)
                self.assertEqual(
                    response.json()["items"][0]["filename"], expected_filename
                )

        search = self.client.get(
            f"/api/jobs/{self.job_id}/gallery?search=IMAGE-20",
            headers=headers,
        )
        self.assertEqual(search.status_code, 200)
        self.assertEqual(search.json()["total"], 1)
        self.assertEqual(search.json()["items"][0]["filename"], "image-20.jpg")

    def test_gallery_requires_authentication_and_job_ownership(self):
        unauthenticated = self.client.get(
            f"/api/jobs/{self.job_id}/gallery"
        )
        self.assertEqual(unauthenticated.status_code, 401)

        other_user_request = self.client.get(
            f"/api/jobs/{self.job_id}/gallery",
            headers=self.auth_headers(self.other_user),
        )
        self.assertEqual(other_user_request.status_code, 404)

    def test_gallery_is_unavailable_until_job_completes(self):
        main.update_job(self.job_id, status="PROCESSING")
        response = self.client.get(
            f"/api/jobs/{self.job_id}/gallery",
            headers=self.auth_headers(self.owner),
        )
        self.assertEqual(response.status_code, 409)

    def test_image_endpoint_is_scoped_and_handles_missing_images(self):
        headers = self.auth_headers(self.owner)
        thumbnail = self.client.get(
            f"/api/jobs/{self.job_id}/gallery/images/1?size=thumbnail",
            headers=headers,
        )
        self.assertEqual(thumbnail.status_code, 200)
        self.assertEqual(thumbnail.headers["content-type"], "image/jpeg")

        full_image = self.client.get(
            f"/api/jobs/{self.job_id}/gallery/images/1?size=full",
            headers=headers,
        )
        self.assertEqual(full_image.status_code, 200)
        self.assertEqual(full_image.content, (self.annotated_path / "00001_image-01.jpg").read_bytes())

        missing_image = self.client.get(
            f"/api/jobs/{self.job_id}/gallery/images/3?size=full",
            headers=headers,
        )
        self.assertEqual(missing_image.status_code, 404)

        other_user_image = self.client.get(
            f"/api/jobs/{self.job_id}/gallery/images/1?size=full",
            headers=self.auth_headers(self.other_user),
        )
        self.assertEqual(other_user_image.status_code, 404)

        traversal = self.client.get(
            f"/api/jobs/{self.job_id}/gallery/images/../../outside.jpg",
            headers=headers,
        )
        self.assertNotEqual(traversal.status_code, 200)

        invalid_size = self.client.get(
            f"/api/jobs/{self.job_id}/gallery/images/1?size=../../outside",
            headers=headers,
        )
        self.assertEqual(invalid_size.status_code, 422)


if __name__ == "__main__":
    unittest.main()
