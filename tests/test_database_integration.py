import io
import tempfile
import unittest
import uuid
import zipfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient
from sqlalchemy import select

import database
import main
from database import Job, PendingSignup, User


class DatabaseIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.temp_path = Path(self.temp_dir.name)
        database.configure_database(
            "sqlite:///" + (self.temp_path / "isolated.db").as_posix()
        )
        self.upload_dir = self.temp_path / "uploads"
        self.results_dir = self.temp_path / "results"
        self.upload_dir.mkdir()
        self.results_dir.mkdir()
        main.UPLOAD_DIR = self.upload_dir
        main.RESULTS_DIR = self.results_dir
        main.MODEL_PATH = self.temp_path / "test-model.pt"
        main.MODEL_PATH.touch()
        main.model = None
        self.yolo_patcher = patch.object(main, "YOLO", return_value=object())
        self.yolo_patcher.start()
        self.client = TestClient(main.app)
        self.client.__enter__()

    def tearDown(self):
        self.client.__exit__(None, None, None)
        self.yolo_patcher.stop()
        main.model = None
        database.engine.dispose()
        database.configure_database(database.DATABASE_URL)
        self.temp_dir.cleanup()

    def add_user(self, email="owner@example.com", password="old-password-123"):
        user = User(
            id=str(uuid.uuid4()),
            email=email,
            name="Test User",
            password_hash=main.bcrypt.hashpw(
                password.encode(), main.bcrypt.gensalt()
            ).decode(),
            created_at=datetime.now(timezone.utc),
        )
        with database.session_scope() as session:
            session.add(user)
        return {
            "id": user.id,
            "email": user.email,
            "name": user.name,
        }

    @staticmethod
    def auth_headers(user):
        token = main.make_session(user)["token"]
        return {"Authorization": f"Bearer {token}"}

    @staticmethod
    def zip_with_image():
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as archive:
            archive.writestr("images/sample.jpg", b"test-image")
        buffer.seek(0)
        return buffer

    def test_signup_request_verify_resend_and_login(self):
        user_email = "signup@example.com"
        sent_codes = []

        with patch.object(
            main, "send_registration_code", side_effect=lambda email, otp: sent_codes.append(otp)
        ):
            request = self.client.post(
                "/api/auth/register/request-otp",
                json={
                    "name": "Signup User",
                    "email": user_email,
                    "password": "signup-password",
                },
            )
            self.assertEqual(request.status_code, 200)
            self.assertEqual(
                request.json(),
                {
                    "status": "verification_required",
                    "email": user_email,
                    "expires_in": main.OTP_MINUTES * 60,
                    "resend_after": main.OTP_RESEND_SECONDS,
                },
            )
            with database.session_scope() as session:
                self.assertIsNone(
                    session.scalar(
                        select(User).where(User.email == user_email)
                    )
                )
                pending = session.get(PendingSignup, user_email)
                pending.last_sent_at = datetime.now(timezone.utc) - timedelta(
                    seconds=main.OTP_RESEND_SECONDS + 1
                )

            resend = self.client.post(
                "/api/auth/register/resend-otp",
                json={"email": user_email},
            )
            self.assertEqual(resend.status_code, 200)
            self.assertEqual(len(sent_codes), 2)

            verify = self.client.post(
                "/api/auth/register/verify-otp",
                json={"email": user_email, "otp": sent_codes[-1]},
            )
            self.assertEqual(verify.status_code, 200)
            self.assertEqual(set(verify.json()), {"token", "user"})
            self.assertEqual(verify.json()["user"]["email"], user_email)

        login = self.client.post(
            "/api/auth/login",
            json={"email": user_email, "password": "signup-password"},
        )
        self.assertEqual(login.status_code, 200)
        self.assertEqual(login.json()["user"]["email"], user_email)

    def test_password_reset_updates_password_without_signing_in(self):
        user = self.add_user(email="reset@example.com")
        code = "246810"

        with patch.object(main, "generate_otp", return_value=code), patch.object(
            main, "send_otp_email"
        ) as send_email:
            response = self.client.post(
                "/api/auth/forgot-password/request-otp",
                json={"email": user["email"]},
            )
            self.assertEqual(response.status_code, 200)
            self.assertEqual(
                response.json()["status"], "code_sent_if_account_exists"
            )
            send_email.assert_called_once_with(
                user["email"], code, purpose="password_reset"
            )

        reset = self.client.post(
            "/api/auth/forgot-password/reset",
            json={
                "email": user["email"],
                "otp": code,
                "new_password": "new-password-123",
            },
        )
        self.assertEqual(reset.status_code, 200)
        self.assertEqual(reset.json(), {"status": "password_updated"})
        self.assertEqual(
            self.client.post(
                "/api/auth/login",
                json={"email": user["email"], "password": "old-password-123"},
            ).status_code,
            401,
        )
        self.assertEqual(
            self.client.post(
                "/api/auth/login",
                json={"email": user["email"], "password": "new-password-123"},
            ).status_code,
            200,
        )

    def test_password_reset_generic_errors_and_attempt_limit(self):
        user = self.add_user(email="errors@example.com")
        code = "135790"

        with patch.object(main, "generate_otp", return_value=code), patch.object(
            main, "send_otp_email"
        ):
            known = self.client.post(
                "/api/auth/forgot-password/request-otp",
                json={"email": user["email"]},
            )
            unknown = self.client.post(
                "/api/auth/forgot-password/request-otp",
                json={"email": "unknown@example.com"},
            )
        self.assertEqual(known.status_code, unknown.status_code)
        self.assertEqual(
            {key: value for key, value in known.json().items() if key != "email"},
            {key: value for key, value in unknown.json().items() if key != "email"},
        )
        self.assertEqual(known.json()["email"], user["email"])
        self.assertEqual(unknown.json()["email"], "unknown@example.com")

        wrong_code = self.client.post(
            "/api/auth/forgot-password/reset",
            json={
                "email": user["email"],
                "otp": "000000",
                "new_password": "new-password-123",
            },
        )
        self.assertEqual(wrong_code.status_code, 400)
        self.assertEqual(
            wrong_code.json()["detail"], main.PASSWORD_RESET_ERROR
        )

        with database.session_scope() as session:
            reset = session.get(database.PasswordReset, user["email"])
            reset.expires_at = datetime.now(timezone.utc) - timedelta(seconds=1)
        expired = self.client.post(
            "/api/auth/forgot-password/reset",
            json={
                "email": user["email"],
                "otp": code,
                "new_password": "new-password-123",
            },
        )
        self.assertEqual(expired.status_code, 400)
        self.assertEqual(expired.json()["detail"], main.PASSWORD_RESET_ERROR)

        with patch.object(main, "generate_otp", return_value=code), patch.object(
            main, "send_otp_email"
        ):
            self.client.post(
                "/api/auth/forgot-password/request-otp",
                json={"email": user["email"]},
            )
        for _ in range(main.OTP_MAX_ATTEMPTS):
            exhausted = self.client.post(
                "/api/auth/forgot-password/reset",
                json={
                    "email": user["email"],
                    "otp": "000000",
                    "new_password": "new-password-123",
                },
            )
            self.assertEqual(exhausted.status_code, 400)
            self.assertEqual(
                exhausted.json()["detail"], main.PASSWORD_RESET_ERROR
            )
        with database.session_scope() as session:
            self.assertIsNone(session.get(database.PasswordReset, user["email"]))

    def test_upload_start_listing_retrieval_ownership_and_delete(self):
        owner = self.add_user()
        other_user = self.add_user(email="other@example.com")
        headers = self.auth_headers(owner)
        other_headers = self.auth_headers(other_user)

        upload = self.client.post(
            "/api/upload",
            headers=headers,
            files={
                "file": (
                    "dataset.zip",
                    self.zip_with_image(),
                    "application/zip",
                )
            },
        )
        self.assertEqual(upload.status_code, 200)
        uploaded_body = upload.json()
        self.assertEqual(
            set(uploaded_body),
            {"job_id", "status", "message", "total_images"},
        )
        job_id = uploaded_body["job_id"]
        job = self.client.get(f"/api/jobs/{job_id}", headers=headers)
        self.assertEqual(job.status_code, 200)
        self.assertEqual(
            set(job.json()),
            {
                "id",
                "owner_id",
                "model_id",
                "model_name",
                "status",
                "progress",
                "created_at",
                "completed_at",
                "error_message",
                "file_name",
                "options",
                "total_images",
                "summary",
            },
        )
        self.assertTrue(job.json()["created_at"].endswith("+00:00"))

        main.model = object()
        started_jobs = []
        with patch.object(
            main, "run_inference_job", side_effect=started_jobs.append
        ):
            started = self.client.post(
                f"/api/jobs/{job_id}/start",
                headers=headers,
                json={"model_id": main.MODEL_ID, "options": {}},
            )
        self.assertEqual(started.status_code, 200)
        self.assertEqual(started.json()["status"], "QUEUED")
        self.assertEqual(started_jobs, [job_id])

        other_job_id = str(uuid.uuid4())
        main.write_job(
            {
                "id": other_job_id,
                "owner_id": other_user["id"],
                "model_id": None,
                "model_name": None,
                "status": "UPLOADED",
                "progress": 0,
                "created_at": main.now_iso(),
                "completed_at": None,
                "error_message": None,
                "file_name": "other.zip",
                "options": {},
                "total_images": 1,
                "summary": None,
            }
        )

        listing = self.client.get("/api/jobs", headers=headers)
        self.assertEqual(listing.status_code, 200)
        self.assertEqual([item["id"] for item in listing.json()], [job_id])
        self.assertEqual(
            self.client.get(
                f"/api/jobs/{other_job_id}", headers=headers
            ).status_code,
            404,
        )
        self.assertEqual(
            self.client.delete(
                f"/api/jobs/{job_id}", headers=headers
            ).status_code,
            409,
        )
        main.update_job(job_id, status="COMPLETED")
        (self.upload_dir / job_id).mkdir(exist_ok=True)
        (self.results_dir / job_id).mkdir(exist_ok=True)
        deleted = self.client.delete(f"/api/jobs/{job_id}", headers=headers)
        self.assertEqual(deleted.status_code, 204)
        self.assertEqual(
            self.client.get(f"/api/jobs/{job_id}", headers=headers).status_code,
            404,
        )
        self.assertFalse((self.upload_dir / job_id).exists())
        self.assertFalse((self.results_dir / job_id).exists())
        self.assertEqual(
            self.client.delete(
                f"/api/jobs/{other_job_id}", headers=other_headers
            ).status_code,
            204,
        )

    def test_mark_stale_jobs_updates_database_rows(self):
        owner = self.add_user()
        for status in ("QUEUED", "PROCESSING", "PACKAGING", "COMPLETED"):
            main.write_job(
                {
                    "id": str(uuid.uuid4()),
                    "owner_id": owner["id"],
                    "model_id": None,
                    "model_name": None,
                    "status": status,
                    "progress": 10,
                    "created_at": main.now_iso(),
                    "completed_at": None,
                    "error_message": None,
                    "file_name": "dataset.zip",
                    "options": {},
                    "total_images": 1,
                    "summary": None,
                }
            )

        main.mark_stale_jobs()
        with database.session_scope() as session:
            jobs = session.query(Job).order_by(Job.status, Job.id).all()
            stale = [job for job in jobs if job.status == "FAILED"]
            completed = [job for job in jobs if job.status == "COMPLETED"]
            self.assertEqual(len(stale), 3)
            self.assertTrue(
                all(
                    job.error_message
                    == "The server restarted before this job finished."
                    for job in stale
                )
            )
            self.assertEqual(len(completed), 1)


if __name__ == "__main__":
    unittest.main()
