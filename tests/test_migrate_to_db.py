import contextlib
import io
import json
import sqlite3
import tempfile
import unittest
import uuid
from datetime import datetime, timezone
from pathlib import Path

import database
from database import Job, PasswordReset, PendingSignup, User
from scripts import migrate_to_db
from sqlalchemy import select


class DatabaseMigrationTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.legacy_database = self.root / "users.db"
        self.jobs_directory = self.root / "jobs"
        self.jobs_directory.mkdir()
        self.destination_database = self.root / "datamind.db"
        self.previous_database_url = database.DATABASE_URL
        database.configure_database(
            "sqlite:///" + self.destination_database.as_posix()
        )
        database.create_tables()
        self.owner_id = str(uuid.uuid4())
        self.other_owner_id = str(uuid.uuid4())
        self.job_id = str(uuid.uuid4())
        self._create_legacy_database()
        self._write_job(self.job_id, self.owner_id)

    def tearDown(self):
        database.engine.dispose()
        database.configure_database(self.previous_database_url)
        self.temp_dir.cleanup()

    def _create_legacy_database(self):
        connection = sqlite3.connect(self.legacy_database)
        try:
            connection.executescript(
                """
                CREATE TABLE users (
                    id TEXT PRIMARY KEY,
                    email TEXT UNIQUE NOT NULL,
                    name TEXT NOT NULL,
                    password_hash TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE pending_signups (
                    email TEXT PRIMARY KEY,
                    otp_hash TEXT NOT NULL
                );
                CREATE TABLE password_resets (
                    email TEXT PRIMARY KEY,
                    otp_hash TEXT NOT NULL
                );
                INSERT INTO users VALUES (
                    '""" + self.owner_id + """',
                    'migrate@example.com',
                    'Migrated User',
                    'never-print-this-hash',
                    '2026-01-02T03:04:05'
                );
                INSERT INTO pending_signups VALUES (
                    'pending@example.com', 'signup-otp-hash'
                );
                INSERT INTO password_resets VALUES (
                    'reset@example.com', 'reset-otp-hash'
                );
                """
            )
            connection.commit()
        finally:
            connection.close()

    def _write_job(self, job_id, owner_id):
        value = {
            "id": job_id,
            "owner_id": owner_id,
            "model_id": "local-model",
            "model_name": "Test Model",
            "status": "COMPLETED",
            "progress": 100,
            "created_at": "2026-02-03T04:05:06",
            "completed_at": "2026-02-03T04:06:07+02:00",
            "error_message": None,
            "file_name": "data.zip",
            "options": {"image_size": 640},
            "total_images": 1,
            "summary": {"processed_images": 1},
        }
        file_path = self.jobs_directory / f"{job_id}.json"
        file_path.write_text(json.dumps(value), encoding="utf-8")
        return file_path

    def test_imports_only_users_and_jobs_and_converts_datetimes(self):
        legacy_mtime = self.legacy_database.stat().st_mtime_ns
        job_path = self.jobs_directory / f"{self.job_id}.json"
        original_job_file = job_path.read_bytes()
        source_user = migrate_to_db._read_legacy_users(self.legacy_database)[0]
        source_job = migrate_to_db._read_job(job_path)
        self.assertEqual(source_user.created_at.tzinfo, timezone.utc)
        self.assertEqual(source_job.created_at.tzinfo, timezone.utc)
        self.assertEqual(source_job.completed_at.hour, 2)

        result = migrate_to_db.migrate(
            legacy_database=self.legacy_database,
            jobs_directory=self.jobs_directory,
        )

        self.assertEqual(result.users_inserted, 1)
        self.assertEqual(result.jobs_inserted, 1)
        self.assertEqual(self.legacy_database.stat().st_mtime_ns, legacy_mtime)
        self.assertEqual(job_path.read_bytes(), original_job_file)
        with database.session_scope() as session:
            user = session.get(User, self.owner_id)
            self.assertEqual(user.email, "migrate@example.com")
            self.assertEqual(user.created_at, datetime(2026, 1, 2, 3, 4, 5))
            self.assertIsNone(
                session.get(PendingSignup, "pending@example.com")
            )
            self.assertIsNone(
                session.get(PasswordReset, "reset@example.com")
            )
            job = session.get(Job, self.job_id)
            self.assertEqual(job.created_at, datetime(2026, 2, 3, 4, 5, 6))
            self.assertEqual(job.completed_at, datetime(2026, 2, 3, 2, 6, 7))
            self.assertEqual(job.completed_at.hour, 2)

    def test_dry_run_counts_without_inserting_or_printing_file_contents(self):
        invalid = self.jobs_directory / "invalid.json"
        secret_like_content = "not-json-and-not-for-output"
        invalid.write_text(secret_like_content, encoding="utf-8")
        output = io.StringIO()

        with contextlib.redirect_stdout(output):
            result = migrate_to_db.migrate(
                dry_run=True,
                legacy_database=self.legacy_database,
                jobs_directory=self.jobs_directory,
            )
            migrate_to_db._print_result(result, dry_run=True)

        self.assertEqual(result.users_inserted, 1)
        self.assertEqual(result.jobs_inserted, 1)
        self.assertEqual(result.jobs_invalid, 1)
        self.assertNotIn(secret_like_content, output.getvalue())
        self.assertNotIn(invalid.name, output.getvalue())
        self.assertEqual(len(output.getvalue().splitlines()), 2)
        with database.session_scope() as session:
            self.assertEqual(session.scalars(select(User.id)).all(), [])
            self.assertEqual(session.scalars(select(Job.id)).all(), [])

    def test_second_run_skips_already_imported_records(self):
        migrate_to_db.migrate(
            legacy_database=self.legacy_database,
            jobs_directory=self.jobs_directory,
        )
        second = migrate_to_db.migrate(
            legacy_database=self.legacy_database,
            jobs_directory=self.jobs_directory,
        )

        self.assertEqual(second.users_inserted, 0)
        self.assertEqual(second.users_skipped_existing, 1)
        self.assertEqual(second.jobs_inserted, 0)
        self.assertEqual(second.jobs_skipped_existing, 1)

    def test_invalid_job_json_is_skipped_and_reported_by_filename(self):
        invalid_path = self.jobs_directory / "broken.json"
        invalid_path.write_text('{"private":"not-valid', encoding="utf-8")

        result = migrate_to_db.migrate(
            legacy_database=self.legacy_database,
            jobs_directory=self.jobs_directory,
        )

        self.assertEqual(result.jobs_invalid, 1)
        self.assertEqual(result.invalid_job_files, ("broken.json",))

    def test_job_with_missing_owner_is_skipped_and_reported(self):
        missing_owner_job_id = str(uuid.uuid4())
        missing_owner_path = self._write_job(
            missing_owner_job_id, self.other_owner_id
        )

        result = migrate_to_db.migrate(
            legacy_database=self.legacy_database,
            jobs_directory=self.jobs_directory,
        )

        self.assertEqual(result.jobs_missing_owner, 1)
        self.assertEqual(
            result.missing_owner_job_files, (missing_owner_path.name,)
        )
        with database.session_scope() as session:
            self.assertIsNone(session.get(Job, missing_owner_job_id))


if __name__ == "__main__":
    unittest.main()
