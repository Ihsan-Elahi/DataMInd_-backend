import contextlib
import io
import tempfile
import unittest
import uuid
from datetime import datetime, timezone
from pathlib import Path

import database
from database import Job, User
from scripts import check_db


class CheckDatabaseTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.previous_database_url = database.DATABASE_URL
        database.configure_database(
            "sqlite:///" + (self.root / "check.db").as_posix()
        )
        database.create_tables()

    def tearDown(self):
        database.engine.dispose()
        database.configure_database(self.previous_database_url)
        self.temp_dir.cleanup()

    def test_reports_dialect_select_result_and_record_counts(self):
        user = User(
            id=str(uuid.uuid4()),
            email="check@example.com",
            name="Check User",
            password_hash="not-printed",
            created_at=datetime.now(timezone.utc),
        )
        job = Job(
            id=str(uuid.uuid4()),
            owner_id=user.id,
            status="UPLOADED",
            progress=0,
            created_at=datetime.now(timezone.utc),
            file_name="test.zip",
            options={},
            total_images=0,
        )
        with database.session_scope() as session:
            session.add(user)
            session.flush()
            session.add(job)

        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            exit_code = check_db.check_database()

        self.assertEqual(exit_code, 0)
        self.assertIn("Database dialect: SQLite", output.getvalue())
        self.assertIn("Database server version:", output.getvalue())
        self.assertIn("SELECT 1 result: 1", output.getvalue())
        self.assertIn("Users: 1", output.getvalue())
        self.assertIn("Jobs: 1", output.getvalue())
        self.assertNotIn("not-printed", output.getvalue())

    def test_connection_errors_return_nonzero_without_credentials(self):
        database.configure_database(
            "sqlite:///" + (self.root / "missing" / "check.db").as_posix()
        )
        output = io.StringIO()
        with contextlib.redirect_stderr(output):
            exit_code = check_db.check_database()

        self.assertEqual(exit_code, 1)
        self.assertIn("Database check failed", output.getvalue())
        self.assertNotIn("sqlite://", output.getvalue())


if __name__ == "__main__":
    unittest.main()
