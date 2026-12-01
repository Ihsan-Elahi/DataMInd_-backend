import argparse
import json
import sqlite3
import sys
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import database
from database import Job, User
from sqlalchemy import inspect, select
from sqlalchemy.exc import IntegrityError


LEGACY_DATABASE = BACKEND_DIR / "users.db"
LEGACY_JOBS_DIR = BACKEND_DIR / "jobs"


@dataclass(frozen=True)
class MigrationResult:
    source_users: int
    users_inserted: int
    users_skipped_existing: int
    source_job_files: int
    jobs_inserted: int
    jobs_skipped_existing: int
    jobs_invalid: int
    jobs_missing_owner: int
    invalid_job_files: tuple[str, ...]
    missing_owner_job_files: tuple[str, ...]


def parse_iso_datetime(value: str | None) -> datetime | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError("datetime must be an ISO string")
    parsed = datetime.fromisoformat(value)
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _read_legacy_users(path: Path) -> list[User]:
    if not path.is_file():
        raise FileNotFoundError("Legacy users database was not found")

    connection = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
    connection.row_factory = sqlite3.Row
    try:
        rows = connection.execute(
            "SELECT id, email, name, password_hash, created_at FROM users"
        ).fetchall()
    finally:
        connection.close()

    users = []
    for row in rows:
        if not all(
            isinstance(row[field], str) and row[field]
            for field in ("id", "email", "name", "password_hash")
        ):
            raise ValueError("Legacy users table contains an invalid user record")
        created_at = parse_iso_datetime(row["created_at"])
        if created_at is None:
            raise ValueError("Legacy users table contains an invalid creation time")
        users.append(
            User(
                id=row["id"],
                email=row["email"],
                name=row["name"],
                password_hash=row["password_hash"],
                created_at=created_at,
            )
        )
    return users


def _read_job(path: Path) -> Job:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("job record must be an object")

    job_id = value.get("id")
    owner_id = value.get("owner_id")
    status = value.get("status")
    file_name = value.get("file_name")
    if not all(
        isinstance(item, str) and item
        for item in (job_id, owner_id, status, file_name)
    ):
        raise ValueError("job record is missing required fields")

    try:
        job_id = str(uuid.UUID(job_id))
    except ValueError as exc:
        raise ValueError("job record has an invalid id") from exc

    progress = value.get("progress", 0)
    total_images = value.get("total_images", 0)
    if type(progress) is not int or type(total_images) is not int:
        raise ValueError("job record has invalid numeric fields")

    options = value.get("options") or {}
    summary = value.get("summary")
    if not isinstance(options, dict) or (
        summary is not None and not isinstance(summary, dict)
    ):
        raise ValueError("job record has invalid JSON fields")

    created_at = parse_iso_datetime(value.get("created_at"))
    if created_at is None:
        raise ValueError("job record has an invalid creation time")
    completed_at = parse_iso_datetime(value.get("completed_at"))

    optional_strings = {}
    for field in ("model_id", "model_name", "error_message"):
        field_value = value.get(field)
        if field_value is not None and not isinstance(field_value, str):
            raise ValueError("job record has invalid optional fields")
        optional_strings[field] = field_value

    return Job(
        id=job_id,
        owner_id=owner_id,
        model_id=optional_strings["model_id"],
        model_name=optional_strings["model_name"],
        status=status,
        progress=progress,
        created_at=created_at,
        completed_at=completed_at,
        error_message=optional_strings["error_message"],
        file_name=file_name,
        options=options,
        total_images=total_images,
        summary=summary,
    )


def _destination_matches_legacy(path: Path) -> bool:
    engine = database.engine
    if engine.dialect.name != "sqlite":
        return False
    database_path = engine.url.database
    if not database_path or database_path == ":memory:":
        return False
    destination = Path(database_path).resolve()
    legacy = path.resolve()
    if destination == legacy:
        return True
    return destination.exists() and legacy.exists() and destination.samefile(legacy)


def _destination_snapshot(dry_run: bool) -> tuple[set[str], set[str], set[str]]:
    engine = database.engine
    if not dry_run:
        database.create_tables()
    elif engine.dialect.name == "sqlite":
        database_path = engine.url.database
        if (
            database_path
            and database_path != ":memory:"
            and not Path(database_path).exists()
        ):
            return set(), set(), set()

    table_names = set(inspect(engine).get_table_names())
    with database.session_scope() as session:
        user_ids = (
            set(session.scalars(select(User.id)))
            if "users" in table_names
            else set()
        )
        user_emails = (
            set(session.scalars(select(User.email)))
            if "users" in table_names
            else set()
        )
        job_ids = (
            set(session.scalars(select(Job.id)))
            if "jobs" in table_names
            else set()
        )
    return user_ids, user_emails, job_ids


def migrate(
    *,
    dry_run: bool = False,
    legacy_database: Path = LEGACY_DATABASE,
    jobs_directory: Path = LEGACY_JOBS_DIR,
) -> MigrationResult:
    legacy_database = Path(legacy_database)
    jobs_directory = Path(jobs_directory)
    if _destination_matches_legacy(legacy_database):
        raise ValueError("Destination database must not be users.db")

    users = _read_legacy_users(legacy_database)
    job_files = sorted(jobs_directory.glob("*.json"))
    jobs = []
    invalid_job_files = []
    for path in job_files:
        try:
            jobs.append((path.name, _read_job(path)))
        except (json.JSONDecodeError, UnicodeDecodeError, ValueError):
            invalid_job_files.append(path.name)

    user_ids, user_emails, job_ids = _destination_snapshot(dry_run)
    users_to_insert = []
    available_user_ids = set(user_ids)
    users_skipped_existing = 0
    for user in users:
        if user.id in user_ids or user.email in user_emails:
            users_skipped_existing += 1
            if user.id in user_ids:
                available_user_ids.add(user.id)
            continue
        users_to_insert.append(user)
        available_user_ids.add(user.id)
        user_ids.add(user.id)
        user_emails.add(user.email)

    jobs_to_insert = []
    jobs_skipped_existing = 0
    jobs_missing_owner = []
    for file_name, job in jobs:
        if job.id in job_ids:
            jobs_skipped_existing += 1
        elif job.owner_id not in available_user_ids:
            jobs_missing_owner.append(file_name)
        else:
            jobs_to_insert.append(job)
            job_ids.add(job.id)

    if not dry_run:
        try:
            with database.session_scope() as session:
                session.add_all(users_to_insert)
                session.flush()
                session.add_all(jobs_to_insert)
        except IntegrityError:
            raise RuntimeError(
                "Migration stopped because destination constraints were violated"
            ) from None

    return MigrationResult(
        source_users=len(users),
        users_inserted=len(users_to_insert),
        users_skipped_existing=users_skipped_existing,
        source_job_files=len(job_files),
        jobs_inserted=len(jobs_to_insert),
        jobs_skipped_existing=jobs_skipped_existing,
        jobs_invalid=len(invalid_job_files),
        jobs_missing_owner=len(jobs_missing_owner),
        invalid_job_files=tuple(invalid_job_files),
        missing_owner_job_files=tuple(jobs_missing_owner),
    )


def _print_result(result: MigrationResult, dry_run: bool) -> None:
    prefix = "would " if dry_run else ""
    print(f"Users: source={result.source_users}, {prefix}insert={result.users_inserted}, skipped_existing={result.users_skipped_existing}")
    print(
        f"Jobs: source_files={result.source_job_files}, "
        f"{prefix}insert={result.jobs_inserted}, "
        f"skipped_existing={result.jobs_skipped_existing}, "
        f"invalid={result.jobs_invalid}, "
        f"missing_owner={result.jobs_missing_owner}"
    )
    if not dry_run:
        for file_name in result.invalid_job_files:
            print(f"Skipped invalid job JSON: {file_name}")
        for file_name in result.missing_owner_job_files:
            print(f"Skipped job with missing owner: {file_name}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Import legacy users and job records into DATABASE_URL."
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print migration counts without inserting records.",
    )
    args = parser.parse_args(argv)
    result = migrate(dry_run=args.dry_run)
    _print_result(result, args.dry_run)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
