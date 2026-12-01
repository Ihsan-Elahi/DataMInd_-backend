import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import database
from database import Job, User
from sqlalchemy import func, select, text
from sqlalchemy.exc import SQLAlchemyError


def _dialect_label(name: str) -> str:
    labels = {"sqlite": "SQLite", "postgresql": "PostgreSQL"}
    return labels.get(name, name.replace("_", " ").title())


def _format_version(version: tuple | None) -> str:
    if not version:
        return "unavailable"
    return ".".join(str(part) for part in version)


def check_database() -> int:
    try:
        with database.engine.connect() as connection:
            dialect = connection.dialect.name
            server_version = _format_version(
                connection.dialect.server_version_info
            )
            result = connection.execute(text("SELECT 1")).scalar_one()

        with database.SessionLocal() as session:
            user_count = session.scalar(
                select(func.count()).select_from(User)
            )
            job_count = session.scalar(
                select(func.count()).select_from(Job)
            )
    except SQLAlchemyError as error:
        print(
            f"Database check failed ({type(error).__name__}).",
            file=sys.stderr,
        )
        return 1

    print(f"Database dialect: {_dialect_label(dialect)}")
    print(f"Database server version: {server_version}")
    print(f"SELECT 1 result: {result}")
    print(f"Users: {user_count}")
    print(f"Jobs: {job_count}")
    return 0


if __name__ == "__main__":
    raise SystemExit(check_database())
