"""
SQLite database connection and initialization.
"""

import sqlite3

from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from backend.config import settings
from backend.database.models import SCHEMA


def get_connection(
    db_path: str | Path | None = None,
) -> sqlite3.Connection:
    """
    Create and return a SQLite connection.
    """

    database_path = Path(db_path or settings.database_path)

    database_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    connection = sqlite3.connect(
        str(database_path),
        timeout=30,
    )

    connection.row_factory = sqlite3.Row

    connection.execute("PRAGMA foreign_keys = ON")
    connection.execute("PRAGMA busy_timeout = 30000")

    return connection


@contextmanager
def get_db(
    db_path: str | Path | None = None,
) -> Iterator[sqlite3.Connection]:
    """
    Provide a transactional database connection.

    Automatically commits on success and rolls back on failure.
    """

    connection = get_connection(db_path)

    try:
        yield connection
        connection.commit()

    except Exception:
        connection.rollback()
        raise

    finally:
        connection.close()


def initialize_database(
    db_path: str | Path | None = None,
) -> Path:
    """
    Initialize all database tables and indexes.

    Safe to execute multiple times.
    """

    database_path = Path(db_path or settings.database_path)

    database_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    connection = get_connection(database_path)

    try:
        connection.execute("PRAGMA journal_mode = WAL")

        for statement in SCHEMA:
            connection.execute(statement)

        connection.commit()

    except Exception:
        connection.rollback()
        raise

    finally:
        connection.close()

    return database_path


def check_database_connection(
    db_path: str | Path | None = None,
) -> bool:
    """
    Check database connectivity.
    """

    try:
        with get_db(db_path) as connection:
            result = connection.execute(
                "SELECT 1"
            ).fetchone()

            return result[0] == 1

    except sqlite3.Error:
        return False


def get_database_tables(
    db_path: str | Path | None = None,
) -> list[str]:
    """
    Return all application table names.
    """

    with get_db(db_path) as connection:
        rows = connection.execute(
            """
            SELECT name
            FROM sqlite_master
            WHERE type = 'table'
              AND name NOT LIKE 'sqlite_%'
            ORDER BY name
            """
        ).fetchall()

        return [row["name"] for row in rows]
