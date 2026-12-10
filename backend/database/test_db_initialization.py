import sqlite3
import tempfile
import unittest

from pathlib import Path

from backend.database.db import (
    get_db,
    initialize_database,
    check_database_connection,
    get_database_tables,
)


class DatabaseInitializationTests(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()

        self.db_path = (
            Path(self.temp_dir.name) / "test_database.db"
        )

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_database_initialization(self):
        result = initialize_database(self.db_path)

        self.assertEqual(result, self.db_path)
        self.assertTrue(self.db_path.exists())

    def test_required_tables_created(self):
        initialize_database(self.db_path)

        tables = get_database_tables(self.db_path)

        expected = {
            "albums",
            "photos",
            "people",
            "faces",
            "photo_people",
        }

        self.assertTrue(expected.issubset(set(tables)))

    def test_initialization_is_idempotent(self):
        initialize_database(self.db_path)
        initialize_database(self.db_path)

        tables = get_database_tables(self.db_path)

        self.assertEqual(len(tables), 5)

    def test_database_connection(self):
        initialize_database(self.db_path)

        self.assertTrue(
            check_database_connection(self.db_path)
        )

    def test_album_and_photo_insertion(self):
        initialize_database(self.db_path)

        with get_db(self.db_path) as connection:

            cursor = connection.execute(
                """
                INSERT INTO albums (name)
                VALUES (?)
                """,
                ("Test Wedding",),
            )

            album_id = cursor.lastrowid

            connection.execute(
                """
                INSERT INTO photos (
                    album_id,
                    filename,
                    original_path
                )
                VALUES (?, ?, ?)
                """,
                (
                    album_id,
                    "photo1.jpg",
                    "uploads/photo1.jpg",
                ),
            )

            photo = connection.execute(
                """
                SELECT * FROM photos
                WHERE album_id = ?
                """,
                (album_id,),
            ).fetchone()

            self.assertEqual(photo["filename"], "photo1.jpg")

    def test_foreign_key_enforcement(self):
        initialize_database(self.db_path)

        with self.assertRaises(sqlite3.IntegrityError):
            with get_db(self.db_path) as connection:
                connection.execute(
                    """
                    INSERT INTO photos (
                        album_id,
                        filename,
                        original_path
                    )
                    VALUES (?, ?, ?)
                    """,
                    (
                        9999,
                        "invalid.jpg",
                        "uploads/invalid.jpg",
                    ),
                )

    def test_cascade_delete(self):
        initialize_database(self.db_path)

        with get_db(self.db_path) as connection:

            cursor = connection.execute(
                "INSERT INTO albums (name) VALUES (?)",
                ("Delete Test",),
            )

            album_id = cursor.lastrowid

            connection.execute(
                """
                INSERT INTO photos (
                    album_id,
                    filename,
                    original_path
                )
                VALUES (?, ?, ?)
                """,
                (
                    album_id,
                    "test.jpg",
                    "uploads/test.jpg",
                ),
            )

            connection.execute(
                "DELETE FROM albums WHERE id = ?",
                (album_id,),
            )

            count = connection.execute(
                "SELECT COUNT(*) FROM photos WHERE album_id = ?",
                (album_id,),
            ).fetchone()[0]

            self.assertEqual(count, 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
