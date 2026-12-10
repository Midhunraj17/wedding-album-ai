"""
Database schema definitions for Wedding Album AI.
"""

SCHEMA = (

    """
    CREATE TABLE IF NOT EXISTS albums (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        name TEXT NOT NULL,
        description TEXT,
        total_photos INTEGER NOT NULL DEFAULT 0,
        total_faces INTEGER NOT NULL DEFAULT 0,
        total_people INTEGER NOT NULL DEFAULT 0,
        status TEXT NOT NULL DEFAULT 'created'
            CHECK(status IN (
                'created',
                'uploaded',
                'processing',
                'completed',
                'failed'
            )),
        created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
        updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
    )
    """,

    """
    CREATE TABLE IF NOT EXISTS photos (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        album_id INTEGER NOT NULL,
        filename TEXT NOT NULL,
        original_path TEXT NOT NULL,
        thumbnail_path TEXT,
        file_size INTEGER,
        width INTEGER,
        height INTEGER,
        format TEXT,
        processing_status TEXT NOT NULL DEFAULT 'pending'
            CHECK(processing_status IN (
                'pending',
                'processing',
                'completed',
                'failed'
            )),
        created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,

        FOREIGN KEY (album_id)
            REFERENCES albums(id)
            ON DELETE CASCADE,

        UNIQUE(album_id, original_path)
    )
    """,

    """
    CREATE TABLE IF NOT EXISTS people (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        album_id INTEGER NOT NULL,
        name TEXT,
        representative_face_id INTEGER,
        total_appearances INTEGER NOT NULL DEFAULT 0,
        cluster_status TEXT NOT NULL DEFAULT 'active'
            CHECK(cluster_status IN (
                'active',
                'merged',
                'archived'
            )),
        created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
        updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,

        FOREIGN KEY (album_id)
            REFERENCES albums(id)
            ON DELETE CASCADE
    )
    """,

    """
    CREATE TABLE IF NOT EXISTS faces (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        photo_id INTEGER NOT NULL,
        person_id INTEGER,
        face_crop_path TEXT,

        bbox_x REAL NOT NULL,
        bbox_y REAL NOT NULL,
        bbox_width REAL NOT NULL,
        bbox_height REAL NOT NULL,

        landmarks TEXT,
        quality_score REAL,

        embedding BLOB,
        embedding_dimension INTEGER DEFAULT 512,

        detection_confidence REAL,

        created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,

        FOREIGN KEY (photo_id)
            REFERENCES photos(id)
            ON DELETE CASCADE,

        FOREIGN KEY (person_id)
            REFERENCES people(id)
            ON DELETE SET NULL
    )
    """,

    """
    CREATE TABLE IF NOT EXISTS photo_people (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        photo_id INTEGER NOT NULL,
        person_id INTEGER NOT NULL,
        face_count INTEGER NOT NULL DEFAULT 1,
        created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,

        FOREIGN KEY (photo_id)
            REFERENCES photos(id)
            ON DELETE CASCADE,

        FOREIGN KEY (person_id)
            REFERENCES people(id)
            ON DELETE CASCADE,

        UNIQUE(photo_id, person_id)
    )
    """,

    # Indexes for frequently queried columns

    """
    CREATE INDEX IF NOT EXISTS idx_photos_album_id
    ON photos(album_id)
    """,

    """
    CREATE INDEX IF NOT EXISTS idx_faces_photo_id
    ON faces(photo_id)
    """,

    """
    CREATE INDEX IF NOT EXISTS idx_faces_person_id
    ON faces(person_id)
    """,

    """
    CREATE INDEX IF NOT EXISTS idx_people_album_id
    ON people(album_id)
    """,

    """
    CREATE INDEX IF NOT EXISTS idx_photo_people_person_id
    ON photo_people(person_id)
    """,

    """
    CREATE INDEX IF NOT EXISTS idx_photo_people_photo_id
    ON photo_people(photo_id)
    """,

    """
    CREATE INDEX IF NOT EXISTS idx_photos_processing_status
    ON photos(processing_status)
    """,

    """
    CREATE INDEX IF NOT EXISTS idx_albums_status
    ON albums(status)
    """,
)
