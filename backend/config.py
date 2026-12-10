from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


# Project directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Environment file
ENV_FILE = PROJECT_ROOT / ".env"


class Settings(BaseSettings):
    """
    Centralized configuration for Wedding Album AI.

    Values can be overridden through environment variables
    or the project's root .env file.
    """

    model_config = SettingsConfigDict(
        env_file=ENV_FILE,
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # --------------------------------------
    # Application
    # --------------------------------------

    app_name: str = "Wedding Album AI"
    app_version: str = "1.0.0"
    app_env: str = "development"
    debug: bool = True

    # --------------------------------------
    # API Server
    # --------------------------------------

    host: str = "127.0.0.1"
    port: int = Field(default=8000, ge=1, le=65535)
    api_v1_prefix: str = "/api/v1"

    # --------------------------------------
    # CORS
    # --------------------------------------

    cors_origins: list[str] = Field(
        default_factory=lambda: [
            "http://localhost:5173",
            "http://127.0.0.1:5173",
        ]
    )

    # --------------------------------------
    # Storage Directories
    # --------------------------------------

    project_root: Path = PROJECT_ROOT

    backend_dir: Path = PROJECT_ROOT / "backend"

    upload_dir: Path = PROJECT_ROOT / "backend" / "uploads"

    data_dir: Path = PROJECT_ROOT / "backend" / "data"

    face_crops_dir: Path = (
        PROJECT_ROOT / "backend" / "data" / "face_crops"
    )

    thumbnails_dir: Path = (
        PROJECT_ROOT / "backend" / "data" / "thumbnails"
    )

    model_dir: Path = PROJECT_ROOT / "backend" / "models"

    # --------------------------------------
    # Database
    # --------------------------------------

    database_path: Path = (
        PROJECT_ROOT / "backend" / "database" / "wedding_album.db"
    )

    # --------------------------------------
    # Image Processing
    # --------------------------------------

    max_upload_size_mb: int = Field(default=500, gt=0)

    allowed_image_extensions: list[str] = Field(
        default_factory=lambda: [
            ".jpg",
            ".jpeg",
            ".png",
            ".webp",
        ]
    )

    # --------------------------------------
    # Face Recognition
    # --------------------------------------

    face_embedding_dimension: int = 512

    face_detection_model: str = "scrfd"

    face_recognition_model: str = "arcface"

    # --------------------------------------
    # CPU Configuration
    # --------------------------------------

    inference_device: str = "cpu"

    cpu_threads: int = Field(default=4, gt=0)

    # --------------------------------------
    # Logging
    # --------------------------------------

    log_level: str = "INFO"

    @property
    def max_upload_size_bytes(self) -> int:
        return self.max_upload_size_mb * 1024 * 1024

    @property
    def is_development(self) -> bool:
        return self.app_env.lower() == "development"

    @property
    def is_production(self) -> bool:
        return self.app_env.lower() == "production"


# Application-wide settings instance
settings = Settings()


def ensure_storage_directories() -> None:
    """
    Create required storage directories when explicitly called.
    """

    directories = [
        settings.upload_dir,
        settings.data_dir,
        settings.face_crops_dir,
        settings.thumbnails_dir,
        settings.model_dir,
        settings.database_path.parent,
    ]

    for directory in directories:
        directory.mkdir(parents=True, exist_ok=True)
