from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


PROJECT_ROOT = Path(__file__).resolve().parent.parent
ENV_FILE = PROJECT_ROOT / ".env"


class Settings(BaseSettings):

    model_config = SettingsConfigDict(
        env_file=ENV_FILE,
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # Application
    app_name: str = "Wedding Album AI"
    app_version: str = "1.0.0"
    app_env: str = "development"
    debug: bool = True

    # API
    host: str = "127.0.0.1"
    port: int = Field(default=8000, ge=1, le=65535)
    api_v1_prefix: str = "/api/v1"

    # CORS
    cors_origins: list[str] = Field(
        default_factory=lambda: [
            "http://localhost:5173",
            "http://127.0.0.1:5173",
        ]
    )

    # Project paths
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

    # Database
    database_path: Path = (
        PROJECT_ROOT / "backend" / "database" / "wedding_album.db"
    )

    # Image processing
    max_upload_size_mb: int = Field(default=500, gt=0)

    allowed_image_extensions: list[str] = Field(
        default_factory=lambda: [
            ".jpg",
            ".jpeg",
            ".png",
            ".webp",
        ]
    )

    max_image_pixels: int = Field(
        default=80_000_000,
        gt=0,
    )

    # Face recognition
    face_embedding_dimension: int = Field(
        default=512,
        gt=0,
    )

    face_detection_model: str = "scrfd"
    face_recognition_model: str = "arcface"

    # SCRFD configuration
    scrfd_model_name: str = "scrfd_500m_kps"

    scrfd_model_path: Path = (
        PROJECT_ROOT
        / "backend"
        / "models"
        / "scrfd_500m_kps.onnx"
    )

    scrfd_input_width: int = Field(default=640, gt=0)
    scrfd_input_height: int = Field(default=640, gt=0)

    scrfd_score_threshold: float = Field(
        default=0.50,
        ge=0.0,
        le=1.0,
    )

    scrfd_nms_threshold: float = Field(
        default=0.40,
        ge=0.0,
        le=1.0,
    )

    scrfd_cpu_threads: int = Field(default=4, gt=0)

    # SCRFD preprocessing
    scrfd_pixel_mean: float = 127.5

    scrfd_pixel_std: float = Field(
        default=128.0,
        gt=0,
    )

    scrfd_padding_value: int = Field(
        default=0,
        ge=0,
        le=255,
    )

    # ArcFace configuration
    arcface_model_name: str = "arcface_r100"

    arcface_model_path: Path = (
        PROJECT_ROOT
        / "backend"
        / "models"
        / "arcface_r100.onnx"
    )

    arcface_input_width: int = Field(
        default=112,
        gt=0,
    )

    arcface_input_height: int = Field(
        default=112,
        gt=0,
    )

    arcface_embedding_dimension: int = Field(
        default=512,
        gt=0,
    )

    arcface_cpu_threads: int = Field(
        default=4,
        gt=0,
    )

    # ArcFace preprocessing
    arcface_color_order: str = "BGR"

    arcface_pixel_mean: float = 127.5

    arcface_pixel_std: float = Field(
        default=127.5,
        gt=0,
    )

    # CPU configuration
    inference_device: str = "cpu"

    cpu_threads: int = Field(default=4, gt=0)

    # Logging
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


settings = Settings()


def ensure_storage_directories() -> None:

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