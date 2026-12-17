from functools import lru_cache
from pathlib import Path
from typing import List

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables or .env file."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_env: str = Field(default="development")
    app_name: str = Field(default="RetinaAI FastAPI")
    app_version: str = Field(default="1.0.0")
    api_host: str = Field(default="0.0.0.0")
    api_port: int = Field(default=8000)
    log_level: str = Field(default="INFO")

    mongodb_uri: str = Field(default="mongodb://localhost:27017")
    mongodb_db_name: str = Field(default="retinaai")

    allowed_origins: str = Field(
        default="http://localhost:5173,http://127.0.0.1:5173"
    )

    storage_dir: Path = Field(default=Path("./storage"))
    max_upload_size_mb: int = Field(default=15, ge=1, le=100)

    efficientnet_weights_path: Path = Field(
        default=Path("./weights/efficientnet_b3_dr.pth")
    )
    unet_weights_path: Path = Field(default=Path("./weights/unet_lesions.pth"))
    model_device: str = Field(default="auto")
    model_version: str = Field(default="efficientnet-b3-v1.0.0 / unet-lesion-v1.0.0")
    efficientnet_num_classes: int = Field(default=5)
    unet_num_classes: int = Field(default=4)
    gradcam_target_layer: str = Field(default="conv_head")

    @property
    def cors_origins(self) -> List[str]:
        return [
            origin.strip()
            for origin in self.allowed_origins.split(",")
            if origin.strip()
        ]

    @property
    def max_upload_size_bytes(self) -> int:
        return self.max_upload_size_mb * 1024 * 1024

    @property
    def resolved_storage_dir(self) -> Path:
        return self.storage_dir.resolve()


@lru_cache
def get_settings() -> Settings:
    return Settings()
