"""Application configuration loaded from environment variables and .env."""

from functools import lru_cache
from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings for A.I.V.E.R.A. local-first daemon."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    aivera_env: str = "development"
    aivera_host: str = "127.0.0.1"
    aivera_port: int = 8000
    aivera_data_dir: Path = Path("Data_Center")

    # Free Cloud Tier Keys (Stage 1: $0.00)
    gemini_api_key: str = ""
    groq_api_key: str = ""
    tavily_api_key: str = ""

    # Configurable Provider-Agnostic Model Routing (LiteLLM)
    aivera_primary_model: str = "groq/qwen/qwen3.8-27b"
    aivera_secondary_model: str = "gemini/gemma-4-31b-it"
    aivera_fallback_model: str = "gemini/gemini-flash-latest"
    aivera_max_tokens: int = 1024
    aivera_working_memory_turns: int = 15

    # Optional Gmail App Password (Phase 2)
    gmail_address: str = ""
    gmail_app_password: str = ""

    @property
    def database_dir(self) -> Path:
        """Directory for local SQLite WAL databases."""
        return self.aivera_data_dir / "database"

    @property
    def models_dir(self) -> Path:
        """Directory for local CPU ML models, embeddings, and biometric weights."""
        return self.aivera_data_dir / "models"

    @property
    def datasets_dir(self) -> Path:
        """Directory for secret-scrubbed Banglish training & fine-tuning JSONL files."""
        return self.aivera_data_dir / "datasets"

    @property
    def backups_dir(self) -> Path:
        """Directory for automated local database snapshot backups."""
        return self.aivera_data_dir / "backups"

    @property
    def db_path(self) -> Path:
        """Primary local SQLite database path."""
        return self.database_dir / "aivera.db"

    @property
    def banglish_dataset_path(self) -> Path:
        """Path to the local Golden Banglish fine-tuning dataset."""
        return self.datasets_dir / "banglish_training.jsonl"

    def ensure_dirs(self) -> None:
        """Create all Data_Center subdirectories if they do not yet exist."""
        for folder in (
            self.database_dir,
            self.models_dir,
            self.datasets_dir,
            self.backups_dir,
        ):
            folder.mkdir(parents=True, exist_ok=True)


@lru_cache
def get_settings() -> Settings:
    """Return cached settings instance and ensure local Data_Center exists."""
    settings = Settings()
    settings.ensure_dirs()
    return settings
