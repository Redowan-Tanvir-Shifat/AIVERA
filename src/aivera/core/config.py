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
    aivera_data_dir: Path = Path("data")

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
    def db_path(self) -> Path:
        """Primary local SQLite database path."""
        return self.aivera_data_dir / "aivera.db"


@lru_cache
def get_settings() -> Settings:
    """Return cached settings instance and ensure local data directory exists."""
    settings = Settings()
    settings.aivera_data_dir.mkdir(parents=True, exist_ok=True)
    return settings

