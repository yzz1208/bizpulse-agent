"""Application configuration loaded from environment variables / .env."""

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Typed runtime settings for BizPulse Agent."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # LLM configuration (OpenAI-compatible)
    llm_base_url: str = "https://api.xiaomimimo.com/v1"
    llm_api_key: str = ""
    llm_model: str = "mimo-v2.6-flash"
    llm_temperature: float = 0.1
    llm_timeout_seconds: float = 120.0

    # Agent safety & budget controls
    agent_max_steps: int = 10
    agent_max_tokens_budget: int = 32000
    tool_output_max_chars: int = 6000
    sql_max_rows: int = 100

    # Storage paths (relative to project root by default)
    db_path: Path = Path("data/bizpulse.db")
    knowledge_dir: Path = Path("data/knowledge")

    @property
    def project_root(self) -> Path:
        return Path(__file__).resolve().parents[2]

    def resolve_path(self, path: Path) -> Path:
        if path.is_absolute():
            return path
        return (self.project_root / path).resolve()


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
