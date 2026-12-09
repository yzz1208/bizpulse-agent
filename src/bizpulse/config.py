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

    # Optional dedicated embeddings API (falls back to local dense vectorizer if empty)
    embedding_base_url: str = ""
    embedding_api_key: str = ""
    embedding_model: str = ""

    # Agent safety & budget controls
    agent_max_steps: int = 10
    agent_max_tokens_budget: int = 32000
    tool_output_max_chars: int = 6000
    sql_max_rows: int = 100
    sandbox_timeout_seconds: float = 15.0

    # Storage paths (relative to project root by default)
    db_path: Path = Path("data/bizpulse.db")
    state_db_path: Path = Path("data/bizpulse_state.db")
    checkpoint_db_path: Path = Path("data/bizpulse_checkpoints.db")
    knowledge_dir: Path = Path("data/knowledge")
    charts_dir: Path = Path("outputs/charts")
    traces_dir: Path = Path("traces")

    # Optional Langfuse observability credentials (disabled cleanly when blank)
    langfuse_public_key: str = ""
    langfuse_secret_key: str = ""
    langfuse_host: str = "https://cloud.langfuse.com"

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
