from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Typed application settings loaded from environment variables or .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    use_mock_llm: bool = True
    openai_api_key: str = ""

    mcp_api_token: str = "dev-local-token-123"
    mcp_max_retries: int = 3
    mcp_retry_base_delay: float = 0.25

    chroma_persist_dir: str = ".chroma_data"
    chroma_collection_name: str = "enterprise_knowledge"


@lru_cache
def get_settings() -> Settings:
    """Return a cached Settings instance."""
    return Settings()