"""Settings loaded from environment variables (see .env.example)."""
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    anthropic_api_key: str = ""
    claude_model: str = "claude-sonnet-5-5"

    ollama_url: str = "http://localhost:11434"
    embed_model: str = "nomic-embed-text"

    qdrant_url: str = "http://localhost:6333"
    collection: str = "docs"

    # Public docs corpus: Markdown sources of the FastAPI docs (MIT licensed)
    docs_repo_tarball: str = "https://codeload.github.com/fastapi/fastapi/tar.gz/refs/heads/master"
    docs_subdir: str = "docs/en/docs"
    data_dir: str = "/data"

    chunk_size: int = 512        # in words (approximate tokens)
    chunk_overlap: int = 64
    top_k: int = 5
    search_mode: str = "hybrid"  # "dense" or "hybrid"
    force_reindex: bool = False


settings = Settings()
