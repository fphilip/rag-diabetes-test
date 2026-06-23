from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")

    app_name: str = "Diabetes RAG API"
    app_version: str = "0.3.0"
    data_dir: Path = Path("data")
    documents_path: Path = Path("data/documents/ada_documents.jsonl")
    ada_sources_path: Path = Path("data/ada_sources.json")
    sources_path: Path = Path("data/sources.json")
    chroma_path: Path = Path("data/index/chroma")
    chroma_collection: str = "ada_diabetes"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    conversations_path: Path = Path("data/conversations.sqlite")
    llm_api_url: str | None = None
    llm_api_key: str | None = None
    llm_model: str | None = None
    llm_provider: str = "generic"
    llm_timeout_seconds: int = 30


settings = Settings()
