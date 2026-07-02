from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="MAR_", extra="allow")

    # Base paths
    WORKSPACE_DIR: Path = Path.cwd()
    DATA_DIR: Path = WORKSPACE_DIR / "data"
    RAW_DATA_DIR: Path = DATA_DIR / "raw"
    PARSED_DATA_DIR: Path = DATA_DIR / "parsed"

    # DB configuration
    DB_PATH: Path = DATA_DIR / "metadata.db"

    # Embedding settings
    EMBEDDING_MODEL: str = "all-MiniLM-L6-v2"
    EMBEDDING_DIM: int = 384
    VECTOR_STORE_TYPE: str = "chroma"   # chroma | numpy
    VECTOR_STORE_PATH: Path = DATA_DIR / "vector_store.npz"
    CHROMA_DB_PATH: str = "./data/chroma_db"

    # Generator settings
    GENERATOR_TYPE: str = "hf"         # hf | ollama | mock
    LLM_MODEL_NAME: str = "Qwen/Qwen2.5-72B-Instruct"
    OLLAMA_API_URL: str = "http://localhost:11434/api/generate"

    # Evaluation
    EXPERIMENTS_DIR: Path = DATA_DIR / "experiments"
    RUNS_LOG_PATH: Path = DATA_DIR / "experiments" / "runs.jsonl"

    # Ingestion
    CHUNK_SIZE: int = 512
    CHUNK_OVERLAP: int = 50

    # Logging
    LOG_LEVEL: str = "INFO"

settings = Settings()

# Ensure directories exist
settings.RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
settings.PARSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
settings.EXPERIMENTS_DIR.mkdir(parents=True, exist_ok=True)
