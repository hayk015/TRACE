from pydantic_settings import BaseSettings, SettingsConfigDict
from pathlib import Path

class Settings(BaseSettings):
    DATABASE_URL: str = "postgresql+psycopg://trace:trace_local_password@postgres:5432/trace"
    SECRET_KEY: str = "CHANGE_ME_TO_A_LONG_RANDOM_SECRET_BEFORE_DEPLOYMENT"
    ACCESS_TOKEN_MINUTES: int = 720
    ADMIN_EMAIL: str = "admin@trace.local"
    ADMIN_PASSWORD: str = "ChangeThisPassword123!"
    ADMIN_NAME: str = "TRACE Administrator"
    UPLOAD_DIR: str = "/data/uploads"
    MAX_UPLOAD_MB: int = 50
    NEO4J_URI: str = "bolt://neo4j:7687"
    NEO4J_USER: str = "neo4j"
    NEO4J_PASSWORD: str = "trace_graph_password"
    NEO4J_DATABASE: str = "neo4j"
    LLM_API_KEY: str = ""
    LLM_BASE_URL: str = "https://api.openai.com/v1"
    LLM_MODEL: str = "gpt-4o-mini"
    LLM_TIMEOUT_SECONDS: int = 45
    APP_ENV: str = "development"
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

settings = Settings()
