import secrets
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    DATABASE_URL: str = "postgresql+asyncpg://postgres:postgres@localhost:5432/trace_db"
    REDIS_URL: str = "redis://localhost:6379/0"
    NEO4J_URI: str = "neo4j+s://97f720ce.databases.neo4j.io"
    NEO4J_QUERY_URL: str = "https://97f720ce.databases.neo4j.io/db/97f720ce/query/v2"
    NEO4J_MCP_URL: str = "https://97f720ce.mcp-instances.neo4j.io"
    NEO4J_USER: str = "neo4j"
    NEO4J_PASSWORD: str = "password"
    NEO4J_DATABASE: str = "neo4j"
    
    SECRET_KEY: str = Field(default_factory=lambda: secrets.token_urlsafe(32))
    JWT_ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 30
    
    OLLAMA_BASE_URL: str = "http://127.0.0.1:11434"
    OLLAMA_MODEL: str = "llama3.1"
    OLLAMA_API_KEY: str | None = None
    OLLAMA_TIMEOUT_SECONDS: float = 120.0
    OLLAMA_MAX_TOKENS: int = 96
    
    DOCUMENT_WATCH_DIRS: str = "./data/sample_documents"
    LEGAL_SOURCE_DIRS: str = "./data/legal_sources"
    TESSERACT_CMD: str = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
    AUTO_CREATE_SCHEMA: bool = True
    DEMO_MODE: bool = True
    DEMO_LOGIN_EMAIL: str = "demo@trace.ai"
    DEMO_LOGIN_PASSWORD: str = "password123"
    UPLOAD_DIR: str = "./uploads"
    # Comma-separated browser origins. Keep local defaults for development;
    # production deployments should set this to the Vercel URL.
    FRONTEND_ORIGINS: str = "http://localhost:3000,http://127.0.0.1:3000"
    # Regex pattern matched against the request Origin header.
    # The default allows all Vercel preview and production deployments.
    # Set to an empty string to disable regex matching.
    FRONTEND_ORIGIN_REGEX: str = r"https://.*\.vercel\.app"

    model_config = SettingsConfigDict(
        env_file=Path(__file__).resolve().parents[1] / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

settings = Settings()
