import os
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    ENVIRONMENT: str = "development"
    DATABASE_URL: str | None = None
    REDIS_URL: str | None = None
    NEO4J_URI: str = ""
    NEO4J_QUERY_URL: str = ""
    NEO4J_MCP_URL: str = ""
    NEO4J_USER: str = ""
    NEO4J_USERNAME: str = ""
    NEO4J_PASSWORD: str = ""
    NEO4J_DATABASE: str = "neo4j"
    
    SECRET_KEY: str = "trace-default-secret-key-32-chars-long"
    JWT_ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 30
    
    OLLAMA_BASE_URL: str = "http://127.0.0.1:11434"
    OLLAMA_MODEL: str = "llama3.1"
    OLLAMA_API_KEY: str | None = None
    OLLAMA_TIMEOUT_SECONDS: float = 120.0
    OLLAMA_MAX_TOKENS: int = 96

    # LLM provider: "openai" | "nvidia" | "ollama"
    # - openai: any OpenAI-compatible API (OpenAI, Groq free, Together, OpenRouter)
    # - nvidia: NVIDIA NIM / Build API (free tier available)
    # - ollama: local only — will NOT work on Vercel/serverless
    LLM_PROVIDER: str = "openai"
    # Used when LLM_PROVIDER=openai — set to your provider's base URL:
    # Groq (FREE): https://api.groq.com/openai/v1
    # Together:    https://api.together.xyz/v1
    # OpenAI:      https://api.openai.com/v1
    # OpenRouter:  https://openrouter.ai/api/v1
    OPENAI_BASE_URL: str = "https://api.groq.com/openai/v1"
    OPENAI_API_KEY: str = ""
    OPENAI_MODEL: str = "llama-3.1-8b-instant"
    OPENAI_TIMEOUT_SECONDS: float = 180.0
    OPENAI_MAX_TOKENS: int = 512

    # NVIDIA NIM / Build API — uses the OpenAI-compatible gateway.
    # Set LLM_PROVIDER=nvidia and provide your NVIDIA API key.
    NVIDIA_API_KEY: str = ""
    NVIDIA_BASE_URL: str = "https://integrate.api.nvidia.com/v1"
    NVIDIA_MODEL: str = "meta/llama-3.1-8b-instruct"
    NVIDIA_TIMEOUT_SECONDS: float = 60.0
    NVIDIA_MAX_TOKENS: int = 512

    DOCUMENT_WATCH_DIRS: str = "./data/sample_documents"
    LEGAL_SOURCE_DIRS: str = "./data/legal_sources"
    TESSERACT_CMD: str | None = None
    AUTO_CREATE_SCHEMA: bool = False
    DEMO_MODE: bool = True
    DEMO_LOGIN_EMAIL: str = "demo@trace.ai"
    DEMO_LOGIN_PASSWORD: str = "trace2026"
    UPLOAD_DIR: str = "./uploads"
    # Comma-separated browser origins. Keep local defaults for development;
    # production deployments should set this to the Vercel URL.
    FRONTEND_ORIGINS: str = ""
    FRONTEND_ORIGIN_REGEX: str = ""

    # Firebase Settings
    FIREBASE_CREDENTIALS_PATH: str | None = None
    FIREBASE_CREDENTIALS_JSON: str | None = None
    FIREBASE_PROJECT_ID: str = ""
    FIREBASE_STORAGE_BUCKET: str = ""
    FIREBASE_STORAGE_PREFIX: str = "documents"

    model_config = SettingsConfigDict(
        env_file=Path(__file__).resolve().parents[1] / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    @property
    def neo4j_user(self) -> str:
        return (self.NEO4J_USER or self.NEO4J_USERNAME or "").strip()

    @property
    def demo_mode_enabled(self) -> bool:
        return (
            self.DEMO_MODE
            and bool(self.SECRET_KEY)
            and bool(self.DEMO_LOGIN_PASSWORD)
        )

settings = Settings()
