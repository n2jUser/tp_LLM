from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict
from typing import Literal

class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_prefix="CV_PARSER_",
        case_sensitive=False,
        protected_namespaces=(),
    )

    model_path: Path = Path("models/qwen2.5-1.5b-instruct-q4_k_m.gguf")
    model_n_ctx: int = 4096
    model_n_threads: int = 4
    model_max_tokens: int = 1024
    model_temperature: float = 0.05
    model_repeat_penalty: float = 1.1

    redis_url: str = "redis://redis:6379/0"
    celery_queue_name: str = "cv_parse_jobs"

    webhook_timeout_seconds: int = 30
    webhook_max_retries: int = 5
    webhook_retry_backoff_base: float = 2.0

    api_secret_key: str = "api_secret_key"

    log_level: str = "INFO"

    gemini_api_key: str = ""
    default_llm_provider: Literal["local", "gemini"] = "local"

settings = Settings()