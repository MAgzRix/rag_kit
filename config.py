"""Application settings loaded from environment variables and .env."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


PROJECT_DIR = Path(__file__).resolve().parent
load_dotenv(PROJECT_DIR / ".env")


def _path_from_env(name: str, default: str) -> Path:
    raw_path = Path(os.getenv(name, default)).expanduser()
    return raw_path if raw_path.is_absolute() else PROJECT_DIR / raw_path


def _parse_page_ids(value: str) -> tuple[str, ...]:
    return tuple(item.strip() for item in value.split(",") if item.strip())


def _parse_user_ids(value: str) -> tuple[int, ...]:
    entries = tuple(item.strip() for item in value.split(",") if item.strip())
    try:
        return tuple(int(item) for item in entries)
    except ValueError as exc:
        raise ValueError("TELEGRAM_ALLOWED_USER_IDS должен содержать числовые Telegram user ID через запятую.") from exc


@dataclass(frozen=True, slots=True)
class Settings:
    notion_token: str
    notion_database_id: str
    notion_page_ids: tuple[str, ...]
    telegram_bot_token: str
    telegram_allowed_user_ids: tuple[int, ...]
    database_path: Path
    embedding_model: str
    embedding_cache_dir: Path
    embedding_threads: int
    embedding_batch_size: int
    max_chunk_chars: int
    max_index_chunks: int
    confidence_threshold: float
    high_confidence_threshold: float
    vector_weight: float
    lexical_weight: float
    coverage_weight: float
    log_level: str

    @classmethod
    def from_env(cls) -> "Settings":
        database_id = os.getenv("NOTION_DATABASE_ID", "").strip()
        page_ids = _parse_page_ids(os.getenv("NOTION_PAGE_IDS", ""))
        if database_id and page_ids:
            raise ValueError("Заполните только один источник: NOTION_DATABASE_ID или NOTION_PAGE_IDS.")

        threshold = float(os.getenv("CONFIDENCE_THRESHOLD", "0.58"))
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("CONFIDENCE_THRESHOLD должен быть в диапазоне от 0 до 1.")
        high_threshold = float(os.getenv("HIGH_CONFIDENCE_THRESHOLD", "0.68"))
        if not threshold <= high_threshold <= 1.0:
            raise ValueError("HIGH_CONFIDENCE_THRESHOLD должен быть не ниже CONFIDENCE_THRESHOLD и не выше 1.")
        vector_weight = float(os.getenv("VECTOR_WEIGHT", "0.20"))
        lexical_weight = float(os.getenv("LEXICAL_WEIGHT", "0.45"))
        coverage_weight = float(os.getenv("COVERAGE_WEIGHT", "0.35"))
        weights = (vector_weight, lexical_weight, coverage_weight)
        if any(weight < 0 for weight in weights) or sum(weights) <= 0:
            raise ValueError("VECTOR_WEIGHT, LEXICAL_WEIGHT и COVERAGE_WEIGHT должны быть неотрицательными и не все нулевыми.")

        settings = cls(
            notion_token=os.getenv("NOTION_TOKEN", "").strip(),
            notion_database_id=database_id,
            notion_page_ids=page_ids,
            telegram_bot_token=os.getenv("TELEGRAM_BOT_TOKEN", "").strip(),
            telegram_allowed_user_ids=_parse_user_ids(os.getenv("TELEGRAM_ALLOWED_USER_IDS", "")),
            database_path=_path_from_env("DATABASE_PATH", "data/rag_index.sqlite3"),
            embedding_model=os.getenv(
                "EMBEDDING_MODEL",
                "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
            ).strip(),
            embedding_cache_dir=_path_from_env("EMBEDDING_CACHE_DIR", "data/model-cache"),
            embedding_threads=max(1, int(os.getenv("EMBEDDING_THREADS", "2"))),
            embedding_batch_size=max(1, int(os.getenv("EMBEDDING_BATCH_SIZE", "16"))),
            max_chunk_chars=max(200, int(os.getenv("MAX_CHUNK_CHARS", "700"))),
            max_index_chunks=max(1, int(os.getenv("MAX_INDEX_CHUNKS", "20000"))),
            confidence_threshold=threshold,
            high_confidence_threshold=high_threshold,
            vector_weight=vector_weight,
            lexical_weight=lexical_weight,
            coverage_weight=coverage_weight,
            log_level=os.getenv("LOG_LEVEL", "INFO").upper(),
        )
        if settings.notion_database_id in {"secret_replace_me", "your_notion_database_id"}:
            raise ValueError("Замените примерные значения в .env на собственные настройки.")
        return settings

    def require_notion_source(self) -> None:
        if not self.notion_database_id and not self.notion_page_ids:
            raise ValueError("Для синхронизации заполните NOTION_DATABASE_ID или NOTION_PAGE_IDS в .env.")
        if not self.notion_token or self.notion_token == "secret_replace_me":
            raise ValueError("Для синхронизации укажите NOTION_TOKEN в .env.")

