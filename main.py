"""CLI for Notion sync and extractive RAG questions."""

from __future__ import annotations

import argparse
import logging
import sys
from typing import Any

from config import Settings
from indexer import build_index
from notion_loader import load_documents
from retriever import Retriever, ask as local_ask


def _configure_logging(level: str) -> None:
    numeric_level = getattr(logging, level, logging.INFO)
    logging.basicConfig(
        level=numeric_level,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def ask(query: str, scope: dict[str, Any] | None = None) -> dict[str, Any]:
    """Public interface: local retrieval result suitable for a bot/API wrapper."""
    return local_ask(query, scope=scope)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Локальный retrieval-only RAG по страницам Notion. Генеративная LLM не используется."
    )
    parser.add_argument(
        "query",
        nargs="?",
        help="Вопрос к уже проиндексированной базе, например: Как оформить возврат?",
    )
    parser.add_argument(
        "--sync",
        action="store_true",
        help="Загрузить страницы из Notion и полностью перестроить локальный индекс.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if not args.sync and not args.query:
        parser.error("Укажите вопрос или запустите синхронизацию через --sync.")

    try:
        settings = Settings.from_env()
        _configure_logging(settings.log_level)

        if args.sync:
            documents = load_documents(settings)
            chunks_count = build_index(documents, settings)
            print(f"Индекс обновлён: страниц — {len(documents)}, чанков — {chunks_count}.")

        if args.query:
            result = Retriever(settings).ask(args.query)
            print(result["answer"])
            print(f"\nУсловная оценка релевантности: {result['confidence']:.3f}")
            return 0 if result["found"] else 2
        return 0
    except (ValueError, FileNotFoundError, RuntimeError) as exc:
        logging.getLogger(__name__).error("%s", exc)
        return 1
    except Exception:
        logging.getLogger(__name__).exception("Непредвиденная ошибка")
        return 1


if __name__ == "__main__":
    sys.exit(main())

