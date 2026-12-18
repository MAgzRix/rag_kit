"""Split Notion pages into readable chunks and persist a local vector index."""

from __future__ import annotations

import logging
import re
import sqlite3
from collections.abc import Iterable
from pathlib import Path

import numpy as np
from fastembed import TextEmbedding

from config import Settings
from models import NotionDocument, TextChunk
from text_cleaning import strip_visual_artifacts


LOGGER = logging.getLogger(__name__)
HEADING_RE = re.compile(r"^(#{1,3})\s+(.+?)\s*$")
LOGICAL_SUBHEADING_RE = re.compile(
    r"^(?:шаг|этап)\s+\d+(?:\.\d+)?\b.*|"
    r"(?:жёсткие\s+)?ограничения(?:\s+(?:синхронизации|регистрации|подключения|доступа|использования))?(?:\s*[:—-].*)?|"
    r"ограничение(?:\s*[:—-].*)?$",
    re.IGNORECASE | re.UNICODE,
)
IGNORE_SECTIONS = ("итоговый экзамен", "тестирование", "черновик")
LEAD_IN_RE = re.compile(
    r"^(?:>\s*)?(?:заметка\s+менеджеру|заметка|важно|внимание|примечание|совет|шаг\s+\d+(?:\.\d+)?)\s*[:—-]?\s*$",
    re.IGNORECASE | re.UNICODE,
)
SENTENCE_RE = re.compile(r"(?<=[.!?…])\s+(?=[А-ЯЁA-Z0-9])")


def load_embedding_model(settings: Settings) -> TextEmbedding:
    """Load cached model weights only; this function never downloads a model."""
    settings.embedding_cache_dir.mkdir(parents=True, exist_ok=True)
    try:
        return TextEmbedding(
            model_name=settings.embedding_model,
            cache_dir=str(settings.embedding_cache_dir),
            local_files_only=True,
            threads=settings.embedding_threads,
        )
    except Exception as exc:
        raise RuntimeError(
            f"Не найдена локальная модель эмбеддингов {settings.embedding_model!r}. "
            "Один раз скачайте её в кэш по шагам из README, затем повторите команду."
        ) from exc


def _sentence_split(text: str, max_chars: int) -> list[str]:
    if len(text) <= max_chars:
        return [text]
    sentences = SENTENCE_RE.split(text)
    pieces: list[str] = []
    current = ""
    for sentence in sentences:
        sentence = sentence.strip()
        if not sentence:
            continue
        if len(sentence) > max_chars:
            if current:
                pieces.append(current)
                current = ""
            for start in range(0, len(sentence), max_chars):
                fragment = sentence[start : start + max_chars].strip()
                if fragment:
                    pieces.append(fragment)
            continue
        candidate = f"{current} {sentence}".strip()
        if current and len(candidate) > max_chars:
            pieces.append(current)
            current = sentence
        else:
            current = candidate
    if current:
        pieces.append(current)
    return pieces


def _make_page_chunks(document: NotionDocument, max_chars: int) -> list[TextChunk]:
    headings: list[str] = []
    logical_heading_base: int | None = None
    inside_code_fence = False
    chunks: list[TextChunk] = []
    block_lines: list[str] = []
    section_blocks: list[str] = []

    def flush_block() -> None:
        nonlocal block_lines
        raw_text = strip_visual_artifacts("\n".join(block_lines)).strip()
        block_lines = []
        if raw_text and raw_text != "---":
            section_blocks.append(raw_text)

    def split_block(text: str, limit: int) -> list[str]:
        if len(text) <= limit:
            return [text]
        lines = text.splitlines()
        if (
            len(lines) >= 3
            and lines[0].lstrip().startswith("|")
            and re.fullmatch(r"\|\s*:?-{3,}:?\s*(?:\|\s*:?-{3,}:?\s*)*\|?", lines[1].strip())
        ):
            table_prefix = f"{lines[0]}\n{lines[1]}"
            parts: list[str] = []
            rows: list[str] = []
            current_length = len(table_prefix)
            for row in lines[2:]:
                if rows and current_length + len(row) + 1 > limit:
                    parts.append(table_prefix + "\n" + "\n".join(rows))
                    rows = []
                    current_length = len(table_prefix)
                rows.append(row)
                current_length += len(row) + 1
            if rows:
                parts.append(table_prefix + "\n" + "\n".join(rows))
            return parts
        if len(lines) == 1:
            return _sentence_split(text, limit)

        parts: list[str] = []
        current: list[str] = []
        current_length = 0
        for line in lines:
            line_parts = _sentence_split(line, limit) if len(line) > limit else [line]
            for line_part in line_parts:
                added_length = len(line_part) + (1 if current else 0)
                if current and current_length + added_length > limit:
                    parts.append("\n".join(current))
                    current = []
                    current_length = 0
                    added_length = len(line_part)
                current.append(line_part)
                current_length += added_length
        if current:
            parts.append("\n".join(current))
        return parts

    def flush_section() -> None:
        nonlocal section_blocks
        blocks = section_blocks
        section_blocks = []
        if not blocks:
            return
        path_parts = [document.title, *headings]
        if any(
            ignored in part.casefold()
            for part in path_parts
            for ignored in IGNORE_SECTIONS
        ):
            return

        # Attach labels such as "Заметка менеджеру:" to their following text,
        # so a size boundary can never emit the label as an empty final chunk.
        attached_blocks: list[str] = []
        block_index = 0
        while block_index < len(blocks):
            block = blocks[block_index]
            if LEAD_IN_RE.fullmatch(block.strip()):
                if block_index + 1 < len(blocks):
                    attached_blocks.append(block + "\n" + blocks[block_index + 1])
                    block_index += 2
                    continue
                block_index += 1
                continue
            attached_blocks.append(block)
            block_index += 1
        blocks = attached_blocks
        if not blocks:
            return
        section = " > ".join([document.title, *headings]) if headings else document.title
        breadcrumb = f"[Раздел: {section}]"
        usable_limit = max(100, max_chars - len(breadcrumb) - 1)

        current_parts: list[str] = []
        current_length = 0

        def emit_chunk() -> None:
            nonlocal current_parts, current_length
            if not current_parts:
                return
            body = "\n\n".join(current_parts)
            chunk_text = f"{breadcrumb}\n{body}"
            chunks.append(
                TextChunk(
                    page_id=document.page_id,
                    title=document.title,
                    url=document.url,
                    last_edited_time=document.last_edited_time,
                    position=len(chunks),
                    section=section,
                    text=chunk_text,
                    status=document.status,
                )
            )
            current_parts = []
            current_length = 0

        for block in blocks:
            for part in split_block(block, usable_limit):
                added_length = len(part) + (2 if current_parts else 0)
                if current_parts and current_length + added_length > usable_limit:
                    emit_chunk()
                    added_length = len(part)
                current_parts.append(part)
                current_length += added_length
        emit_chunk()

    for line in document.markdown.splitlines():
        if line.lstrip().startswith("```"):
            block_lines.append(line)
            inside_code_fence = not inside_code_fence
            continue
        if inside_code_fence:
            block_lines.append(line)
            continue

        match = HEADING_RE.match(line.strip())
        if match:
            flush_block()
            flush_section()
            level = len(match.group(1))
            heading = match.group(2).strip()
            headings = headings[: level - 1]
            headings.append(heading)
            logical_heading_base = None
            continue

        logical_heading = LOGICAL_SUBHEADING_RE.match(line.strip())
        if logical_heading:
            flush_block()
            flush_section()
            if logical_heading_base is None:
                logical_heading_base = len(headings)
            headings = headings[:logical_heading_base]
            headings.append(line.strip())
            continue
        if not line.strip():
            flush_block()
        elif line.strip() == "---":
            flush_block()
        else:
            block_lines.append(line)
    flush_block()
    flush_section()

    return chunks


def split_documents(documents: Iterable[NotionDocument], max_chars: int) -> list[TextChunk]:
    chunks: list[TextChunk] = []
    for document in documents:
        chunks.extend(_make_page_chunks(document, max_chars))
    return chunks


def _normalized_embeddings(model: TextEmbedding, texts: list[str], batch_size: int) -> list[np.ndarray]:
    vectors: list[np.ndarray] = []
    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        embedded = model.embed(batch, batch_size=batch_size)
        for vector in embedded:
            array = np.asarray(vector, dtype=np.float32)
            norm = float(np.linalg.norm(array))
            if norm:
                array = array / norm
            vectors.append(array)
    return vectors


def _create_schema(connection: sqlite3.Connection) -> None:
    connection.executescript(
        """
        PRAGMA foreign_keys = ON;
        CREATE TABLE IF NOT EXISTS documents (
            page_id TEXT PRIMARY KEY,
            title TEXT NOT NULL,
            url TEXT NOT NULL,
            last_edited_time TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT ''
        );
        CREATE TABLE IF NOT EXISTS chunks (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            page_id TEXT NOT NULL REFERENCES documents(page_id) ON DELETE CASCADE,
            position INTEGER NOT NULL,
            section TEXT NOT NULL,
            text TEXT NOT NULL,
            embedding BLOB NOT NULL,
            embedding_dim INTEGER NOT NULL,
            UNIQUE(page_id, position)
        );
        CREATE INDEX IF NOT EXISTS chunks_page_id_idx ON chunks(page_id);
        CREATE TABLE IF NOT EXISTS page_images (
            page_id TEXT NOT NULL REFERENCES documents(page_id) ON DELETE CASCADE,
            block_id TEXT NOT NULL,
            section TEXT NOT NULL,
            caption TEXT NOT NULL DEFAULT '',
            position INTEGER NOT NULL,
            PRIMARY KEY(page_id, block_id)
        );
        CREATE INDEX IF NOT EXISTS page_images_page_section_idx ON page_images(page_id, section);
        CREATE TABLE IF NOT EXISTS metadata (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        );
        """
    )
    document_columns = {
        str(row[1]) for row in connection.execute("PRAGMA table_info(documents)").fetchall()
    }
    if "status" not in document_columns:
        connection.execute("ALTER TABLE documents ADD COLUMN status TEXT NOT NULL DEFAULT ''")


def build_index(documents: list[NotionDocument], settings: Settings) -> int:
    """Embed documents and replace the local SQLite index in one transaction."""
    if not documents:
        raise ValueError("Notion не вернул ни одной непустой текстовой страницы; старый индекс сохранён.")

    chunks = split_documents(documents, settings.max_chunk_chars)
    if not chunks:
        raise ValueError("Не получилось сформировать чанки; старый индекс сохранён.")
    if len(chunks) > settings.max_index_chunks:
        raise ValueError(
            f"Получилось {len(chunks)} чанков, что больше лимита MAX_INDEX_CHUNKS="
            f"{settings.max_index_chunks}. Уменьшите объём базы или измените лимит, учитывая память."
        )

    LOGGER.info("Создаю %d чанков для %d страниц", len(chunks), len(documents))
    model = load_embedding_model(settings)
    vectors = _normalized_embeddings(
        model,
        [chunk.text for chunk in chunks],
        settings.embedding_batch_size,
    )
    if len(vectors) != len(chunks):
        raise RuntimeError("Модель вернула неожиданное количество эмбеддингов; индекс не обновлён.")

    database_path: Path = settings.database_path
    database_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(database_path) as connection:
        connection.row_factory = sqlite3.Row
        _create_schema(connection)
        try:
            connection.execute("BEGIN IMMEDIATE")
            connection.execute("DELETE FROM chunks")
            connection.execute("DELETE FROM documents")
            connection.execute("DELETE FROM metadata")
            connection.executemany(
                "INSERT INTO documents(page_id, title, url, last_edited_time, status) VALUES (?, ?, ?, ?, ?)",
                [
                    (doc.page_id, doc.title, doc.url, doc.last_edited_time, doc.status)
                    for doc in documents
                ],
            )
            connection.executemany(
                "INSERT INTO page_images(page_id, block_id, section, caption, position) VALUES (?, ?, ?, ?, ?)",
                [
                    (doc.page_id, image.block_id, image.section, image.caption, image.position)
                    for doc in documents
                    for image in doc.images
                ],
            )
            connection.executemany(
                """
                INSERT INTO chunks(page_id, position, section, text, embedding, embedding_dim)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        chunk.page_id,
                        chunk.position,
                        chunk.section,
                        chunk.text,
                        vector.tobytes(),
                        int(vector.size),
                    )
                    for chunk, vector in zip(chunks, vectors, strict=True)
                ],
            )
            connection.executemany(
                "INSERT INTO metadata(key, value) VALUES (?, ?)",
                [
                    ("embedding_model", settings.embedding_model),
                    ("indexed_page_count", str(len(documents))),
                    ("indexed_chunk_count", str(len(chunks))),
                ],
            )
            connection.commit()
        except Exception:
            connection.rollback()
            raise

    LOGGER.info("Индекс обновлён: страниц=%d, чанков=%d, файл=%s", len(documents), len(chunks), database_path)
    return len(chunks)

