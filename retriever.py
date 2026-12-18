"""Hybrid local retrieval using weighted cosine similarity and BM25 scores."""

from __future__ import annotations

import logging
import math
import re
import sqlite3
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
from rank_bm25 import BM25Okapi

from config import Settings
from indexer import _normalized_embeddings, load_embedding_model
from text_cleaning import strip_visual_artifacts


LOGGER = logging.getLogger(__name__)
TOKEN_RE = re.compile(r"[\w-]+", re.UNICODE)
NOT_FOUND_ANSWER = "В базе знаний Notion не найдено точного ответа на этот вопрос."
SECTION_PREFIX_RE = re.compile(r"^\[Раздел: [^\]]+\]\s*\n?", re.UNICODE)
RUSSIAN_SUFFIXES = tuple(
    sorted(
        {
            "иями", "ями", "ами", "иях", "иях", "ого", "его", "ому", "ему", "ыми", "ими",
            "ыми", "иях", "иях", "иям", "ием", "ией", "ию", "ия", "ии", "ие", "ью",
            "ать", "ять", "ить", "еть", "уть", "ться", "ется", "ются", "ились", "илась",
            "ыми", "ими", "ых", "их", "ую", "юю", "ая", "яя", "ое", "ее", "ые", "ие",
            "ый", "ий", "ой", "ом", "ем", "ам", "ям", "ах", "ях", "ов", "ев", "ей",
            "а", "я", "ы", "и", "е", "о", "у", "ю", "ь",
        },
        key=len,
        reverse=True,
    )
)
STOP_WORDS = {
    "как", "в", "во", "на", "по", "для", "с", "со", "к", "ко", "от", "из", "за", "над",
    "под", "и", "а", "но", "или", "ли", "же", "бы", "это", "этот", "эта",
    "эти", "так", "то", "что", "чтобы", "если", "при", "до", "после", "между", "у", "о",
    "об", "про", "мне", "нам", "вам", "вы", "мы", "они", "он", "она", "оно", "я", "ты",
    "есть", "быть", "будет", "можно", "нужно", "надо", "который", "которая", "которые",
}
PROCEDURE_QUERY_RE = re.compile(
    r"\bкак\b|пройти|подключ|настро|выполн|сделать|порядок|шаг|этап|инструкц|процесс",
    re.IGNORECASE | re.UNICODE,
)
REGISTRATION_QUERY_RE = re.compile(r"регистрац|зарегистр|подключ|онбординг", re.IGNORECASE | re.UNICODE)
WHATSAPP_QUERY_RE = re.compile(r"whats\s?app|ватсап|waba|номер", re.IGNORECASE | re.UNICODE)
EXPLICIT_SCENARIO_A_RE = re.compile(
    r"сценари[йя]\s*а\b|нов\w*\s+(?:телефон\w*\s+)?номер\b|new\s+number",
    re.IGNORECASE | re.UNICODE,
)
EXPLICIT_SCENARIO_B_RE = re.compile(
    r"сценари[йя]\s*б\b|совместн\w*\s+режим\w*|co[- ]?existence|"
    r"сохран\w*\s+(?:истори\w*|чат\w*|переписк\w*)",
    re.IGNORECASE | re.UNICODE,
)
IGNORE_SECTION_RE = re.compile(r"итоговый экзамен|тестирование|черновик", re.IGNORECASE | re.UNICODE)
SCENARIO_A_SECTION_RE = re.compile(r"\bсценарий\s*а\b", re.IGNORECASE | re.UNICODE)
SCENARIO_B_SECTION_RE = re.compile(r"\bсценарий\s*б\b", re.IGNORECASE | re.UNICODE)
MAX_EXPANDED_SECTION_CHARS = 30_000
MAX_RESPONSE_IMAGES = 5


@dataclass(frozen=True, slots=True)
class _StoredChunk:
    page_id: str
    title: str
    url: str
    status: str
    section: str
    text: str
    vector: np.ndarray


@dataclass(frozen=True, slots=True)
class _StoredImage:
    page_id: str
    block_id: str
    section: str
    caption: str
    position: int


def _tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    for raw_token in TOKEN_RE.findall(text):
        token = raw_token.casefold().strip("-")
        if len(token) <= 1 or token in STOP_WORDS:
            continue
        if re.fullmatch(r"[а-яё]+", token, re.UNICODE):
            for suffix in RUSSIAN_SUFFIXES:
                if token.endswith(suffix) and len(token) - len(suffix) >= 4:
                    token = token[: -len(suffix)]
                    break
        if token and token not in STOP_WORDS:
            tokens.append(token)
    return tokens


def _content_text(text: str) -> str:
    """Remove the breadcrumb used for retrieval context from user-facing text."""
    text = strip_visual_artifacts(text)
    return SECTION_PREFIX_RE.sub("", text, count=1).strip()


def _weighted_coverage(query_tokens: list[str], document_tokens: set[str], idf: dict[str, float]) -> float:
    unique_query = list(dict.fromkeys(query_tokens))
    if not unique_query:
        return 0.0
    total_weight = sum(idf.get(token, 1.0) for token in unique_query)
    matched_weight = sum(idf.get(token, 1.0) for token in unique_query if token in document_tokens)
    return matched_weight / total_weight if total_weight else 0.0


def _phrase_match(query_tokens: list[str], document_tokens: list[str]) -> bool:
    unique_tokens = list(dict.fromkeys(query_tokens))
    if len(unique_tokens) < 2:
        return False
    document_bigrams = set(zip(document_tokens, document_tokens[1:]))
    return any(pair in document_bigrams for pair in zip(unique_tokens, unique_tokens[1:]))


def _section_coverage(section: str, query_tokens: list[str], idf: dict[str, float]) -> float:
    segments = section.split(" > ")[1:]  # Ignore the repeated page title.
    if not segments:
        return 0.0
    return max(
        (_weighted_coverage(query_tokens, set(_tokenize(segment)), idf) for segment in segments),
        default=0.0,
    )


def _topic_anchor(section: str, query_tokens: list[str], idf: dict[str, float]) -> str | None:
    segments = section.split(" > ")
    best_prefix: str | None = None
    for index, segment in enumerate(segments[1:], start=1):
        coverage = _weighted_coverage(query_tokens, set(_tokenize(segment)), idf)
        if coverage >= 0.35:
            best_prefix = " > ".join(segments[: index + 1])
    return best_prefix


def _explicit_scenario(query: str) -> str | None:
    if EXPLICIT_SCENARIO_B_RE.search(query):
        return "B"
    if EXPLICIT_SCENARIO_A_RE.search(query):
        return "A"
    return None


def _scenario_for_section(section: str) -> tuple[str, str] | None:
    """Return the scenario label and its full section prefix, if unambiguous."""
    parts = section.split(" > ")
    for index, part in enumerate(parts):
        has_a = bool(SCENARIO_A_SECTION_RE.search(part))
        has_b = bool(SCENARIO_B_SECTION_RE.search(part))
        if has_a == has_b:
            continue
        return ("A" if has_a else "B", " > ".join(parts[: index + 1]))
    return None


def _is_generic_registration_query(query: str) -> bool:
    return (
        REGISTRATION_QUERY_RE.search(query) is not None
        and WHATSAPP_QUERY_RE.search(query) is not None
        and _explicit_scenario(query) is None
    )


def _clarification_for_ambiguous_scenarios(
    query: str,
    scored: list[tuple[int, float, float, float, float, float]],
    chunks: list[_StoredChunk],
    minimum_score: float,
) -> dict[str, Any] | None:
    if not _is_generic_registration_query(query):
        return None

    best_per_group: dict[tuple[str, str] | tuple[str, str, str], tuple[int, float, float, float, float, float]] = {}
    top_groups: list[tuple[str, str] | tuple[str, str, str]] = []
    for item in scored:
        chunk = chunks[item[0]]
        scenario = _scenario_for_section(chunk.section)
        group: tuple[str, str] | tuple[str, str, str]
        if scenario:
            label = scenario[0]
            group = ("scenario", label)
        else:
            group = ("section", chunk.page_id, chunk.section)
        if group in best_per_group:
            continue
        best_per_group[group] = item
        top_groups.append(group)
        if len(top_groups) == 3:
            break

    top_scenarios = {
        key[1]: best_per_group[key]
        for key in top_groups
        if len(key) == 2 and key[0] == "scenario"
    }
    if "A" not in top_scenarios or "B" not in top_scenarios:
        return None

    scenario_a, scenario_b = top_scenarios["A"], top_scenarios["B"]
    if min(scenario_a[1], scenario_b[1]) < minimum_score:
        return None
    if abs(scenario_a[1] - scenario_b[1]) > 0.08:
        return None

    page_ids: list[str] = []
    section_prefixes: list[str] = []
    for item in (scenario_a, scenario_b):
        chunk = chunks[item[0]]
        scenario = _scenario_for_section(chunk.section)
        if scenario is None:
            continue
        page_ids.append(chunk.page_id)
        section_prefixes.append(scenario[1])
    return {
        "answer": (
            "Для регистрации есть два разных сценария. Номер новый или уже работает в "
            "WhatsApp Business на телефоне, и его нужно сохранить?"
        ),
        "scope": {
            "page_ids": list(dict.fromkeys(page_ids)),
            "section_prefixes": list(dict.fromkeys(section_prefixes)),
        },
    }


def _truncate_at_paragraph(text: str, limit: int = 1500) -> str:
    """Keep whole paragraphs when a narrow question matches an oversized extract."""
    paragraphs = [part.strip() for part in re.split(r"\n\s*\n", text) if part.strip()]
    kept: list[str] = []
    length = 0
    truncated = False
    for paragraph in paragraphs:
        additional = len(paragraph) + (2 if kept else 0)
        if kept and length + additional > limit:
            truncated = True
            break
        if not kept and len(paragraph) > limit:
            # Chunks are bounded, but keep this fallback safe for older indexes.
            lines = paragraph.splitlines()
            paragraph = "\n".join(lines[:1])
            if len(paragraph) > limit:
                paragraph = paragraph[:limit]
            truncated = True
        kept.append(paragraph)
        length += len(paragraph) + (2 if len(kept) > 1 else 0)
    if truncated:
        kept.append("…*Полная инструкция доступна по ссылке выше.*")
    return "\n\n".join(kept)


def _read_chunks(database_path: Path, embedding_model: str) -> list[_StoredChunk]:
    if not database_path.exists():
        raise FileNotFoundError(
            f"Локальный индекс не найден: {database_path}. Сначала выполните `python main.py --sync`."
        )
    with sqlite3.connect(database_path) as connection:
        connection.row_factory = sqlite3.Row
        metadata = dict(connection.execute("SELECT key, value FROM metadata").fetchall())
        stored_model = metadata.get("embedding_model")
        if stored_model != embedding_model:
            raise RuntimeError(
                f"Индекс построен моделью {stored_model!r}, а сейчас настроена {embedding_model!r}. "
                "Перестройте индекс командой `python main.py --sync`."
            )
        document_columns = {str(row["name"]) for row in connection.execute("PRAGMA table_info(documents)").fetchall()}
        status_select = "d.status" if "status" in document_columns else "''"
        rows = connection.execute(
            f"""
            SELECT c.page_id, d.title, d.url, {status_select} AS status,
                   c.section, c.text, c.embedding, c.embedding_dim
            FROM chunks AS c
            JOIN documents AS d ON d.page_id = c.page_id
            ORDER BY c.id
            """
        ).fetchall()

    chunks: list[_StoredChunk] = []
    for row in rows:
        if IGNORE_SECTION_RE.search(f"{row['title']} > {row['section']}"):
            continue
        text = str(row["text"])
        body = _content_text(text)
        if not body or not re.search(r"\w", body, re.UNICODE):
            continue
        vector = np.frombuffer(row["embedding"], dtype=np.float32, count=row["embedding_dim"]).copy()
        chunks.append(
            _StoredChunk(
                page_id=row["page_id"],
                title=row["title"],
                url=row["url"],
                status=str(row["status"] or ""),
                section=row["section"],
                text=text,
                vector=vector,
            )
        )
    return chunks


def _read_images(database_path: Path) -> list[_StoredImage]:
    """Read image block IDs only; temporary signed URLs are never stored."""
    with sqlite3.connect(database_path) as connection:
        table_exists = connection.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='page_images'"
        ).fetchone()
        if table_exists is None:
            return []
        rows = connection.execute(
            "SELECT page_id, block_id, section, caption, position FROM page_images ORDER BY page_id, position"
        ).fetchall()
    return [
        _StoredImage(
            page_id=str(row[0]),
            block_id=str(row[1]),
            section=str(row[2]),
            caption=str(row[3] or ""),
            position=int(row[4]),
        )
        for row in rows
    ]


class Retriever:
    """Search a previously synchronized Notion index without network access."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self._model = load_embedding_model(settings)
        self._chunks: list[_StoredChunk] | None = None
        self._images: list[_StoredImage] = []
        self._matrix: np.ndarray | None = None
        self._tokenized_corpus: list[list[str]] | None = None
        self._corpus_sets: list[set[str]] | None = None
        self._idf: dict[str, float] = {}
        self._bm25: BM25Okapi | None = None

    def reload(self) -> None:
        """Reload the SQLite index after a sync performed by this process."""
        self._chunks = _read_chunks(self.settings.database_path, self.settings.embedding_model)
        self._images = _read_images(self.settings.database_path)
        self._matrix = np.vstack([chunk.vector for chunk in self._chunks]) if self._chunks else None
        self._tokenized_corpus = [_tokenize(_content_text(chunk.text)) for chunk in self._chunks]
        self._corpus_sets = [set(tokens) for tokens in self._tokenized_corpus]
        document_count = max(1, len(self._corpus_sets))
        frequencies: dict[str, int] = {}
        for tokens in self._corpus_sets:
            for token in tokens:
                frequencies[token] = frequencies.get(token, 0) + 1
        self._idf = {
            token: math.log(1.0 + (document_count - frequency + 0.5) / (frequency + 0.5)) + 1.0
            for token, frequency in frequencies.items()
        }
        if self._tokenized_corpus and any(self._tokenized_corpus):
            self._bm25 = BM25Okapi(self._tokenized_corpus)
        else:
            self._bm25 = None

    def ask(self, query: str, scope: dict[str, Any] | None = None) -> dict[str, Any]:
        query = query.strip()
        if not query:
            return {"found": False, "answer": "Введите вопрос.", "confidence": 0.0, "sources": [], "results": []}

        if self._chunks is None:
            self.reload()
        chunks = self._chunks or []
        if not chunks:
            return {"found": False, "answer": NOT_FOUND_ANSWER, "confidence": 0.0, "sources": [], "results": []}

        query_tokens = _tokenize(query)
        if not query_tokens:
            return {
                "found": False,
                "answer": "Добавьте в вопрос ключевые слова или название процесса.",
                "confidence": 0.0,
                "sources": [],
                "results": [],
            }

        query_vector = _normalized_embeddings(self._model, [query], 1)[0]
        assert self._matrix is not None
        vector_scores = self._matrix @ query_vector
        if query_tokens and self._bm25 is not None:
            lexical_scores = np.maximum(
                np.asarray(self._bm25.get_scores(query_tokens), dtype=np.float32), 0.0
            )
        else:
            lexical_scores = np.zeros(len(chunks), dtype=np.float32)

        normalized_lexical = lexical_scores / (lexical_scores + 5.0)
        assert self._corpus_sets is not None
        body_coverages = [
            _weighted_coverage(query_tokens, tokens, self._idf) for tokens in self._corpus_sets
        ]
        section_coverages = [
            _section_coverage(chunk.section, query_tokens, self._idf) for chunk in chunks
        ]
        phrase_matches = [
            _phrase_match(query_tokens, tokens) for tokens in self._tokenized_corpus or []
        ]
        coverages = [
            min(1.0, 0.65 * body + 0.35 * section + (0.15 if phrase else 0.0))
            for body, section, phrase in zip(
                body_coverages, section_coverages, phrase_matches, strict=True
            )
        ]

        total_weight = (
            self.settings.vector_weight
            + self.settings.lexical_weight
            + self.settings.coverage_weight
        )
        vector_weight = self.settings.vector_weight / total_weight
        lexical_weight = self.settings.lexical_weight / total_weight
        coverage_weight = self.settings.coverage_weight / total_weight
        allowed_page_ids = set(scope.get("page_ids", [])) if scope else set()
        allowed_sections = tuple(scope.get("section_prefixes", [])) if scope else ()
        scored: list[tuple[int, float, float, float, float, float]] = []
        for index, cosine in enumerate(vector_scores):
            chunk = chunks[index]
            if scope:
                if allowed_page_ids and chunk.page_id not in allowed_page_ids:
                    continue
                if allowed_sections and not any(
                    chunk.section == section or chunk.section.startswith(section + " > ")
                    for section in allowed_sections
                ):
                    continue
            semantic_relevance = max(0.0, min(1.0, float(cosine)))
            lexical_relevance = max(0.0, min(1.0, float(normalized_lexical[index])))
            confidence = (
                vector_weight * semantic_relevance
                + lexical_weight * lexical_relevance
                + coverage_weight * coverages[index]
            )
            scored.append(
                (
                    index,
                    confidence,
                    float(cosine),
                    float(lexical_scores[index]),
                    body_coverages[index],
                    section_coverages[index],
                )
            )
        scored.sort(key=lambda item: item[1], reverse=True)

        if not scored:
            return {
                "found": False,
                "answer": NOT_FOUND_ANSWER,
                "confidence": 0.0,
                "sources": [],
                "results": [],
            }

        best = scored[0]
        best_confidence = best[1]
        ambiguous = _clarification_for_ambiguous_scenarios(
            query,
            scored,
            chunks,
            minimum_score=max(0.48, self.settings.confidence_threshold),
        )
        if (
            ambiguous
            and best_confidence < self.settings.high_confidence_threshold
            and _explicit_scenario(query) is None
        ):
            LOGGER.info("Уточняю сценарий регистрации: топ-3 содержит близкие варианты А и Б")
            return {
                "found": False,
                "needs_clarification": True,
                "answer": ambiguous["answer"],
                "confidence": round(best_confidence, 4),
                "sources": [],
                "results": [],
                "clarification_context": {
                    "query": query,
                    "scope": ambiguous["scope"],
                },
            }
        if (
            best_confidence < self.settings.confidence_threshold
            or (best[4] < 0.65 and best[5] < 0.45)
        ):
            LOGGER.info(
                "Отказ от ответа: score=%.3f, cosine=%.3f, BM25=%.3f, body_coverage=%.3f, section_coverage=%.3f; требуется score >= %.3f и покрытие текста >= 0.65 либо раздела >= 0.45",
                best_confidence,
                best[2],
                best[3],
                best[4],
                best[5],
                self.settings.confidence_threshold,
            )
            return {
                "found": False,
                "answer": NOT_FOUND_ANSWER,
                "confidence": round(best_confidence, 4),
                "sources": [],
                "results": [],
            }

        best_chunk = chunks[best[0]]
        procedure_query = bool(PROCEDURE_QUERY_RE.search(query)) or _explicit_scenario(query) is not None
        anchor = _topic_anchor(best_chunk.section, query_tokens, self._idf) if procedure_query else None
        selected_chunks = [best_chunk]
        if anchor:
            anchored = [
                chunk
                for chunk in chunks
                if chunk.page_id == best_chunk.page_id
                and (chunk.section == anchor or chunk.section.startswith(anchor + " > "))
            ]
            if anchored:
                selected_chunks = anchored

        excerpts: list[str] = []
        seen_excerpts: set[str] = set()
        current_heading = ""
        answer_chars = 0
        section_was_truncated = False
        for chunk in selected_chunks:
            excerpt = _content_text(chunk.text)
            if not excerpt or excerpt in seen_excerpts:
                continue
            seen_excerpts.add(excerpt)
            relative_path = chunk.section[len(anchor) :].strip(" >") if anchor else ""
            leaf_heading = relative_path.split(" > ")[-1] if relative_path else ""
            part = excerpt
            if leaf_heading and leaf_heading != current_heading:
                part = f"{leaf_heading}\n{excerpt}"
                current_heading = leaf_heading
            if answer_chars + len(part) > MAX_EXPANDED_SECTION_CHARS:
                section_was_truncated = True
                break
            excerpts.append(part)
            answer_chars += len(part)

        if section_was_truncated:
            excerpts.append("…*Полная инструкция доступна по ссылке в конце.*")
        if not excerpts:
            return {
                "found": False,
                "answer": NOT_FOUND_ANSWER,
                "confidence": round(best_confidence, 4),
                "sources": [],
                "results": [],
            }

        display_section = anchor or best_chunk.section
        combined_text = "\n\n".join(excerpts)
        status_note = best_chunk.status or ""
        broad_query = bool(
            re.search(r"подробн|полностью|целиком|все\s+шаги|вся\s+инструкц|сравн|разниц", query, re.I)
        )
        if len(combined_text) > 1500 and not broad_query and not (procedure_query and anchor):
            combined_text = _truncate_at_paragraph(combined_text, 1500)

        section_parts = display_section.split(" > ")
        source_label = section_parts[-1] if section_parts else best_chunk.title
        parent_section = " > ".join(section_parts[:-1]) or best_chunk.title
        selected_sections = [chunk.section for chunk in selected_chunks]
        related_images = [
            image
            for image in self._images
            if image.page_id == best_chunk.page_id
            and any(
                image.section == section
                or image.section.startswith(section + " > ")
                or (
                    " > " in image.section
                    and section.startswith(image.section + " > ")
                )
                for section in selected_sections
            )
        ][:MAX_RESPONSE_IMAGES]
        result_item = {
            "title": best_chunk.title,
            "url": best_chunk.url,
            "status": status_note,
            "section": display_section,
            "text": combined_text,
            "confidence": round(best_confidence, 4),
            "vector_score": round(best[2], 4),
            "bm25_score": round(best[3], 4),
            "body_coverage": round(best[4], 4),
            "section_coverage": round(best[5], 4),
            "expanded_section": bool(anchor),
            "images": [
                {
                    "block_id": image.block_id,
                    "section": image.section,
                    "caption": image.caption,
                }
                for image in related_images
            ],
        }
        results = [result_item]

        sources = [
            {
                "title": result_item["title"],
                "url": result_item["url"],
                "section": result_item["section"],
                "status": status_note,
            }
        ]
        source_header = (
            f"📄 **Источник:** [{source_label}]({best_chunk.url})"
            if best_chunk.url
            else f"📄 **Источник:** {source_label}"
        )
        section_header = f"📂 **Раздел:** {parent_section}"
        answer_parts = [source_header, section_header]
        if status_note and status_note.casefold() not in {"актуально", "verified"}:
            answer_parts.append(f"⚠️ **Статус в Notion:** {status_note}")
        answer_parts.append(combined_text)
        return {
            "found": True,
            "answer": "\n\n".join(answer_parts),
            "confidence": round(best_confidence, 4),
            "sources": sources,
            "results": results,
        }


@lru_cache(maxsize=1)
def _default_retriever(settings: Settings) -> Retriever:
    return Retriever(settings)


def ask(
    query: str,
    settings: Settings | None = None,
    scope: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Convenient function for a future Telegram bot or FastAPI wrapper."""
    if settings is None:
        settings = Settings.from_env()
    return _default_retriever(settings).ask(query, scope=scope)

