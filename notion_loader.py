"""Load Notion pages and recursively render their text blocks as Markdown."""

from __future__ import annotations

import logging
import re
from collections.abc import Iterator
from typing import Any
from urllib.parse import urlsplit

from notion_client import Client
from notion_client.client import RetryOptions

from config import Settings
from models import NotionDocument, NotionImage


LOGGER = logging.getLogger(__name__)
NOTION_API_VERSION = "2026-12-01"
PAGE_SIZE = 100
SCREENSHOT_PLACEHOLDER_RE = re.compile(r"\[\s*(?:скрин(?:шот)?|screenshot)\b[^\]]*\]", re.IGNORECASE)
HTTP_URL_RE = re.compile(r"https?://\S+", re.IGNORECASE)


class NotionLoadError(RuntimeError):
    """Raised when Notion data cannot be read safely."""


def _plain_text(rich_text: list[dict[str, Any]] | None) -> str:
    parts: list[str] = []
    for item in rich_text or []:
        text = str(item.get("plain_text", ""))
        href = item.get("href")
        if href and text:
            parts.append(f"[{text}]({href})")
        else:
            parts.append(text)
    return "".join(parts).strip()


def _page_title(page: dict[str, Any]) -> str:
    properties = page.get("properties", {})
    for name, prop in properties.items():
        if isinstance(prop, dict) and (prop.get("type") == "title" or name.lower() == "title"):
            title = _plain_text(prop.get("title", []))
            if title:
                return title
    direct_title = _plain_text(page.get("title", []))
    return direct_title or "Страница Notion без названия"


def _page_status(page: dict[str, Any]) -> str:
    """Return the Notion status/select label when the database exposes it."""
    properties = page.get("properties", {})
    if not isinstance(properties, dict):
        return ""
    for name, prop in properties.items():
        if not isinstance(prop, dict) or str(name).casefold() not in {"статус", "status"}:
            continue
        property_type = str(prop.get("type", ""))
        value = prop.get(property_type, {})
        if isinstance(value, dict):
            return str(value.get("name", ""))
    return ""


def _clean_markdown(lines: list[str]) -> str:
    """Drop screenshot labels without URLs and collapse repeated blank lines."""
    cleaned: list[str] = []
    previous_was_quote = False
    for line in lines:
        if SCREENSHOT_PLACEHOLDER_RE.search(line) and not HTTP_URL_RE.search(line):
            line = SCREENSHOT_PLACEHOLDER_RE.sub("", line)
        line = line.rstrip()
        if not line.strip():
            if cleaned and cleaned[-1].strip():
                cleaned.append("")
            previous_was_quote = False
            continue
        is_quote = line.lstrip().startswith(">") if line.strip() else False
        if line.strip() and cleaned and cleaned[-1].strip() and is_quote != previous_was_quote:
            cleaned.append("")
        previous_was_quote = is_quote
        cleaned.append(line)
    return "\n".join(cleaned).strip()


def _page_to_markdown(
    notion: Client,
    page_id: str,
    page_title: str,
) -> tuple[str, tuple[NotionImage, ...]]:
    lines: list[str] = []
    images: list[NotionImage] = []
    headings: list[str] = []
    numbered_counters: dict[int, int] = {}

    def visit(parent_id: str, depth: int = 0, in_table: bool = False) -> None:
        numbered_counters.pop(depth, None)
        table_header_written = False
        for block in _iter_children(notion, parent_id):
            block_type = str(block.get("type", ""))
            if block_type != "numbered_list_item":
                numbered_counters.pop(depth, None)
            payload = block.get(block_type, {}) or {}
            prefix = "  " * depth
            text = _plain_text(payload.get("rich_text", []))

            if block_type in {"heading_1", "heading_2", "heading_3"}:
                level = int(block_type[-1])
                if text:
                    headings[:] = headings[: level - 1]
                    headings.append(text)
                    lines.extend(["", f"{'#' * level} {text}", ""])
            elif block_type == "paragraph":
                if text:
                    lines.extend([prefix + text, ""])
            elif block_type == "bulleted_list_item":
                if text:
                    lines.append(f"{prefix}- {text}")
            elif block_type == "numbered_list_item":
                numbered_counters[depth] = numbered_counters.get(depth, 0) + 1
                if text:
                    lines.append(f"{prefix}{numbered_counters[depth]}. {text}")
            elif block_type == "to_do":
                checked = "x" if payload.get("checked") else " "
                if text:
                    lines.append(f"{prefix}- [{checked}] {text}")
            elif block_type == "callout":
                icon = payload.get("icon") or {}
                emoji = icon.get("emoji", "") if isinstance(icon, dict) else ""
                if text:
                    lines.append(f"{prefix}> {emoji} {text}".rstrip())
            elif block_type == "quote":
                if text:
                    lines.append(f"{prefix}> {text}")
            elif block_type == "code":
                language = str(payload.get("language", "text"))
                fence = "```" if "```" not in text else "````"
                lines.extend([f"{prefix}{fence}{language}", text, f"{prefix}{fence}", ""])
            elif block_type == "divider":
                lines.extend(["", "---", ""])
            elif block_type == "child_page":
                child_title = str(payload.get("title", "Вложенная страница"))
                lines.extend(["", f"{'#' * min(depth + 2, 6)} {child_title}", ""])
            elif block_type == "table_row":
                cells = payload.get("cells", [])
                cell_text = [
                    _plain_text(cell).replace("|", r"\|").replace("\n", " ")
                    for cell in cells
                ]
                lines.append(prefix + "| " + " | ".join(cell_text) + " |")
                if in_table and cell_text and not table_header_written:
                    lines.append(prefix + "| " + " | ".join("---" for _ in cell_text) + " |")
                    table_header_written = True
            elif block_type == "image":
                caption = _plain_text(payload.get("caption", []))
                block_id = str(block.get("id", ""))
                if block_id and payload.get("type") == "file":
                    images.append(
                        NotionImage(
                            block_id=block_id,
                            section=" > ".join([page_title, *headings]),
                            caption=caption,
                            position=len(images),
                        )
                    )
            elif block_type == "bookmark":
                url = str(payload.get("url", ""))
                caption = _plain_text(payload.get("caption", [])) or url
                if url:
                    lines.append(f"{prefix}[{caption}]({url})")
            elif block_type == "link_to_page":
                page_ref = payload.get("page_id") or payload.get("database_id") or ""
                if page_ref:
                    lines.append(f"{prefix}Связанная страница: {page_ref}")
            elif text:
                lines.append(prefix + text)

            if block.get("has_children"):
                child_depth = depth + 1 if block_type in {
                    "bulleted_list_item", "numbered_list_item", "to_do", "toggle", "callout"
                } else depth
                visit(str(block["id"]), child_depth, in_table=block_type == "table")

    visit(page_id)
    return _clean_markdown(lines), tuple(images)


def _iter_children(notion: Client, block_id: str) -> Iterator[dict[str, Any]]:
    cursor: str | None = None
    while True:
        response = notion.blocks.children.list(
            block_id=block_id,
            page_size=PAGE_SIZE,
            **({"start_cursor": cursor} if cursor else {}),
        )
        yield from response.get("results", [])
        if not response.get("has_more"):
            break
        cursor = response.get("next_cursor")
        if not cursor:
            LOGGER.warning("Notion вернул has_more без next_cursor для block_id=%s", block_id)
            break


def _iter_database_pages(notion: Client, data_source_id: str) -> Iterator[dict[str, Any]]:
    cursor: str | None = None
    while True:
        response = notion.data_sources.query(
            data_source_id=data_source_id,
            page_size=PAGE_SIZE,
            result_type="page",
            **({"start_cursor": cursor} if cursor else {}),
        )
        yield from response.get("results", [])
        if not response.get("has_more"):
            break
        cursor = response.get("next_cursor")
        if not cursor:
            LOGGER.warning("Notion вернул has_more без next_cursor для data_source_id=%s", data_source_id)
            break


def _database_data_source_ids(notion: Client, database_id: str) -> list[str]:
    database = notion.databases.retrieve(database_id=database_id)
    sources = database.get("data_sources", [])
    source_ids = [str(item["id"]) for item in sources if item.get("id")]
    if source_ids:
        return source_ids

    raise NotionLoadError(
        f"У базы Notion {database_id} API не вернул data_source_id. "
        "Проверьте, что это ID базы, интеграция подключена к ней и Notion API вернул актуальную структуру."
    )


def _document_from_page(notion: Client, page: dict[str, Any]) -> NotionDocument:
    page_id = str(page.get("id", ""))
    if not page_id:
        raise NotionLoadError("Notion вернул страницу без id.")
    title = _page_title(page)
    markdown, images = _page_to_markdown(notion, page_id, title)
    return NotionDocument(
        page_id=page_id,
        title=title,
        url=str(page.get("url", "")),
        last_edited_time=str(page.get("last_edited_time", "")),
        markdown=markdown,
        status=_page_status(page),
        images=images,
    )


def create_notion_client(settings: Settings) -> Client:
    """Build the official Notion SDK client using the configured integration."""
    settings.require_notion_source()
    return Client(
        auth=settings.notion_token,
        notion_version=NOTION_API_VERSION,
        timeout_ms=30_000,
        retry=RetryOptions(
            max_retries=5,
            initial_retry_delay_ms=500,
            max_retry_delay_ms=120_000,
        ),
    )


def resolve_image_url(settings: Settings, block_id: str) -> str:
    """Refresh an image's temporary Notion URL immediately before delivery."""
    notion = create_notion_client(settings)
    try:
        block = notion.blocks.retrieve(block_id=block_id)
    finally:
        notion.close()

    if block.get("type") != "image":
        raise NotionLoadError("Блок Notion больше не является изображением.")
    payload = block.get("image", {})
    if not isinstance(payload, dict):
        raise NotionLoadError("Notion вернул некорректный блок изображения.")
    file_type = str(payload.get("type", ""))
    if file_type != "file":
        raise NotionLoadError("Для отправки поддерживаются загруженные в Notion изображения.")
    file_data = payload.get(file_type, {})
    image_url = str(file_data.get("url", "")) if isinstance(file_data, dict) else ""
    parsed_url = urlsplit(image_url)
    if parsed_url.scheme != "https" or not parsed_url.hostname:
        raise NotionLoadError("Notion не вернул доступную HTTPS-ссылку на изображение.")
    hostname = parsed_url.hostname.casefold()
    if not (hostname.startswith("prod-files-secure.s3.") and hostname.endswith(".amazonaws.com")):
        raise NotionLoadError("Notion вернул незнакомый хост изображения; ссылка не отправлена.")
    return image_url


def load_documents(settings: Settings) -> list[NotionDocument]:
    """Fetch all configured pages, including nested child blocks, from Notion."""
    notion = create_notion_client(settings)
    try:
        pages: list[dict[str, Any]] = []
        if settings.notion_database_id:
            for data_source_id in _database_data_source_ids(notion, settings.notion_database_id):
                pages.extend(_iter_database_pages(notion, data_source_id))
        else:
            for page_id in settings.notion_page_ids:
                pages.append(notion.pages.retrieve(page_id=page_id))

        documents: list[NotionDocument] = []
        seen_page_ids: set[str] = set()
        for page in pages:
            page_id = str(page.get("id", ""))
            if not page_id or page_id in seen_page_ids:
                continue
            seen_page_ids.add(page_id)
            document = _document_from_page(notion, page)
            if document.markdown.strip():
                documents.append(document)
            else:
                LOGGER.info("На странице %r нет текстовых блоков; пропускаю", document.title)
        return documents
    except Exception as exc:
        LOGGER.exception("Ошибка чтения Notion API")
        raise NotionLoadError(
            "Не удалось загрузить Notion. Проверьте токен, ID и доступ интеграции к выбранным страницам. "
            "Официальный SDK повторяет временные ошибки и rate limit (429) с задержкой."
        ) from exc
    finally:
        notion.close()

