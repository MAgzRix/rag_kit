"""Private Telegram interface for the local Notion retrieval system."""

from __future__ import annotations

import asyncio
import html
import logging
import re
import sys
import time
from pathlib import Path

from telegram import Update
from telegram.constants import ParseMode
from telegram.ext import Application, CommandHandler, ContextTypes, MessageHandler, filters

from config import Settings
from main import ask
from notion_loader import resolve_image_url
from text_cleaning import strip_visual_artifacts


LOGGER = logging.getLogger(__name__)
TELEGRAM_TOKEN_URL_RE = re.compile(r"(?i)(https://api\.telegram\.org/bot)[^/\s\"']+")
MARKDOWN_LINK_RE = re.compile(r"\[([^\]]+)\]\((https?://[^)\s]+)\)")
PENDING_CLARIFICATION_KEY = "pending_registration_clarification"
CLARIFICATION_TTL_SECONDS = 10 * 60
NEW_QUESTION_RE = re.compile(r"\b(?:как|где|когда|сколько|почему|что|зачем)\b|\?", re.IGNORECASE | re.UNICODE)


class _SecretUrlFilter(logging.Filter):
    """Redact Bot API tokens if a dependency includes a request URL in a log."""

    def filter(self, record: logging.LogRecord) -> bool:
        message = record.getMessage()
        redacted = TELEGRAM_TOKEN_URL_RE.sub(r"\1[REDACTED]", message)
        if redacted != message:
            record.msg = redacted
            record.args = ()
        return True


def _user_id(update: Update) -> int | None:
    user = update.effective_user
    return user.id if user else None


def _is_allowed(update: Update, settings: Settings) -> bool:
    telegram_user_id = _user_id(update)
    return telegram_user_id is not None and telegram_user_id in settings.telegram_allowed_user_ids


async def start_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    message = update.effective_message
    if message is None:
        return
    settings: Settings = context.application.bot_data["settings"]
    if _is_allowed(update, settings):
        await message.reply_text(
            "Привет! Задай вопрос по подключённой базе Notion. Я верну найденные фрагменты и ссылки на источники."
        )
    else:
        await message.reply_text(
            "Доступ пока не настроен. Отправь /whoami, добавь показанный ID в "
            "TELEGRAM_ALLOWED_USER_IDS файла .env и перезапусти бота."
        )


async def whoami_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    del context
    message = update.effective_message
    telegram_user_id = _user_id(update)
    if message is None or telegram_user_id is None:
        return
    await message.reply_text(
        f"Твой Telegram user ID: {telegram_user_id}\n"
        "Добавь это число в TELEGRAM_ALLOWED_USER_IDS в .env, затем перезапусти бота."
    )


def _inline_as_html(text: str) -> str:
    links: list[str] = []

    def save_link(match: re.Match[str]) -> str:
        index = len(links)
        links.append(
            f'<a href="{html.escape(match.group(2), quote=True)}">'
            f"{html.escape(match.group(1))}</a>"
        )
        return f"__NOTION_LINK_{index}__"

    text = MARKDOWN_LINK_RE.sub(save_link, text.replace("`", ""))
    escaped = html.escape(text)
    escaped = re.sub(r"\*\*(.*?)\*\*", r"<b>\1</b>", escaped)
    for index, link in enumerate(links):
        escaped = escaped.replace(f"__NOTION_LINK_{index}__", link)
    return escaped


def _table_cells(line: str) -> list[str]:
    escaped_pipe = "\x00"
    content = line.strip().strip("|").replace(r"\|", escaped_pipe)
    return [cell.strip().replace(escaped_pipe, "|") for cell in content.split("|")]


def _render_markdown_table(table_lines: list[str]) -> list[str]:
    rows = [
        _table_cells(line)
        for line in table_lines
        if line.strip()
        and not re.fullmatch(r"\|?\s*:?-{2,}:?\s*(?:\|\s*:?-{2,}:?\s*)+\|?", line.strip())
    ]
    if len(rows) < 2:
        return ["• " + " · ".join(_inline_as_html(cell) for cell in row) for row in rows]

    headers = rows[0]
    rendered: list[str] = []
    for row in rows[1:]:
        if len(row) == 2:
            rendered.append(f"• <b>{_inline_as_html(row[0])}:</b> {_inline_as_html(row[1])}")
            continue
        fields = []
        for index, value in enumerate(row):
            label = headers[index] if index < len(headers) else f"Поле {index + 1}"
            fields.append(f"<b>{_inline_as_html(label)}:</b> {_inline_as_html(value)}")
        rendered.append("• " + " · ".join(fields))
    return rendered


def _excerpt_as_html(text: str) -> str:
    """Render Markdown lists, tables, emphasis, and callouts as safe Telegram HTML."""
    text = re.sub(r"(?s)```[^\n]*\n?(.*?)```", lambda match: match.group(1), text)
    text = strip_visual_artifacts(text)
    lines = text.splitlines()
    rendered_lines: list[str] = []
    index = 0
    while index < len(lines):
        stripped = lines[index].strip()
        if not stripped:
            if rendered_lines and rendered_lines[-1] != "":
                rendered_lines.append("")
            index += 1
            continue

        if stripped.startswith("|"):
            table_lines: list[str] = []
            while index < len(lines) and lines[index].strip().startswith("|"):
                table_lines.append(lines[index].strip())
                index += 1
            rendered_lines.extend(_render_markdown_table(table_lines))
            continue

        if stripped.startswith(">"):
            callout_lines: list[str] = []
            while index < len(lines) and lines[index].strip().startswith(">"):
                callout_lines.append(_inline_as_html(re.sub(r"^\s*>\s?", "", lines[index])))
                index += 1
            rendered_lines.append("<blockquote>" + "\n".join(callout_lines) + "</blockquote>")
            continue

        stripped = re.sub(r"^#{1,6}\s*", "", stripped)
        if re.match(r"^[-*]\s+", stripped):
            stripped = "• " + re.sub(r"^[-*]\s+", "", stripped)
        rendered_lines.append(_inline_as_html(stripped))
        index += 1
    return "\n".join(rendered_lines).strip()


def _format_result(result: dict[str, object]) -> str:
    if not result.get("found"):
        return html.escape(
            str(result.get("answer", "В базе знаний Notion не найдено точного ответа на этот вопрос."))
        )

    lines: list[str] = []
    for item in result.get("results", []):
        if not isinstance(item, dict):
            continue
        section = str(item.get("section", item.get("title", "Источник")))
        text = str(item.get("text", ""))
        url = str(item.get("url", ""))
        page_title = str(item.get("title", "Инструкция из базы знаний Notion"))
        path_parts = section.split(" > ")
        section_label = path_parts[-1] if path_parts else page_title
        lines.extend([f"📘 <b>{html.escape(page_title)}</b>", f"📂 <b>{html.escape(section_label)}</b>"])
        page_status = str(item.get("status", ""))
        if page_status and page_status.casefold() not in {"актуально", "verified"}:
            lines.append(f"⚠️ <b>Статус в Notion:</b> {html.escape(page_status)}")
        when_match = re.match(r"^\s*Когда:\s*(.+?)(?:\n|$)", text, re.IGNORECASE | re.DOTALL)
        if when_match:
            when_text = when_match.group(1).strip()
            lines.extend([f"🧭 <b>Когда применять:</b> {_inline_as_html(when_text)}", ""])
            text = text[when_match.end() :].lstrip()
        lines.extend([_excerpt_as_html(text)])
        if url:
            lines.extend(["", f'📖 <a href="{html.escape(url, quote=True)}">Открыть полную статью в Notion</a>'])
    return "\n".join(lines)


def _split_telegram_text(text: str, limit: int = 3800) -> list[str]:
    """Split long extractive answers safely below Telegram's message limit."""
    parts: list[str] = []
    current = ""
    for line in text.splitlines(keepends=True):
        while len(line) > limit:
            if current:
                parts.append(current.rstrip())
                current = ""
            parts.append(line[:limit].rstrip())
            line = line[limit:]
        if current and len(current) + len(line) > limit:
            parts.append(current.rstrip())
            current = ""
        current += line
    if current.strip():
        parts.append(current.rstrip())
    return parts or [text[:limit]]


async def text_message(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    message = update.effective_message
    if message is None or not message.text:
        return

    settings: Settings = context.application.bot_data["settings"]
    if not _is_allowed(update, settings):
        await message.reply_text("Нет доступа к базе знаний. Отправь /whoami, чтобы получить свой user ID.")
        return

    search_query = message.text.strip()
    scope: dict[str, object] | None = None
    pending = context.user_data.get(PENDING_CLARIFICATION_KEY)
    if isinstance(pending, dict):
        elapsed = time.time() - float(pending.get("created_at", 0.0))
        if elapsed > CLARIFICATION_TTL_SECONDS:
            context.user_data.pop(PENDING_CLARIFICATION_KEY, None)
        elif len(search_query.split()) <= 8 and not NEW_QUESTION_RE.search(search_query):
            search_query = f"{pending.get('query', '')} {search_query}".strip()
            stored_scope = pending.get("scope")
            scope = stored_scope if isinstance(stored_scope, dict) else None
            context.user_data.pop(PENDING_CLARIFICATION_KEY, None)
        else:
            context.user_data.pop(PENDING_CLARIFICATION_KEY, None)

    status = await message.reply_text("Ищу в локальном индексе Notion…")
    try:
        result = await asyncio.to_thread(ask, search_query, scope)
        if result.get("needs_clarification"):
            clarification_context = result.get("clarification_context")
            if isinstance(clarification_context, dict):
                context.user_data[PENDING_CLARIFICATION_KEY] = {
                    "query": clarification_context.get("query", search_query),
                    "scope": clarification_context.get("scope", {}),
                    "created_at": time.time(),
                }
            response_text = html.escape(str(result.get("answer", "Уточните сценарий.")))
        else:
            context.user_data.pop(PENDING_CLARIFICATION_KEY, None)
            response_text = _format_result(result)
        parts = _split_telegram_text(response_text)
        await status.edit_text(parts[0], parse_mode=ParseMode.HTML, disable_web_page_preview=True)
        for part in parts[1:]:
            continuation = f"↪️ <b>Продолжение инструкции</b>\n{part}"
            await message.reply_text(
                continuation,
                parse_mode=ParseMode.HTML,
                disable_web_page_preview=True,
            )
        if result.get("found"):
            image_failures = 0
            for item in result.get("results", []):
                if not isinstance(item, dict):
                    continue
                for image in item.get("images", []):
                    if not isinstance(image, dict):
                        continue
                    block_id = str(image.get("block_id", ""))
                    if not block_id:
                        continue
                    try:
                        image_url = await asyncio.to_thread(resolve_image_url, settings, block_id)
                        caption = str(image.get("caption", "")).strip()
                        if not caption:
                            section = str(image.get("section", ""))
                            caption = f"Иллюстрация к разделу «{section.split(' > ')[-1]}»" if section else "Иллюстрация из Notion"
                        await message.reply_photo(
                            photo=image_url,
                            caption=caption[:1024],
                            read_timeout=60,
                        )
                    except Exception as exc:
                        image_failures += 1
                        LOGGER.warning(
                            "Не удалось отправить изображение Notion block_id=%s: %s",
                            block_id,
                            type(exc).__name__,
                        )
            if image_failures:
                await message.reply_text(
                    "Текстовый ответ готов, но часть изображений из Notion не удалось отправить. "
                    "Открой ссылку на статью выше, чтобы увидеть их."
                )
    except Exception:
        LOGGER.exception("Ошибка обработки запроса Telegram user_id=%s", _user_id(update))
        await status.edit_text("Не удалось выполнить поиск. Проверь запуск индекса и лог ошибки в терминале.")


async def error_handler(update: object, context: ContextTypes.DEFAULT_TYPE) -> None:
    LOGGER.error("Ошибка обработки Telegram update", exc_info=context.error)
    if isinstance(update, Update) and update.effective_message:
        try:
            await update.effective_message.reply_text("Внутренняя ошибка. Подробности записаны в лог терминала.")
        except Exception:
            LOGGER.exception("Не удалось отправить сообщение об ошибке")


def main() -> int:
    settings = Settings.from_env()
    logging.basicConfig(
        level=getattr(logging, settings.log_level, logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    for handler in logging.getLogger().handlers:
        handler.addFilter(_SecretUrlFilter())
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    if not settings.telegram_bot_token or settings.telegram_bot_token == "secret_replace_me":
        LOGGER.error("Укажи TELEGRAM_BOT_TOKEN в файле .env.")
        return 1

    application = Application.builder().token(settings.telegram_bot_token).build()
    application.bot_data["settings"] = settings
    application.add_handler(CommandHandler("start", start_command, filters=filters.ChatType.PRIVATE))
    application.add_handler(CommandHandler("whoami", whoami_command, filters=filters.ChatType.PRIVATE))
    application.add_handler(
        MessageHandler(filters.ChatType.PRIVATE & filters.TEXT & ~filters.COMMAND, text_message)
    )
    application.add_error_handler(error_handler)

    LOGGER.info(
        "Telegram-бот запущен из %s. Поиск доступен только пользователям из allow-list.",
        Path(__file__).resolve(),
    )
    application.run_polling(allowed_updates=["message"])
    return 0


if __name__ == "__main__":
    sys.exit(main())

