"""Remove non-text Notion assets from Markdown before indexing or display."""

from __future__ import annotations

import re


NOTION_ASSET_MARKER_RE = re.compile(
    r"(?:notion-file-block:|prod-files-secure\.s3\.|X-Amz-(?:Algorithm|Credential|Date|Expires|Signature|Security-Token))",
    re.IGNORECASE,
)
SCREENSHOT_PLACEHOLDER_RE = re.compile(
    r"\[\s*(?:скрин(?:шот)?|screenshot)\b[^\]]*\]",
    re.IGNORECASE,
)
MARKDOWN_IMAGE_RE = re.compile(r"!\[[^\]]*\]\s*\\?\([^)]*\)", re.IGNORECASE)
IMAGE_LINE_RE = re.compile(r"(?im)^\s*!\[[^\]]*\].*(?:\n|$)")
LONG_URL_FRAGMENT_RE = re.compile(r"(?m)^\s*[A-Za-z0-9%+/_=?&=.#:-]{120,}\s*$")


def strip_visual_artifacts(text: str) -> str:
    """Drop image-only paragraphs and placeholders while preserving nearby text.

    Notion image links are temporary signed URLs and may span multiple wrapped
    lines in older indexes. Removing their whole Markdown paragraph is more
    reliable than trying to display or partially parse those URLs.
    """
    paragraphs = re.split(r"\n[ \t]*\n+", text.replace("\r\n", "\n"))
    cleaned: list[str] = []
    for paragraph in paragraphs:
        if NOTION_ASSET_MARKER_RE.search(paragraph):
            continue
        paragraph = SCREENSHOT_PLACEHOLDER_RE.sub("", paragraph)
        paragraph = MARKDOWN_IMAGE_RE.sub("", paragraph)
        paragraph = IMAGE_LINE_RE.sub("", paragraph)
        paragraph = LONG_URL_FRAGMENT_RE.sub("", paragraph)
        paragraph = "\n".join(line.rstrip() for line in paragraph.splitlines()).strip()
        if paragraph:
            cleaned.append(paragraph)
    return "\n\n".join(cleaned)
