"""Small typed objects shared by the Notion loader and the indexer."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class NotionImage:
    """Reference to a Notion image block; signed URLs are never persisted."""

    block_id: str
    section: str
    caption: str
    position: int


@dataclass(frozen=True, slots=True)
class NotionDocument:
    page_id: str
    title: str
    url: str
    last_edited_time: str
    markdown: str
    status: str = ""
    images: tuple[NotionImage, ...] = ()


@dataclass(frozen=True, slots=True)
class TextChunk:
    page_id: str
    title: str
    url: str
    last_edited_time: str
    position: int
    section: str
    text: str
    status: str = ""

