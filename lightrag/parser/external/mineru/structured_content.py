"""Convert MinerU 4.x ``structured_content.json`` into a content list.

MinerU 4.1+ ``/v1/tasks`` result bundles carry ``markdown.md``,
``middle_json.json``, ``structured_content.json`` and ``images/``, but no
``content_list.json``. The IR builder, the cache and the manifest all key on a
root ``content_list.json``, so the client converts the structured content into
one and keeps every original file in the bundle.

Rules a caller can rely on:

- The output uses the item fields of MinerU's own Content List V1 renderer
  (``text`` + ``text_level`` for headings, ``table_body`` and
  ``table_caption`` / ``table_footnote`` for tables, ``img_path`` for
  pictures, ``code_body`` for code, ``list_items`` for lists), so the IR
  builder needs no 4.x branch.
- ``bbox`` is scaled from structured content's 0-1 floats to Content List's
  0-1000 integers, the convention ``MINERU_BBOX_ATTRIBUTES`` defaults to.
- Relative image references are percent-decoded so they name the file on disk
  inside the extracted bundle; ``data:`` and absolute URLs are kept as given.
- A payload that is not a ``{"pages": [...]}`` object raises ``ValueError``:
  a bundle the converter cannot read must fail the parse, not index nothing.
"""

from __future__ import annotations

import re
from typing import Any
from urllib.parse import unquote, urlparse

STRUCTURED_CONTENT_FILENAME = "structured_content.json"

_TITLE_TYPES = frozenset({"doc_title", "paragraph_title"})
_PAGE_AUX_TYPES = frozenset(
    {"header", "footer", "page_number", "aside_text", "page_footnote"}
)
_LIST_MARKER_RE = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s+")
_FENCE_RE = re.compile(
    r"\A(?P<fence>`{3,})[^\n]*\n(?P<body>.*?)\n?(?P=fence)\s*\Z", re.S
)


def structured_content_to_content_list(payload: Any) -> list[dict[str, Any]]:
    """Return a Content List V1 style list for a ``structured_content`` payload."""
    if not isinstance(payload, dict) or not isinstance(payload.get("pages"), list):
        raise ValueError(
            "MinerU structured_content.json must be an object with a 'pages' list"
        )
    items: list[dict[str, Any]] = []
    for page in payload["pages"]:
        if not isinstance(page, dict):
            continue
        page_idx = page.get("page_idx")
        blocks = page.get("blocks")
        if not isinstance(blocks, list):
            continue
        for block in blocks:
            if not isinstance(block, dict):
                continue
            item = _convert_block(block)
            if item is None:
                continue
            bbox = _scale_bbox(block.get("bbox"))
            if bbox is not None:
                item["bbox"] = bbox
            if isinstance(page_idx, int):
                item["page_idx"] = page_idx
            items.append(item)
    return items


def _convert_block(block: dict[str, Any]) -> dict[str, Any] | None:
    block_type = str(block.get("type") or "")
    content = block.get("content")
    text = content if isinstance(content, str) else ""

    if block_type in _TITLE_TYPES:
        try:
            level = int(block.get("level") or 1)
        except (TypeError, ValueError):
            level = 1
        return {"type": "text", "text": text, "text_level": max(level, 1)}
    if block_type == "text":
        return {"type": "text", "text": text}
    if block_type == "ref_text":
        return {"type": "list", "sub_type": "ref_text", "list_items": [text]}
    if block_type in _PAGE_AUX_TYPES:
        return {"type": block_type, "text": text}
    if block_type == "equation":
        item: dict[str, Any] = {
            "type": "equation",
            "img_path": _image_path(block),
        }
        if text.strip():
            item["text"] = text.strip()
            item["text_format"] = "latex"
        return item
    if block_type == "list":
        return {
            "type": "list",
            "sub_type": str(block.get("sub_type") or "text"),
            "list_items": _list_items(text, strip_markers=True),
        }
    if block_type == "index":
        return {"type": "index", "list_items": _list_items(text, strip_markers=False)}
    if block_type == "image":
        item = {
            "type": "image",
            "img_path": _image_path(block),
            "image_caption": _annotations(block.get("captions")),
            "image_footnote": _annotations(block.get("footnotes")),
        }
        if text.strip():
            item["content"] = text
        if block.get("sub_type"):
            item["sub_type"] = block["sub_type"]
        return item
    if block_type == "table":
        item = {
            "type": "table",
            "img_path": _image_path(block),
            "table_caption": _annotations(block.get("captions")),
            "table_footnote": _annotations(block.get("footnotes")),
        }
        if text.strip():
            item["table_body"] = text
        return item
    if block_type == "chart":
        item = {
            "type": "chart",
            "img_path": _image_path(block),
            "content": text,
            "chart_caption": _annotations(block.get("captions")),
            "chart_footnote": _annotations(block.get("footnotes")),
        }
        if block.get("sub_type"):
            item["sub_type"] = block["sub_type"]
        return item
    if block_type == "code":
        return {
            "type": "code",
            "sub_type": "algorithm" if block.get("sub_type") == "algorithm" else "code",
            "code_body": _unfence(text),
            "code_caption": _annotations(block.get("captions")),
            "code_footnote": _annotations(block.get("footnotes")),
        }
    # A block type this converter does not know yet keeps its text, so the
    # IR builder's text fallback still indexes it.
    if not block_type:
        return None
    return {"type": block_type, "text": text}


def _scale_bbox(bbox: Any) -> list[int] | None:
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        return None
    try:
        return [int(float(value) * 1000) for value in bbox]
    except (TypeError, ValueError):
        return None


def _image_path(block: dict[str, Any]) -> str:
    source = block.get("image_source")
    if not isinstance(source, str) or not source:
        return ""
    if source.startswith("data:") or urlparse(source).scheme in {"http", "https"}:
        return source
    return unquote(source)


def _annotations(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    texts: list[str] = []
    for entry in value:
        content = entry.get("content") if isinstance(entry, dict) else entry
        if isinstance(content, str) and content.strip():
            texts.append(content)
    return texts


def _list_items(text: str, *, strip_markers: bool) -> list[str]:
    items: list[str] = []
    for line in text.splitlines():
        if not line.strip():
            continue
        items.append(_LIST_MARKER_RE.sub("", line, count=1) if strip_markers else line)
    return items


def _unfence(text: str) -> str:
    match = _FENCE_RE.match(text.strip())
    return match.group("body") if match else text


__all__ = ["STRUCTURED_CONTENT_FILENAME", "structured_content_to_content_list"]
