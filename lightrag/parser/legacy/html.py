"""Readable-text extraction for ``.html`` / ``.htm`` files (legacy engine).

The legacy engine used to decode an HTML upload as plain text, so the stored
document — and every chunk, entity-extraction prompt and embedding built from
it — carried the markup verbatim: tag soup, attribute values, inline CSS and
JavaScript, cookie banners in ``<noscript>``, navigation menus. This module
turns the page into the text a reader sees, in the shape the other legacy
extractors already produce:

- Text that is never rendered is dropped: ``<script>``, ``<style>``,
  ``<template>``, ``<noscript>``, embedded media and ``<svg>``, ``<nav>``
  menus, ``<select>`` option lists, comments, and any element marked hidden
  (the ``hidden`` attribute, ``aria-hidden="true"``, or an inline
  ``display: none`` / ``visibility: hidden`` style).
- Block elements become paragraphs separated by a blank line, and runs of
  whitespace inside them collapse to one space, as a browser renders them.
  ``<br>`` keeps its line break.
- Headings keep their level as Markdown ``#`` markers, list items become
  ``-`` / ``1.`` items indented by nesting depth, and block quotes get a
  ``>`` prefix, so the paragraph-aware chunkers still see the structure.
- ``<pre>`` keeps its whitespace inside a fenced code block, naming the
  language from a ``language-*`` / ``lang-*`` class when one is given.
- Tables use the legacy DOCX / PPTX convention: one line per row, cells
  joined by a tab and escaped by ``_escape_table_cell``. ``colspan`` pads the
  row with empty cells and ``rowspan`` repeats the cell's text in the rows it
  covers, so every column stays aligned. A table nested in a cell is read
  into that cell as text.
- The ``<title>`` becomes the first paragraph unless the first heading
  already says the same thing.
- Named and numeric character references (``&amp;``, ``&mdash;``) are decoded.

Decoding: a byte order mark wins, then UTF-8. Only bytes that are not valid
UTF-8 are decoded with the charset a ``<meta>`` tag in the first 1024 bytes
declares, so a page mislabelled as ``iso-8859-1`` but saved as UTF-8 (a
common editor default) still reads correctly.

The ``colspan`` / ``rowspan`` padding grows with numbers in the markup, not
with its size, so it is charged to a budget proportional to the input and a
page that exceeds it is refused instead of expanding without bound.
"""

from __future__ import annotations

import codecs
import re
from html.parser import HTMLParser

from lightrag.parser.legacy.extractors import (
    LegacyExtractionError,
    _escape_table_cell,
    _ipynb_code_fence,
)
from lightrag.parser.text_decoding import TextDecodeError, decode_text_bytes

# Elements whose content is never part of the rendered text. ``embed`` and the
# other void elements carry no content, so they need no entry.
_SKIPPED_TAGS = frozenset(
    {
        "script",
        "style",
        "noscript",
        "template",
        "svg",
        "canvas",
        "iframe",
        "object",
        "audio",
        "video",
        "nav",
        "select",
        "datalist",
    }
)

# HTML void elements: never closed, so never pushed on an element stack.
_VOID_TAGS = frozenset(
    {
        "area",
        "base",
        "br",
        "col",
        "embed",
        "hr",
        "img",
        "input",
        "link",
        "meta",
        "param",
        "source",
        "track",
        "wbr",
    }
)

# Elements that start and end a paragraph of their own.
_BLOCK_TAGS = frozenset(
    {
        "address",
        "article",
        "aside",
        "blockquote",
        "body",
        "caption",
        "dd",
        "details",
        "dialog",
        "div",
        "dl",
        "dt",
        "fieldset",
        "figcaption",
        "figure",
        "footer",
        "form",
        "h1",
        "h2",
        "h3",
        "h4",
        "h5",
        "h6",
        "header",
        "hgroup",
        "hr",
        "html",
        "legend",
        "li",
        "main",
        "ol",
        "p",
        "pre",
        "section",
        "summary",
        "table",
        "ul",
    }
)

_HEADING_LEVELS = {f"h{n}": n for n in range(1, 7)}
_CELL_TAGS = frozenset({"td", "th"})
# HTML caps colspan at 1000 and rowspan at 65534; larger values are clamped.
_MAX_COLSPAN = 1000
_MAX_ROWSPAN = 65534
# Expansion allowed on top of the input size before a page is refused.
_EXPANSION_FLOOR = 1 << 20

_WHITESPACE = re.compile(r"\s+")
_HIDDEN_STYLE = re.compile(
    r"(?:^|;)\s*(?:display\s*:\s*none|visibility\s*:\s*hidden)\b", re.IGNORECASE
)
_CODE_LANGUAGE = re.compile(r"(?:^|\s)(?:language|lang)-([\w+#.-]+)")
_META_CHARSET = re.compile(
    rb"<meta\b[^>]*?charset\s*=\s*[\"']?\s*([A-Za-z0-9_.:-]+)", re.IGNORECASE
)
# Labels the HTML standard decodes as windows-1252, which is a superset of
# them: a page labelled latin-1 that uses a curly quote still decodes.
_WINDOWS_1252_LABELS = frozenset({"latin1", "iso8859-1", "ascii"})


def _attr(attrs: list[tuple[str, str | None]], name: str) -> str | None:
    for key, value in attrs:
        if key == name:
            return "" if value is None else value
    return None


def _is_hidden(attrs: list[tuple[str, str | None]]) -> bool:
    if _attr(attrs, "hidden") is not None:
        return True
    if (_attr(attrs, "aria-hidden") or "").strip().lower() == "true":
        return True
    return bool(_HIDDEN_STYLE.search(_attr(attrs, "style") or ""))


def _span(attrs: list[tuple[str, str | None]], name: str, limit: int) -> int:
    raw = (_attr(attrs, name) or "").strip()
    match = re.match(r"\d+", raw)
    if not match:
        return 1
    return max(1, min(int(match.group()), limit))


class _Table:
    """Rows of one table being read, plus the cells rowspan carries down."""

    def __init__(self) -> None:
        self.rows: list[list[str]] = []
        self.row: list[str] | None = None
        self.cell: list[str] | None = None
        self.cell_colspan = 1
        self.cell_rowspan = 1
        self.caption: list[str] = []
        self.in_caption = False
        # column -> (rows still covered, text repeated in them)
        self.carried: dict[int, tuple[int, str]] = {}


class _HtmlTextCollector(HTMLParser):
    def __init__(self, budget: int) -> None:
        super().__init__(convert_charrefs=True)
        self._budget = budget
        self.blocks: list[str] = []
        self.title_parts: list[str] = []
        self.first_heading: str | None = None
        self._in_title = False
        self._buf: list[str] = []
        # Open elements inside a skipped subtree; empty when not skipping.
        self._skip_stack: list[str] = []
        self._heading: int | None = None
        self._lists: list[list] = []  # [tag, next ordinal]
        self._marker: str | None = None
        self._quote_depth = 0
        self._pre_depth = 0
        self._pre_buf: list[str] = []
        self._pre_language = ""
        self._tables: list[_Table] = []
        self._last_was_list_item = False

    # -- budget ---------------------------------------------------------
    def _spend(self, amount: int) -> None:
        self._budget -= amount
        if self._budget < 0:
            raise LegacyExtractionError(
                "Refusing HTML document: its table colspan/rowspan attributes "
                "expand to far more text than the file contains"
            )

    # -- paragraphs -----------------------------------------------------
    def _flush(self) -> None:
        if self._tables:
            return
        text = "".join(self._buf)
        self._buf = []
        lines = [_WHITESPACE.sub(" ", line).strip() for line in text.split("\n")]
        lines = [line for line in lines if line]
        if not lines:
            return
        if self._heading is not None:
            heading = " ".join(lines)
            if self.first_heading is None:
                self.first_heading = heading
            self._emit("#" * self._heading + " " + heading)
            return
        if self._lists:
            indent = "  " * (len(self._lists) - 1)
            marker = self._marker
            self._marker = None
            pad = indent + " " * len(marker) if marker else indent + "  "
            first = (indent + marker if marker else pad) + lines[0]
            lines = [first] + [pad + line for line in lines[1:]]
            self._emit("\n".join(lines), list_item=True)
            return
        self._emit("\n".join(lines))

    def _emit(self, block: str, list_item: bool = False) -> None:
        if self._quote_depth:
            prefix = "> " * self._quote_depth
            block = "\n".join(prefix + line for line in block.split("\n"))
        if list_item and self._last_was_list_item:
            # Items of one list stay on consecutive lines.
            self.blocks[-1] += "\n" + block
        else:
            self.blocks.append(block)
        self._last_was_list_item = list_item

    # -- tables ---------------------------------------------------------
    def _fill_carried(self, table: _Table) -> None:
        row = table.row
        while row is not None and len(row) in table.carried:
            column = len(row)
            remaining, text = table.carried[column]
            self._spend(len(text) + 1)
            row.append(text)
            if remaining <= 1:
                del table.carried[column]
            else:
                table.carried[column] = (remaining - 1, text)

    def _end_cell(self, table: _Table) -> None:
        if table.cell is None:
            return
        text = "".join(table.cell)
        lines = [_WHITESPACE.sub(" ", line).strip() for line in text.split("\n")]
        text = _escape_table_cell("\n".join(line for line in lines if line))
        assert table.row is not None
        start = len(table.row)
        table.row.append(text)
        if table.cell_colspan > 1:
            self._spend(table.cell_colspan - 1)
            table.row.extend([""] * (table.cell_colspan - 1))
        if table.cell_rowspan > 1:
            for column in range(start, start + table.cell_colspan):
                table.carried[column] = (
                    table.cell_rowspan - 1,
                    text if column == start else "",
                )
        table.cell = None
        self._fill_carried(table)

    def _start_row(self, table: _Table) -> None:
        self._end_row(table)
        table.row = []
        self._fill_carried(table)

    def _end_row(self, table: _Table) -> None:
        self._end_cell(table)
        if table.row is None:
            return
        # Columns a rowspan still covers past this row's last cell.
        for column in sorted(c for c in table.carried if c >= len(table.row)):
            while len(table.row) < column:
                self._spend(1)
                table.row.append("")
            self._fill_carried(table)
        table.rows.append(table.row)
        table.row = None

    def _start_cell(self, table: _Table, attrs) -> None:
        if table.row is None:
            self._start_row(table)
        self._end_cell(table)
        table.cell = []
        table.cell_colspan = _span(attrs, "colspan", _MAX_COLSPAN)
        table.cell_rowspan = _span(attrs, "rowspan", _MAX_ROWSPAN)

    def _cell_write(self, text: str) -> None:
        """Write into the innermost cell that accepts text, if any."""
        for table in reversed(self._tables):
            if table.in_caption:
                table.caption.append(text)
                return
            if table.cell is not None:
                table.cell.append(text)
                return
        # Text between rows of the outermost table: a browser shows it
        # before the table, so it goes to the paragraph flushed there.
        self._buf.append(text)

    def _end_table(self) -> None:
        table = self._tables.pop()
        self._end_row(table)
        if self._tables:
            # Nested: the inner table's text joins the enclosing cell.
            parts = []
            caption = _WHITESPACE.sub(" ", "".join(table.caption)).strip()
            if caption:
                parts.append(caption)
            for row in table.rows:
                parts.extend(cell for cell in row if cell)
            self._cell_write(" " + " ".join(parts) + " ")
            return
        self._flush()
        caption = _WHITESPACE.sub(" ", "".join(table.caption)).strip()
        if caption:
            self._emit(caption)
        width = max((len(row) for row in table.rows), default=0)
        lines = []
        for row in table.rows:
            if not any(row):
                continue
            row = row + [""] * (width - len(row))
            lines.append("\t".join(row))
        if lines:
            self._emit("\n".join(lines))

    # -- parser callbacks -----------------------------------------------
    def handle_starttag(self, tag: str, attrs) -> None:
        if self._skip_stack:
            if tag not in _VOID_TAGS:
                self._skip_stack.append(tag)
            return
        if tag in _SKIPPED_TAGS or (tag not in _VOID_TAGS and _is_hidden(attrs)):
            if tag not in _VOID_TAGS:
                self._skip_stack.append(tag)
            return
        if tag == "title" and not self._tables:
            self._in_title = True
            return

        if self._tables:
            self._table_starttag(tag, attrs)
            return

        if tag == "br":
            if self._pre_depth:
                self._pre_buf.append("\n")
            else:
                self._buf.append("\n")
            return
        if tag == "pre":
            self._flush()
            self._pre_depth += 1
            if self._pre_depth == 1:
                self._pre_buf = []
                self._pre_language = _code_language(attrs)
            return
        if self._pre_depth:
            if tag == "code" and not self._pre_language:
                self._pre_language = _code_language(attrs)
            return
        if tag == "table":
            self._flush()
            self._tables.append(_Table())
            return
        if tag in _BLOCK_TAGS:
            self._flush()
        if tag in _HEADING_LEVELS:
            self._heading = _HEADING_LEVELS[tag]
        elif tag in ("ul", "ol"):
            start = _attr(attrs, "start") or ""
            first = int(start) if re.fullmatch(r"-?\d{1,9}", start.strip()) else 1
            self._lists.append([tag, first])
        elif tag == "li":
            if self._lists:
                current = self._lists[-1]
                if current[0] == "ol":
                    value = _attr(attrs, "value") or ""
                    if re.fullmatch(r"-?\d{1,9}", value.strip()):
                        current[1] = int(value)
                    self._marker = f"{current[1]}. "
                    current[1] += 1
                else:
                    self._marker = "- "
            else:
                self._marker = None
        elif tag == "blockquote":
            self._quote_depth += 1

    def _table_starttag(self, tag: str, attrs) -> None:
        table = self._tables[-1]
        if tag == "table":
            self._cell_write(" ")
            self._tables.append(_Table())
        elif tag == "caption":
            table.in_caption = True
        elif tag == "tr":
            self._start_row(table)
        elif tag in _CELL_TAGS:
            self._start_cell(table, attrs)
        elif tag == "br" or tag in _BLOCK_TAGS:
            self._cell_write("\n")

    def handle_endtag(self, tag: str) -> None:
        if self._skip_stack:
            if tag in self._skip_stack:
                while self._skip_stack.pop() != tag:
                    pass
            return
        if tag == "title":
            self._in_title = False
            return

        if self._tables:
            table = self._tables[-1]
            if tag == "table":
                self._end_table()
            elif tag == "caption":
                table.in_caption = False
            elif tag == "tr":
                self._end_row(table)
            elif tag in _CELL_TAGS:
                self._end_cell(table)
            elif tag in _BLOCK_TAGS:
                self._cell_write("\n")
            return

        if tag == "pre":
            if self._pre_depth:
                self._pre_depth -= 1
                if not self._pre_depth:
                    self._emit_pre()
            return
        if self._pre_depth:
            return
        if tag in _BLOCK_TAGS:
            self._flush()
        if tag in _HEADING_LEVELS:
            self._heading = None
        elif tag in ("ul", "ol"):
            if self._lists and self._lists[-1][0] == tag:
                self._lists.pop()
            if not self._lists:
                # The next list starts a block of its own.
                self._last_was_list_item = False
        elif tag == "li":
            self._marker = None
        elif tag == "blockquote" and self._quote_depth:
            self._quote_depth -= 1

    def _emit_pre(self) -> None:
        code = "".join(self._pre_buf).strip("\n")
        self._pre_buf = []
        if not code.strip():
            return
        fence = _ipynb_code_fence(code)
        self._emit(f"{fence}{self._pre_language}\n{code}\n{fence}")

    def handle_data(self, data: str) -> None:
        if self._skip_stack:
            return
        if self._in_title:
            self.title_parts.append(data)
        elif self._tables:
            if self._pre_depth:
                self._cell_write(data)
            else:
                self._cell_write(_WHITESPACE.sub(" ", data))
        elif self._pre_depth:
            self._pre_buf.append(data)
        else:
            self._buf.append(_WHITESPACE.sub(" ", data))

    def close(self) -> None:
        super().close()
        while self._tables:
            self._end_table()
        if self._pre_depth:
            self._pre_depth = 0
            self._emit_pre()
        self._flush()


def _code_language(attrs) -> str:
    match = _CODE_LANGUAGE.search(_attr(attrs, "class") or "")
    return match.group(1) if match else ""


def _decode_html(file_bytes: bytes) -> str:
    try:
        return decode_text_bytes(file_bytes)
    except TextDecodeError as utf8_error:
        match = _META_CHARSET.search(file_bytes[:1024])
        if not match:
            raise LegacyExtractionError(str(utf8_error)) from utf8_error
        label = match.group(1).decode("ascii")
        try:
            codec = codecs.lookup(label).name
        except LookupError as exc:
            raise LegacyExtractionError(
                f"HTML file is not valid UTF-8 and declares an unknown "
                f"charset {label!r}"
            ) from exc
        if codec in _WINDOWS_1252_LABELS:
            codec = "cp1252"
        try:
            return file_bytes.decode(codec)
        except UnicodeDecodeError as exc:
            raise LegacyExtractionError(
                f"HTML file is not valid UTF-8 or its declared charset {label!r}: {exc}"
            ) from exc


def html_to_text(markup: str) -> str:
    """Render ``markup`` as the readable text described in the module doc."""
    collector = _HtmlTextCollector(budget=4 * len(markup) + _EXPANSION_FLOOR)
    collector.feed(markup)
    collector.close()
    blocks = collector.blocks
    title = _WHITESPACE.sub(" ", "".join(collector.title_parts)).strip()
    if title and title != collector.first_heading:
        blocks = [title] + blocks
    return "\n\n".join(blocks)


def extract_html(file_bytes: bytes) -> str:
    """Extract the readable text of an HTML page (suffixes ``html`` / ``htm``).

    Returns ``""`` for a page with no visible text; the legacy parser's
    empty-text guard then fails the document like any other empty file.
    """
    return html_to_text(_decode_html(file_bytes))


__all__ = ["extract_html", "html_to_text"]
