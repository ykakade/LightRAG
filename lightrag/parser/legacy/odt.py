"""OpenDocument Text extraction for the legacy engine (suffix ``odt``).

An ODT file is a ZIP archive whose ``content.xml`` holds the document body
(``office:body/office:text``). It is parsed with ``defusedxml``.

Output: one block per paragraph, separated by a blank line, headings
(``text:h``) as Markdown ``#`` lines at their outline level, list items as
their paragraphs, and a table as one line per row with its cells joined by
tabs (escaped the way the DOCX and PPTX extractors escape cells). The text of
a frame or text box anchored in a paragraph, and the body of a footnote or
endnote, follow that paragraph as blocks of their own.

Skipped: generated indexes (table of contents and the like, which repeat the
headings), tracked deletions, comments (``office:annotation``), note
citations, ruby annotations, forms and declarations.

Repetition attributes are numbers in the XML, so they are bounded here rather
than by the archive budget: ``text:s`` writes at most
:data:`_MAX_SPACES` spaces, empty repeated cells and rows are written only
where a later non-empty cell or row needs them, and all repeated output is
charged to one per-document limit.
"""

from __future__ import annotations

import re
import zipfile
from io import BytesIO

from lightrag.constants import DOCX_MAX_TABLE_EXPANSION_CHARS
from lightrag.parser.legacy.extractors import (
    LegacyExtractionError,
    _escape_table_cell,
)

_OFFICE = "{urn:oasis:names:tc:opendocument:xmlns:office:1.0}"
_TEXT = "{urn:oasis:names:tc:opendocument:xmlns:text:1.0}"
_TABLE = "{urn:oasis:names:tc:opendocument:xmlns:table:1.0}"
_DRAW = "{urn:oasis:names:tc:opendocument:xmlns:drawing:1.0}"
_SVG = "{urn:oasis:names:tc:opendocument:xmlns:svg-compatible:1.0}"

_MAX_SPACES = 64
_WHITESPACE = re.compile(r"[ \t\r\n]+")

# Block-level elements whose content is not text of the document body.
_SKIPPED_BLOCKS = frozenset(
    {
        _TEXT + "tracked-changes",
        _TEXT + "sequence-decls",
        _TEXT + "variable-decls",
        _TEXT + "user-field-decls",
        _TEXT + "dde-connection-decls",
        _TEXT + "table-of-content",
        _TEXT + "illustration-index",
        _TEXT + "table-index",
        _TEXT + "object-index",
        _TEXT + "user-index",
        _TEXT + "alphabetical-index",
        _TEXT + "bibliography",
        _OFFICE + "forms",
        _OFFICE + "annotation",
        _TABLE + "table-columns",
        _TABLE + "table-column",
        _TABLE + "table-column-group",
        _TABLE + "table-header-columns",
    }
)
# Inline elements that contribute no text.
_SKIPPED_INLINE = frozenset(
    {
        _OFFICE + "annotation",
        _OFFICE + "annotation-end",
        _TEXT + "note-citation",
        _TEXT + "ruby-text",
        _TEXT + "soft-page-break",
        _TEXT + "bookmark",
        _TEXT + "bookmark-start",
        _TEXT + "bookmark-end",
        _TEXT + "reference-mark",
        _TEXT + "reference-mark-start",
        _TEXT + "reference-mark-end",
        _TEXT + "change",
        _TEXT + "change-start",
        _TEXT + "change-end",
        _SVG + "title",
        _SVG + "desc",
    }
)
# Inline elements whose content is blocks that follow the paragraph.
_ANCHORED_BLOCK_CONTAINERS = frozenset(
    {_TEXT + "note-body", _DRAW + "text-box", _DRAW + "frame", _DRAW + "custom-shape"}
)
_ROW_CONTAINERS = frozenset(
    {
        _TABLE + "table-header-rows",
        _TABLE + "table-rows",
        _TABLE + "table-row-group",
    }
)
_CELL_TAGS = frozenset({_TABLE + "table-cell", _TABLE + "covered-table-cell"})


class _Expansion:
    """Characters and slots that repetition attributes add to one document."""

    def __init__(self, limit: int = DOCX_MAX_TABLE_EXPANSION_CHARS) -> None:
        self._limit = limit
        self._spent = 0

    def spend(self, amount: int) -> None:
        self._spent += amount
        if self._spent > self._limit:
            raise LegacyExtractionError(
                "Refusing ODT: repeated table rows and cells expand to more than "
                f"{self._limit} characters"
            )


def _count(element, attribute: str) -> int:
    try:
        return max(int(element.get(attribute, "1")), 1)
    except ValueError:
        return 1


class _OdtText:
    def __init__(self) -> None:
        self.blocks: list[str] = []
        self._expansion = _Expansion()

    # -- blocks -------------------------------------------------------------

    def walk_blocks(self, container, out: list[str]) -> None:
        for child in container:
            self.block(child, out)

    def block(self, element, out: list[str]) -> None:
        tag = element.tag
        if tag in _SKIPPED_BLOCKS:
            return
        if tag == _TEXT + "h" or tag == _TEXT + "p":
            pending: list[str] = []
            text = self.inline(element, pending).strip()
            if text and tag == _TEXT + "h":
                level = min(_count(element, _TEXT + "outline-level"), 6)
                text = "#" * level + " " + " ".join(text.split())
            if text:
                out.append(text)
            out.extend(pending)
            return
        if tag == _TABLE + "table":
            rows = self.table_rows(element)
            if rows:
                out.append("\n".join(rows))
            return
        # text:list, text:list-item, text:section, text:index-body, ... and
        # unknown containers: their block children carry the text.
        self.walk_blocks(element, out)

    # -- inline -------------------------------------------------------------

    def inline(self, element, pending: list[str]) -> str:
        parts: list[str] = []
        if element.text:
            parts.append(_WHITESPACE.sub(" ", element.text))
        for child in element:
            tag = child.tag
            if tag == _TEXT + "s":
                parts.append(" " * min(_count(child, _TEXT + "c"), _MAX_SPACES))
            elif tag == _TEXT + "tab":
                parts.append("\t")
            elif tag == _TEXT + "line-break":
                parts.append("\n")
            elif tag in _SKIPPED_INLINE:
                pass
            elif tag in _ANCHORED_BLOCK_CONTAINERS:
                self.walk_blocks(child, pending)
            elif tag == _TEXT + "note":
                body = child.find(_TEXT + "note-body")
                if body is not None:
                    self.walk_blocks(body, pending)
            else:
                # text:span, text:a, text:meta, fields, text:ruby-base, ...
                parts.append(self.inline(child, pending))
            if child.tail:
                parts.append(_WHITESPACE.sub(" ", child.tail))
        return "".join(parts)

    # -- tables -------------------------------------------------------------

    def _iter_rows(self, container):
        for child in container:
            if child.tag == _TABLE + "table-row":
                yield child
            elif child.tag in _ROW_CONTAINERS:
                yield from self._iter_rows(child)

    def cell_text(self, cell) -> str:
        lines: list[str] = []
        self.walk_blocks(cell, lines)
        return _escape_table_cell("\n".join(lines))

    def row_cells(self, row) -> list[str]:
        cells: list[str] = []
        empty_run = 0
        for cell in row:
            if cell.tag not in _CELL_TAGS:
                continue
            repeat = _count(cell, _TABLE + "number-columns-repeated")
            text = self.cell_text(cell)
            if not text:
                empty_run += repeat
                continue
            if empty_run:
                self._expansion.spend(empty_run)
                cells.extend([""] * empty_run)
                empty_run = 0
            if repeat > 1:
                self._expansion.spend((repeat - 1) * (len(text) + 1))
            cells.extend([text] * repeat)
        return cells

    def table_rows(self, table) -> list[str]:
        lines: list[str] = []
        for row in self._iter_rows(table):
            cells = self.row_cells(row)
            if not cells:
                continue
            line = "\t".join(cells)
            repeat = _count(row, _TABLE + "number-rows-repeated")
            if repeat > 1:
                self._expansion.spend((repeat - 1) * (len(line) + 1))
            lines.extend([line] * repeat)
        return lines


def _is_encrypted(archive: zipfile.ZipFile) -> bool:
    """Whether the manifest marks a part as encrypted (a password-protected file)."""
    try:
        manifest = archive.read("META-INF/manifest.xml")
    except KeyError:
        return False
    return b"encryption-data" in manifest


def extract_odt(file_bytes: bytes) -> str:
    """Extract the text of an ODT document in document order.

    Raises :class:`LegacyExtractionError` for a file that is not a ZIP
    archive, has no readable ``content.xml``, is password-protected, or has no
    text body. A document with no text extracts to "" and the caller's
    empty-text guard fails it.
    """
    from defusedxml import DefusedXmlException
    from defusedxml.ElementTree import ParseError, fromstring

    try:
        archive = zipfile.ZipFile(BytesIO(file_bytes))
    except zipfile.BadZipFile as exc:
        raise LegacyExtractionError(f"ODT is not a ZIP archive: {exc}") from exc

    with archive:
        if _is_encrypted(archive):
            raise LegacyExtractionError("ODT is password-protected")
        try:
            content = archive.read("content.xml")
        except KeyError as exc:
            raise LegacyExtractionError("ODT has no content.xml") from exc
        except (zipfile.BadZipFile, RuntimeError, NotImplementedError) as exc:
            raise LegacyExtractionError(
                f"ODT content.xml cannot be read: {exc}"
            ) from exc

    try:
        root = fromstring(content)
    except (ParseError, DefusedXmlException) as exc:
        raise LegacyExtractionError(f"ODT content.xml is not valid XML: {exc}") from exc

    body = root.find(f"{_OFFICE}body/{_OFFICE}text")
    if body is None:
        raise LegacyExtractionError(
            "ODT has no text body (office:body/office:text); "
            "is it a spreadsheet or presentation?"
        )
    extractor = _OdtText()
    blocks: list[str] = []
    extractor.walk_blocks(body, blocks)
    return "\n\n".join(blocks)
