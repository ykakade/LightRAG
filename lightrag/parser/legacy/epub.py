"""EPUB text extraction for the legacy engine (suffix ``epub``).

An EPUB is a ZIP archive. ``META-INF/container.xml`` names the package
document (OPF); the OPF's manifest lists the content documents and its spine
gives their reading order. Each content document is XHTML, read here with the
standard library's tolerant HTML parser: many EPUB 2 books use HTML entities
such as ``&nbsp;`` that a strict XML parser rejects, and the HTML parser
expands no entity a document declares. The two package files go through
``defusedxml``.

Output: one block per paragraph, separated by a blank line, headings as
Markdown ``#`` lines, and a table as one line per row with its cells joined by
tabs (escaped the way the DOCX and PPTX extractors escape cells). Skipped:
``<head>``, scripts, styles, inline SVG and MathML, ruby annotations, and the
EPUB 3 navigation document (its table of contents repeats the headings).

The archive goes through the same decompression budget as the Office formats
before this module opens it (see ``extract_text``), and each member is read
with ``ZipFile.read``, which stops at the size the archive declares.
"""

from __future__ import annotations

import posixpath
import zipfile
from html.parser import HTMLParser
from io import BytesIO
from urllib.parse import unquote

from lightrag.parser.legacy.extractors import (
    LegacyExtractionError,
    _escape_table_cell,
)

_CONTAINER_PATH = "META-INF/container.xml"
_ENCRYPTION_PATH = "META-INF/encryption.xml"
_CONTAINER_NS = "{urn:oasis:names:tc:opendocument:xmlns:container}"
_OPF_NS = "{http://www.idpf.org/2007/opf}"
_XENC_NS = "{http://www.w3.org/2001/04/xmlenc#}"
_CONTENT_MEDIA_TYPES = frozenset({"application/xhtml+xml", "text/html"})

# Elements whose content is not text of the book.
_SKIPPED_TAGS = frozenset(
    {"head", "script", "style", "template", "svg", "math", "rt", "rp", "noscript"}
)
# Elements that start and end a block of text. ``br`` is handled as a line
# break inside the current block.
_BLOCK_TAGS = frozenset(
    {
        "address",
        "article",
        "aside",
        "blockquote",
        "body",
        "caption",
        "dd",
        "div",
        "dl",
        "dt",
        "figcaption",
        "figure",
        "footer",
        "header",
        "hr",
        "li",
        "main",
        "nav",
        "ol",
        "p",
        "section",
        "ul",
    }
)
_HEADING_LEVELS = {f"h{level}": level for level in range(1, 7)}
_CELL_TAGS = frozenset({"td", "th"})


def _normalize_lines(text: str) -> str:
    """Collapse whitespace inside each line and drop blank lines."""
    lines = (" ".join(line.split()) for line in text.split("\n"))
    return "\n".join(line for line in lines if line)


class _XhtmlTextCollector(HTMLParser):
    """Turn one XHTML content document into blocks of text."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.blocks: list[str] = []
        self._buf: list[str] = []
        self._heading_level = 0
        self._skip_depth = 0
        self._pre_depth = 0
        self._table_depth = 0
        self._table_rows: list[str] = []
        self._row: list[str] | None = None
        self._cell: list[str] | None = None

    # -- buffers -----------------------------------------------------------

    def _flush(self) -> None:
        """End the current paragraph (or heading, or ``<pre>`` block)."""
        raw = "".join(self._buf)
        self._buf = []
        if self._pre_depth:
            text = raw.strip("\n").rstrip()
        else:
            text = _normalize_lines(raw)
        if not text:
            return
        if self._heading_level:
            text = "#" * self._heading_level + " " + text.replace("\n", " ")
        if self._table_depth:
            # A caption, or text between rows: keep it with the table.
            self._table_rows.append(_escape_table_cell(text))
        else:
            self.blocks.append(text)

    def _end_cell(self) -> None:
        if self._cell is None:
            return
        text = _normalize_lines("".join(self._cell))
        self._cell = None
        if self._row is None:
            self._row = []
        self._row.append(_escape_table_cell(text))

    def _end_row(self) -> None:
        self._end_cell()
        if self._row is not None and any(self._row):
            self._table_rows.append("\t".join(self._row))
        self._row = None

    def _end_table(self) -> None:
        self._end_row()
        self._flush()
        if self._table_rows:
            self.blocks.append("\n".join(self._table_rows))
        self._table_rows = []

    def _write(self, text: str) -> None:
        if self._cell is not None:
            self._cell.append(text)
        else:
            self._buf.append(text)

    # -- HTMLParser hooks --------------------------------------------------

    def handle_starttag(self, tag: str, attrs) -> None:
        if tag in _SKIPPED_TAGS:
            self._skip_depth += 1
            return
        if self._skip_depth:
            return
        if tag == "table":
            if self._cell is not None:
                # A table nested in a cell reads as lines of that cell.
                self._table_depth += 1
                self._cell.append("\n")
                return
            self._flush()
            self._table_depth += 1
            return
        if self._table_depth > 1 and self._cell is not None:
            if tag in _CELL_TAGS:
                self._cell.append(" ")
            elif tag == "tr" or tag in _BLOCK_TAGS or tag == "br":
                self._cell.append("\n")
            return
        if self._table_depth:
            if tag == "tr":
                self._flush()
                self._end_row()
                self._row = []
                return
            if tag in _CELL_TAGS:
                self._flush()
                self._end_cell()
                self._cell = []
                return
        if tag == "br":
            self._write("\n")
            return
        if self._cell is not None:
            if tag in _BLOCK_TAGS or tag in _HEADING_LEVELS:
                self._cell.append("\n")
            return
        if tag == "pre":
            self._flush()
            self._pre_depth += 1
            return
        level = _HEADING_LEVELS.get(tag)
        if level is not None:
            self._flush()
            self._heading_level = level
            return
        if tag in _BLOCK_TAGS:
            self._flush()

    def handle_endtag(self, tag: str) -> None:
        if tag in _SKIPPED_TAGS:
            if self._skip_depth:
                self._skip_depth -= 1
            return
        if self._skip_depth:
            return
        if tag == "table":
            if not self._table_depth:
                return
            if self._table_depth > 1:
                self._table_depth -= 1
                if self._cell is not None:
                    self._cell.append("\n")
                return
            self._end_table()
            self._table_depth = 0
            return
        if self._table_depth > 1 and self._cell is not None:
            if tag == "tr" or tag in _BLOCK_TAGS:
                self._cell.append("\n")
            return
        if self._table_depth:
            if tag in _CELL_TAGS:
                self._end_cell()
                return
            if tag == "tr":
                self._end_row()
                return
        if self._cell is not None:
            if tag in _BLOCK_TAGS or tag in _HEADING_LEVELS:
                self._cell.append("\n")
            return
        if tag == "pre":
            if self._pre_depth:
                self._flush()
                self._pre_depth -= 1
            return
        if tag in _HEADING_LEVELS:
            self._flush()
            self._heading_level = 0
            return
        if tag in _BLOCK_TAGS:
            self._flush()

    def handle_data(self, data: str) -> None:
        if self._skip_depth:
            return
        if self._pre_depth and self._cell is None:
            self._buf.append(data)
            return
        # Source line breaks are layout, not text; <br> writes the real ones.
        self._write(data.replace("\r", " ").replace("\n", " "))

    def close(self) -> None:
        super().close()
        if self._table_depth:
            self._end_table()
            self._table_depth = 0
        self._flush()


def xhtml_to_text(markup: str) -> str:
    """Text of one XHTML content document, blocks separated by a blank line."""
    collector = _XhtmlTextCollector()
    collector.feed(markup)
    collector.close()
    return "\n\n".join(collector.blocks)


def _parse_xml(data: bytes, what: str):
    from defusedxml import DefusedXmlException
    from defusedxml.ElementTree import ParseError, fromstring

    try:
        return fromstring(data)
    except (ParseError, DefusedXmlException) as exc:
        raise LegacyExtractionError(f"EPUB {what} is not valid XML: {exc}") from exc


def _read_member(archive: zipfile.ZipFile, name: str, what: str) -> bytes:
    try:
        return archive.read(name)
    except KeyError as exc:
        raise LegacyExtractionError(f"EPUB {what} is missing: {name}") from exc
    except (zipfile.BadZipFile, RuntimeError, NotImplementedError) as exc:
        # RuntimeError: a member encrypted with a ZIP password.
        # NotImplementedError: a compression method zipfile does not read.
        raise LegacyExtractionError(f"EPUB {what} cannot be read: {exc}") from exc


def _package_path(archive: zipfile.ZipFile) -> str:
    container = _parse_xml(
        _read_member(archive, _CONTAINER_PATH, "container"), "container"
    )
    for rootfile in container.iter(f"{_CONTAINER_NS}rootfile"):
        full_path = rootfile.get("full-path")
        media_type = rootfile.get("media-type", "application/oebps-package+xml")
        if full_path and media_type == "application/oebps-package+xml":
            return full_path
    raise LegacyExtractionError("EPUB container names no package document")


def _resolve(base_dir: str, href: str) -> str:
    """Archive path of ``href`` relative to the package document's folder."""
    href = unquote(href.split("#", 1)[0])
    return posixpath.normpath(posixpath.join(base_dir, href)).lstrip("/")


def _encrypted_paths(archive: zipfile.ZipFile) -> set[str]:
    """Archive paths that ``META-INF/encryption.xml`` lists as encrypted.

    Font obfuscation lists fonts only, which this module never reads; DRM
    lists the content documents too.
    """
    if _ENCRYPTION_PATH not in archive.namelist():
        return set()
    root = _parse_xml(
        _read_member(archive, _ENCRYPTION_PATH, "encryption list"), "encryption list"
    )
    return {
        unquote(ref.get("URI", "")).lstrip("/")
        for ref in root.iter(f"{_XENC_NS}CipherReference")
        if ref.get("URI")
    }


def _spine_documents(archive: zipfile.ZipFile) -> list[str]:
    """Archive paths of the content documents, in reading order."""
    package_path = _package_path(archive)
    package = _parse_xml(
        _read_member(archive, package_path, "package document"), "package document"
    )
    base_dir = posixpath.dirname(package_path)

    manifest: dict[str, tuple[str, str, set[str]]] = {}
    for item in package.iter(f"{_OPF_NS}item"):
        item_id = item.get("id")
        href = item.get("href")
        if not item_id or not href:
            continue
        manifest[item_id] = (
            _resolve(base_dir, href),
            (item.get("media-type") or "").strip().lower(),
            set((item.get("properties") or "").split()),
        )

    documents: list[str] = []
    seen: set[str] = set()
    for itemref in package.iter(f"{_OPF_NS}itemref"):
        entry = manifest.get(itemref.get("idref", ""))
        if entry is None:
            continue
        path, media_type, properties = entry
        if media_type not in _CONTENT_MEDIA_TYPES or "nav" in properties:
            continue
        if path in seen:
            continue
        seen.add(path)
        documents.append(path)
    if not documents:
        raise LegacyExtractionError("EPUB spine lists no XHTML content documents")
    return documents


def _decode_markup(data: bytes) -> str:
    """Decode a content document: UTF-8 (the EPUB default) or UTF-16 with BOM."""
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        return data.decode("utf-16")
    return data.decode("utf-8-sig", errors="replace")


def extract_epub(file_bytes: bytes) -> str:
    """Extract the text of an EPUB 2 or EPUB 3 book in reading order.

    Raises :class:`LegacyExtractionError` for a file that is not a ZIP
    archive, has no readable container or package document, lists no content
    documents, or whose content documents are encrypted (DRM). A book whose
    documents hold no text extracts to "" and the caller's empty-text guard
    fails it.
    """
    try:
        archive = zipfile.ZipFile(BytesIO(file_bytes))
    except zipfile.BadZipFile as exc:
        raise LegacyExtractionError(f"EPUB is not a ZIP archive: {exc}") from exc

    with archive:
        documents = _spine_documents(archive)
        encrypted = _encrypted_paths(archive)
        locked = [path for path in documents if path in encrypted]
        if locked:
            raise LegacyExtractionError(
                f"EPUB content is encrypted (DRM): {len(locked)} of "
                f"{len(documents)} content documents, starting with {locked[0]}"
            )
        names = set(archive.namelist())
        parts: list[str] = []
        for path in documents:
            if path not in names:
                # Readers skip a spine entry whose file is missing.
                continue
            text = xhtml_to_text(
                _decode_markup(_read_member(archive, path, "content document"))
            )
            if text:
                parts.append(text)
    return "\n\n".join(parts)
