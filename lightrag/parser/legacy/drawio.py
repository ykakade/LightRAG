"""Extract page-local labels and connections from diagrams.net files."""

from __future__ import annotations

import base64
import zlib
from collections import defaultdict
from collections.abc import Iterator
from html.parser import HTMLParser
from urllib.parse import unquote
from xml.etree.ElementTree import Element, ParseError

from defusedxml.ElementTree import fromstring

from lightrag.parser.legacy.extractors import LegacyExtractionError

_MAX_INFLATED_BYTES = 32 * 1024 * 1024
# A small diagram can reference the same long label on thousands of edges.
_MAX_OUTPUT_CHARS = 8 * 1024 * 1024


class _LabelParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.parts = []

    def handle_data(self, data):
        self.parts.append(data)

    def handle_starttag(self, tag, attrs):
        if tag in {"br", "p", "div", "li", "tr", "td"}:
            self.parts.append(" ")


def _label(value: str, style: dict[str, str]) -> str:
    if style.get("html") == "1":
        parser = _LabelParser()
        parser.feed(value)
        parser.close()
        value = "".join(parser.parts)
    return " ".join(value.split())


def _models(document: Element) -> Iterator[tuple[str, Element]]:
    if document.tag == "mxGraphModel":
        yield "", document
        return
    if document.tag != "mxfile" or document.find("diagram") is None:
        raise LegacyExtractionError("Invalid draw.io document: expected diagram pages")

    remaining = _MAX_INFLATED_BYTES
    for page in document.iterfind("diagram"):
        model = page.find("mxGraphModel")
        if model is None:
            # draw.io applies encodeURIComponent, raw DEFLATE, then Base64.
            data = base64.b64decode("".join((page.text or "").split()), validate=True)
            inflater = zlib.decompressobj(-zlib.MAX_WBITS)
            raw = inflater.decompress(data, remaining + 1)
            if len(raw) > remaining:
                raise LegacyExtractionError("draw.io decompression limit exceeded")
            remaining -= len(raw)
            if not inflater.eof or inflater.unused_data:
                raise LegacyExtractionError("Invalid draw.io compressed page")
            model = fromstring(unquote(raw, errors="strict"), forbid_dtd=True)
        yield page.get("name", "").strip(), model


def _page_lines(model: Element) -> Iterator[str]:
    root = model.find("root")
    if model.tag != "mxGraphModel" or root is None:
        raise LegacyExtractionError("Invalid draw.io graph model")

    nodes = {}
    edges = []
    vertices = []
    # Cells may precede their endpoints. Custom properties wrap the cell
    # and move the id and display label onto the enclosing object.
    for item in root:
        cell = item if item.tag == "mxCell" else item.find("mxCell")
        if cell is None:
            continue
        key = item.get("id") or cell.get("id")
        style = dict(
            part.split("=", 1)
            for part in cell.get("style", "").split(";")
            if "=" in part
        )
        label = _label(item.get("label", cell.get("value", "")), style)
        if cell.get("edge") == "1":
            edges.append((key, cell, label, style))
        elif cell.get("vertex") == "1" and label:
            if key:
                nodes[key] = label
            vertices.append((cell.get("parent"), label))

    edge_ids = {key for key, *_ in edges if key}
    captions = defaultdict(list)
    for parent, label in vertices:
        if parent in edge_ids:
            captions[parent].append(label)
        else:
            yield label

    for key, cell, label, style in edges:
        source = nodes.get(cell.get("source"))
        target = nodes.get(cell.get("target"))
        extra = captions.pop(key, []) if key else []
        caption = " / ".join(filter(None, [label, *extra]))
        if source and target:
            start = style.get("startArrow", "none") != "none"
            end = style.get("endArrow") != "none"
            arrow = ("<->" if end else "<-") if start else ("->" if end else "--")
            yield f"{source} {arrow} {target}" + (f" ({caption})" if caption else "")
        elif caption:
            yield caption


def _document_lines(document: Element) -> Iterator[str]:
    for name, model in _models(document):
        lines = _page_lines(model)
        first = next(lines, None)
        if first is None:
            continue
        if name:
            yield name
        yield first
        yield from lines
        yield ""


def extract_drawio(file_bytes: bytes) -> str:
    lines = []
    remaining = _MAX_OUTPUT_CHARS
    try:
        document = fromstring(file_bytes, forbid_dtd=True)
        for line in _document_lines(document):
            remaining -= len(line) + 1
            if remaining < 0:
                raise LegacyExtractionError("draw.io text limit exceeded")
            lines.append(line)
    except LegacyExtractionError:
        raise
    except (ParseError, ValueError, zlib.error, LookupError) as exc:
        raise LegacyExtractionError("Invalid draw.io XML or compressed page") from exc
    return "\n".join(lines).rstrip()
