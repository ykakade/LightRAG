"""Unit tests for the legacy engine adapter (lightrag.parser.legacy.parser).

Covers the worker-stage extraction contract directly: success path
(persist + archive + RAW ParseResult), the unsupported-suffix gate, the
whitespace-only extraction guard (scanned-PDF case) and the
``PDF_DECRYPT_PASSWORD`` plumbing.
"""

import pytest

import lightrag.pipeline as _pipeline
from lightrag.constants import FULL_DOCS_FORMAT_RAW
from lightrag.parser.base import ParseContext
from lightrag.parser.legacy.extractors import LegacyExtractionError
from lightrag.parser.legacy.parser import LegacyParser

pytestmark = pytest.mark.offline


class _FakeRag:
    def __init__(self):
        self.persisted = []

    async def _persist_parsed_full_docs(self, doc_id, payload):
        self.persisted.append((doc_id, payload))

    def _resolve_source_file_for_parser(
        self, file_path, *, source_file=None, parser_engine=None
    ):
        return file_path


@pytest.fixture
def archived(monkeypatch):
    """Record archive calls instead of moving files into __parsed__."""
    calls = []

    async def _record(source_path):
        calls.append(source_path)
        return source_path

    monkeypatch.setattr(_pipeline, "archive_docx_source_after_full_docs_sync", _record)
    return calls


def _ctx(rag, source_path):
    return ParseContext(rag, "doc-legacy", str(source_path), {})


@pytest.mark.parametrize(
    "filename,body,expected",
    [
        ("notes.txt", "plain text body", "plain text body"),
        (
            "team.ICS",
            "BEGIN:VCALENDAR\nBEGIN:VEVENT\nSUMMARY:Planning\nEND:VEVENT\nEND:VCALENDAR",
            "Event\nSummary: Planning",
        ),
    ],
)
async def test_legacy_parse_persists_and_archives(
    tmp_path, archived, filename, body, expected
):
    source = tmp_path / filename
    source.write_text(body, encoding="utf-8")
    rag = _FakeRag()

    result = await LegacyParser().parse(_ctx(rag, source))

    assert result.parse_format == FULL_DOCS_FORMAT_RAW
    assert result.content == expected
    assert result.parse_engine == "legacy"
    assert result.blocks_path == ""
    doc_id, payload = rag.persisted[0]
    assert doc_id == "doc-legacy"
    assert payload["content"] == expected
    assert payload["parse_format"] == FULL_DOCS_FORMAT_RAW
    assert archived == [str(source)]
    # to_dict stays byte-compatible: no spurious skip/warning keys.
    assert "parse_stage_skipped" not in result.to_dict()


async def test_legacy_parse_pptx_with_only_grouped_text(tmp_path, archived):
    from pptx import Presentation
    from pptx.util import Inches

    presentation = Presentation()
    slide = presentation.slides.add_slide(presentation.slide_layouts[6])
    group = slide.shapes.add_group_shape()
    group.shapes.add_textbox(0, 0, Inches(2), Inches(1)).text = "Grouped evidence"
    source = tmp_path / "grouped.pptx"
    presentation.save(source)
    rag = _FakeRag()

    result = await LegacyParser().parse(_ctx(rag, source))

    assert result.content == "Grouped evidence\n"
    assert result.parse_format == FULL_DOCS_FORMAT_RAW
    assert result.parse_engine == "legacy"
    assert len(rag.persisted) == 1
    assert rag.persisted[0][1]["content"] == result.content
    assert archived == [str(source)]


async def test_legacy_parse_unsupported_suffix_raises(tmp_path, archived):
    source = tmp_path / "image.xyz"
    source.write_bytes(b"not parseable")
    rag = _FakeRag()

    with pytest.raises(ValueError, match=r"does not support \.xyz"):
        await LegacyParser().parse(_ctx(rag, source))

    assert rag.persisted == []
    assert archived == []


async def test_legacy_parse_whitespace_only_extraction_raises(
    tmp_path, archived, monkeypatch
):
    # A scanned PDF (no text layer) extracts to pure whitespace; the parser
    # must fail the doc instead of persisting an empty document.
    monkeypatch.setattr(
        "lightrag.parser.legacy.extractors.extract_text",
        lambda file_bytes, suffix, *, pdf_password=None, file_path=None: "\n \n\t\n",
    )
    source = tmp_path / "scanned.pdf"
    source.write_bytes(b"%PDF-fake")
    rag = _FakeRag()

    with pytest.raises(LegacyExtractionError, match="no usable text"):
        await LegacyParser().parse(_ctx(rag, source))

    assert rag.persisted == []
    assert archived == []


async def test_legacy_parse_passes_pdf_password_from_env(
    tmp_path, archived, monkeypatch
):
    seen = {}

    def _capture(file_bytes, suffix, *, pdf_password=None, file_path=None):
        seen["suffix"] = suffix
        seen["pdf_password"] = pdf_password
        seen["file_path"] = file_path
        return "decrypted text"

    monkeypatch.setattr("lightrag.parser.legacy.extractors.extract_text", _capture)
    monkeypatch.setenv("PDF_DECRYPT_PASSWORD", "s3cret")
    source = tmp_path / "locked.pdf"
    source.write_bytes(b"%PDF-fake")
    rag = _FakeRag()

    result = await LegacyParser().parse(_ctx(rag, source))

    assert seen == {
        "suffix": "pdf",
        "pdf_password": "s3cret",
        "file_path": _ctx(rag, source).file_path,
    }
    assert result.content == "decrypted text"


@pytest.mark.parametrize(
    "calendar",
    [
        b"plain text",
        b"BEGIN:VCALENDAR\nBEGIN:VEVENT\nSUMMARY:partial\nEND:VCALENDAR",
        b"BEGIN:VCALENDAR\nBEGIN:VEVENT\nSUMMARY:partial\nEND:VEVENT",
        b"BEGIN:VCALENDAR\nBEGIN:VEVENT\nSUMMARY:\xff\nEND:VEVENT\nEND:VCALENDAR",
        b"BEGIN:VCALENDAR\nBEGIN:VEVENT\nUID:123\nEND:VEVENT\nEND:VCALENDAR",
    ],
)
async def test_unusable_calendar_is_not_persisted_or_archived(
    tmp_path, archived, calendar
):
    source = tmp_path / "broken.ics"
    source.write_bytes(calendar)
    rag = _FakeRag()
    with pytest.raises(LegacyExtractionError):
        await LegacyParser().parse(_ctx(rag, source))
    assert rag.persisted == []
    assert archived == []
