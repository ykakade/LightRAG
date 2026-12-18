"""Tests for the legacy engine's ODT and EPUB extractors."""

from __future__ import annotations

from io import BytesIO
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

import pytest

from lightrag.parser.docx.zip_budget import DocxDecompressionBudgetError
from lightrag.parser.legacy.extractors import LegacyExtractionError, extract_text

pytestmark = pytest.mark.offline


def _zip(members: dict[str, str | bytes]) -> bytes:
    buffer = BytesIO()
    with ZipFile(buffer, "w") as archive:
        for name, data in members.items():
            # The EPUB / ODF mimetype member is stored first and uncompressed.
            compression = ZIP_STORED if name == "mimetype" else ZIP_DEFLATED
            archive.writestr(name, data, compress_type=compression)
    return buffer.getvalue()


# --------------------------------------------------------------------- ODT

_ODT_NS = (
    'xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0" '
    'xmlns:text="urn:oasis:names:tc:opendocument:xmlns:text:1.0" '
    'xmlns:table="urn:oasis:names:tc:opendocument:xmlns:table:1.0" '
    'xmlns:draw="urn:oasis:names:tc:opendocument:xmlns:drawing:1.0" '
    'xmlns:svg="urn:oasis:names:tc:opendocument:xmlns:svg-compatible:1.0" '
    'xmlns:dc="http://purl.org/dc/elements/1.1/"'
)


def _odt(body: str, manifest: str | None = None, root: str = "text") -> bytes:
    content = (
        f'<?xml version="1.0" encoding="UTF-8"?>'
        f"<office:document-content {_ODT_NS}><office:body>"
        f"<office:{root}>{body}</office:{root}>"
        f"</office:body></office:document-content>"
    )
    members: dict[str, str | bytes] = {
        "mimetype": "application/vnd.oasis.opendocument.text",
        "content.xml": content,
    }
    if manifest is not None:
        members["META-INF/manifest.xml"] = manifest
    return _zip(members)


def test_odt_reads_headings_paragraphs_lists_tables_notes_and_frames():
    body = (
        "<text:sequence-decls><text:sequence-decl text:name='Table'/>"
        "</text:sequence-decls>"
        "<text:table-of-content><text:index-body>"
        "<text:p>Contents entry 1</text:p></text:index-body></text:table-of-content>"
        "<text:tracked-changes><text:changed-region><text:deletion>"
        "<text:p>deleted words</text:p></text:deletion></text:changed-region>"
        "</text:tracked-changes>"
        '<text:h text:outline-level="2">Quarterly   <text:span>report</text:span></text:h>'
        "<text:p>Revenue<text:s text:c='3'/>grew<text:tab/>12%"
        "<text:line-break/>in Q3"
        '<text:note text:note-class="footnote"><text:note-citation>1</text:note-citation>'
        "<text:note-body><text:p>Audited figures.</text:p></text:note-body></text:note>"
        "<office:annotation><dc:creator>A</dc:creator><text:p>check this</text:p>"
        "</office:annotation>.</text:p>"
        "<text:list><text:list-item><text:p>First point</text:p></text:list-item>"
        "<text:list-item><text:list><text:list-item><text:p>Nested point</text:p>"
        "</text:list-item></text:list></text:list-item></text:list>"
        "<text:p>See figure"
        "<draw:frame><draw:text-box><text:p>Caption in a box</text:p></draw:text-box>"
        "</draw:frame><draw:frame><draw:image><svg:title>alt</svg:title></draw:image>"
        "</draw:frame></text:p>"
        "<text:section><table:table>"
        "<table:table-column table:number-columns-repeated='3'/>"
        "<table:table-header-rows><table:table-row>"
        "<table:table-cell><text:p>Region</text:p></table:table-cell>"
        "<table:table-cell><text:p>Sales</text:p></table:table-cell>"
        "</table:table-row></table:table-header-rows>"
        "<table:table-row><table:table-cell><text:p>North</text:p>"
        "<text:p>(incl. Arctic)</text:p></table:table-cell>"
        "<table:table-cell/><table:table-cell><text:p>a\\b</text:p></table:table-cell>"
        "<table:table-cell table:number-columns-repeated='16000'/></table:table-row>"
        "<table:table-row table:number-rows-repeated='1048000'>"
        "<table:table-cell table:number-columns-repeated='16000'/></table:table-row>"
        "</table:table></text:section>"
    )

    text = extract_text(_odt(body), "odt")

    assert text == (
        "## Quarterly report\n\n"
        "Revenue   grew\t12%\nin Q3.\n\n"
        "Audited figures.\n\n"
        "First point\n\n"
        "Nested point\n\n"
        "See figure\n\n"
        "Caption in a box\n\n"
        "Region\tSales\n"
        "North<br>(incl. Arctic)\t\ta\\\\b"
    )


def test_odt_repeated_non_empty_cells_and_rows_are_written_out():
    body = (
        "<table:table><table:table-row table:number-rows-repeated='2'>"
        "<table:table-cell table:number-columns-repeated='2'><text:p>x</text:p>"
        "</table:table-cell></table:table-row></table:table>"
    )

    assert extract_text(_odt(body), "odt") == "x\tx\nx\tx"


def test_odt_repetition_beyond_the_expansion_limit_is_refused():
    body = (
        "<table:table><table:table-row table:number-rows-repeated='999999999'>"
        "<table:table-cell><text:p>flood</text:p></table:table-cell>"
        "</table:table-row></table:table>"
    )

    with pytest.raises(LegacyExtractionError, match="repeated table rows"):
        extract_text(_odt(body), "odt")


def test_odt_space_runs_are_capped():
    body = "<text:p>a<text:s text:c='1000000000'/>b</text:p>"

    assert extract_text(_odt(body), "odt") == "a" + " " * 64 + "b"


@pytest.mark.parametrize(
    ("file_bytes", "message"),
    [
        (b"not a zip", "not a ZIP archive"),
        (_zip({"mimetype": "x"}), "no content.xml"),
        (_zip({"content.xml": "<unclosed"}), "not valid XML"),
        (_odt("<table:table/>", root="spreadsheet"), "no text body"),
        (
            _odt(
                "<text:p>x</text:p>",
                manifest=(
                    "<manifest:manifest xmlns:manifest="
                    "'urn:oasis:names:tc:opendocument:xmlns:manifest:1.0'>"
                    "<manifest:file-entry manifest:full-path='content.xml'>"
                    "<manifest:encryption-data/></manifest:file-entry>"
                    "</manifest:manifest>"
                ),
            ),
            "password-protected",
        ),
    ],
    ids=["not-zip", "no-content", "bad-xml", "spreadsheet", "encrypted"],
)
def test_odt_unreadable_files_fail_with_a_named_cause(file_bytes, message):
    with pytest.raises(LegacyExtractionError, match=message):
        extract_text(file_bytes, "odt")


def test_odt_entity_declarations_are_refused():
    content = (
        '<?xml version="1.0"?><!DOCTYPE d [<!ENTITY a "aaaaaaaaaa">'
        '<!ENTITY b "&a;&a;&a;&a;&a;&a;&a;&a;&a;&a;">]>'
        f"<office:document-content {_ODT_NS}><office:body><office:text>"
        "<text:p>&b;</text:p></office:text></office:body></office:document-content>"
    )

    with pytest.raises(LegacyExtractionError, match="not valid XML"):
        extract_text(_zip({"content.xml": content}), "odt")


# -------------------------------------------------------------------- EPUB

_CONTAINER = (
    '<?xml version="1.0"?><container version="1.0" '
    'xmlns="urn:oasis:names:tc:opendocument:xmlns:container"><rootfiles>'
    '<rootfile full-path="OEBPS/content.opf" '
    'media-type="application/oebps-package+xml"/></rootfiles></container>'
)


def _opf(items: str, spine: str) -> str:
    return (
        '<?xml version="1.0"?><package xmlns="http://www.idpf.org/2007/opf" '
        f'version="3.0"><manifest>{items}</manifest><spine>{spine}</spine></package>'
    )


def _xhtml(body: str) -> str:
    return (
        '<?xml version="1.0" encoding="utf-8"?>'
        '<html xmlns="http://www.w3.org/1999/xhtml"><head><title>Ignored title'
        "</title><style>p { color: red }</style></head>"
        f"<body>{body}</body></html>"
    )


def _epub(members: dict[str, str | bytes], *, container: str = _CONTAINER) -> bytes:
    return _zip(
        {
            "mimetype": "application/epub+zip",
            "META-INF/container.xml": container,
            **members,
        }
    )


def _book() -> bytes:
    items = (
        '<item id="nav" href="nav.xhtml" media-type="application/xhtml+xml" '
        'properties="nav"/>'
        '<item id="c2" href="Text/chapter%202.xhtml" '
        'media-type="application/xhtml+xml"/>'
        '<item id="c1" href="Text/ch1.xhtml" media-type="application/xhtml+xml"/>'
        '<item id="css" href="style.css" media-type="text/css"/>'
        '<item id="ghost" href="missing.xhtml" media-type="application/xhtml+xml"/>'
    )
    spine = (
        '<itemref idref="nav"/><itemref idref="c1"/><itemref idref="css"/>'
        '<itemref idref="ghost"/><itemref idref="c2"/><itemref idref="c1"/>'
    )
    chapter_1 = _xhtml(
        "<section><h1>Chapter&nbsp;One</h1>"
        "<p>It was a\n   dark night,<br/>and &amp; stormy.</p>"
        "<script>ignored()</script>"
        "<p><ruby>漢<rt>kan</rt></ruby>字 <svg><text>ignored svg</text></svg>"
        "<math><mi>x</mi></math>ok</p>"
        "<pre>  line one\n    line two</pre>"
        "<ul><li>alpha</li><li>beta <em>gamma</em></li></ul></section>"
    )
    chapter_2 = _xhtml(
        "<h2>Chapter Two</h2>"
        "<table><caption>Prices</caption>"
        "<tr><th>Item</th><th>Cost</th></tr>"
        "<tr><td>Tea\tleaves</td><td><p>3</p><p>per box</p></td></tr>"
        "<tr><td></td><td></td></tr>"
        "<tr><td>Set<table><tr><td>cup</td><td>pot</td></tr></table></td>"
        "<td>9</td></tr></table>"
        "<div>After the table</div>"
    )
    return _epub(
        {
            "OEBPS/content.opf": _opf(items, spine),
            "OEBPS/nav.xhtml": _xhtml("<nav><ol><li>Chapter One</li></ol></nav>"),
            "OEBPS/Text/ch1.xhtml": chapter_1,
            "OEBPS/Text/chapter 2.xhtml": chapter_2,
            "OEBPS/style.css": "p {}",
        }
    )


def test_epub_reads_content_documents_in_spine_order():
    text = extract_text(_book(), "epub")

    assert text == (
        "# Chapter One\n\n"
        "It was a dark night,\nand & stormy.\n\n"
        "漢字 ok\n\n"
        "  line one\n    line two\n\n"
        "alpha\n\n"
        "beta gamma\n\n"
        "## Chapter Two\n\n"
        "Prices\n"
        "Item\tCost\n"
        "Tea leaves\t3<br>per box\n"
        "Set<br>cup pot\t9\n\n"
        "After the table"
    )


def test_epub_drm_encrypted_content_is_refused():
    encryption = (
        '<encryption xmlns="urn:oasis:names:tc:opendocument:xmlns:container" '
        'xmlns:enc="http://www.w3.org/2001/04/xmlenc#"><enc:EncryptedData>'
        '<enc:CipherData><enc:CipherReference URI="OEBPS/Text/ch1.xhtml"/>'
        "</enc:CipherData></enc:EncryptedData></encryption>"
    )
    book = BytesIO(_book())
    with ZipFile(book, "a") as archive:
        archive.writestr("META-INF/encryption.xml", encryption)

    with pytest.raises(LegacyExtractionError, match="encrypted"):
        extract_text(book.getvalue(), "epub")


def test_epub_obfuscated_fonts_do_not_block_extraction():
    encryption = (
        '<encryption xmlns="urn:oasis:names:tc:opendocument:xmlns:container" '
        'xmlns:enc="http://www.w3.org/2001/04/xmlenc#"><enc:EncryptedData>'
        '<enc:CipherData><enc:CipherReference URI="OEBPS/fonts/a.otf"/>'
        "</enc:CipherData></enc:EncryptedData></encryption>"
    )
    book = BytesIO(_book())
    with ZipFile(book, "a") as archive:
        archive.writestr("META-INF/encryption.xml", encryption)

    assert extract_text(book.getvalue(), "epub").startswith("# Chapter")


@pytest.mark.parametrize(
    ("file_bytes", "message"),
    [
        (b"PK\x05\x06" + b"\0" * 10, "not a ZIP archive"),
        (_zip({"mimetype": "application/epub+zip"}), "container is missing"),
        (_epub({}, container="<container"), "container is not valid XML"),
        (_epub({}), "package document is missing"),
        (
            _epub({"OEBPS/content.opf": _opf("", "")}),
            "lists no XHTML content documents",
        ),
    ],
    ids=["not-zip", "no-container", "bad-container", "no-package", "empty-spine"],
)
def test_epub_unreadable_files_fail_with_a_named_cause(file_bytes, message):
    with pytest.raises(LegacyExtractionError, match=message):
        extract_text(file_bytes, "epub")


@pytest.mark.parametrize("suffix", ["odt", "epub"])
def test_odt_and_epub_go_through_the_decompression_budget(monkeypatch, suffix):
    monkeypatch.setenv("DOCX_MAX_UNCOMPRESSED_BYTES", "1000")
    file_bytes = _odt("<text:p>" + "a" * 5000 + "</text:p>")

    with pytest.raises(DocxDecompressionBudgetError):
        extract_text(file_bytes, suffix)
