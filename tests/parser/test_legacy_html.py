"""Tests for readable-text extraction of HTML uploads in the legacy engine."""

from __future__ import annotations

import pytest

from lightrag.parser.legacy.extractors import LegacyExtractionError, extract_text
from lightrag.parser.legacy.html import html_to_text

pytestmark = pytest.mark.offline


def test_extract_text_html_reads_a_page_as_its_visible_text():
    page = b"""<!DOCTYPE html>
<html lang="en"><head>
  <meta charset="utf-8"><title>Acme annual report</title>
  <style>p { color: red }</style>
  <script>var html = "<p>never shown</p>";</script>
</head><body>
  <nav><a href="/">Home</a> | <a href="/about">About</a></nav>
  <!-- build 1234 -->
  <h1>Acme &amp; Co</h1>
  <p class="lead">Founded   in
     1999 by <a href="/people/ada">Ada&nbsp;Lovelace</a>.<br>Based in Lyon.</p>
  <div hidden>draft paragraph</div>
  <p style="color: grey; display:none">tracking pixel text</p>
  <span aria-hidden="true">*</span>
  <noscript>Please enable JavaScript.</noscript>
  <h2>Products</h2>
  <ul><li>Widgets<li>Gadgets<ul><li>Mini gadget</ul></ul>
  <ol start="3"><li>Third<li value="7">Seventh<li>Eighth</ol>
  <blockquote><p>Quality first.</p></blockquote>
  <pre><code class="language-python">def total(xs):
    return sum(xs)</code></pre>
  <footer>&copy; 2026 Acme &#8212; all rights reserved</footer>
</body></html>"""

    assert extract_text(page, "html") == (
        "Acme annual report\n\n"
        "# Acme & Co\n\n"
        "Founded in 1999 by Ada Lovelace.\nBased in Lyon.\n\n"
        "## Products\n\n"
        "- Widgets\n- Gadgets\n  - Mini gadget\n\n"
        "3. Third\n7. Seventh\n8. Eighth\n\n"
        "> Quality first.\n\n"
        "```python\ndef total(xs):\n    return sum(xs)\n```\n\n"
        "© 2026 Acme — all rights reserved"
    )


def test_extract_text_html_writes_tables_as_aligned_tab_separated_rows():
    page = b"""<table>
  <caption>Quarterly sales</caption>
  <thead><tr><th>Region</th><th colspan="2">Q1 / Q2</th><th>Note</th></tr></thead>
  <tbody>
    <tr><td rowspan="2">North</td><td>10</td><td>12</td><td>line one<br>line two</td>
    <tr><td>11</td><td>13</td><td><p>a</p><p>b</p></td>
    <tr><td>South<table><tr><td>inner A</td><td>inner B</td></tr></table></td>
        <td>9</td><td>8</td><td></td></tr>
    <tr><td></td><td></td><td></td><td></td></tr>
  </tbody>
</table>
<p>After the table.</p>"""

    assert html_to_text(page.decode()) == (
        "Quarterly sales\n\n"
        "Region\tQ1 / Q2\t\tNote\n"
        "North\t10\t12\tline one<br>line two\n"
        "North\t11\t13\ta<br>b\n"
        "South inner A inner B\t9\t8\t\n\n"
        "After the table."
    )


def test_html_title_is_not_repeated_when_the_first_heading_says_it():
    assert html_to_text("<title>Guide</title><h1>Guide</h1><p>Body</p>") == (
        "# Guide\n\nBody"
    )


@pytest.mark.parametrize(
    ("data", "expected"),
    [
        pytest.param(
            '<meta charset="iso-8859-1"><p>café “quoted”</p>'.encode("cp1252"),
            "café “quoted”",
            id="declared-latin1-decodes-as-windows-1252",
        ),
        pytest.param(
            '<meta http-equiv="Content-Type" content="text/html; charset=shift_jis">'
            "<p>東京</p>".encode("shift_jis"),
            "東京",
            id="http-equiv-charset",
        ),
        pytest.param(
            '<meta charset="iso-8859-1"><p>café</p>'.encode("utf-8"),
            "café",
            id="mislabelled-utf8-stays-utf8",
        ),
        pytest.param(
            "﻿<p>naïve</p>".encode("utf-16-le"),
            "naïve",
            id="utf16-with-bom",
        ),
    ],
)
def test_extract_text_html_decoding(data, expected):
    assert extract_text(data, "htm") == expected


@pytest.mark.parametrize(
    ("data", "match"),
    [
        pytest.param(b"<p>\xff\xfe broken</p>", "not valid UTF-8", id="no-charset"),
        pytest.param(
            b'<meta charset="klingon"><p>\xff</p>', "unknown charset", id="bad-label"
        ),
    ],
)
def test_extract_text_html_rejects_undecodable_bytes(data, match):
    with pytest.raises(LegacyExtractionError, match=match):
        extract_text(data, "html")


def test_extract_text_html_refuses_unbounded_span_expansion():
    row = b'<tr><td colspan="1000" rowspan="65534">x</td></tr>'
    with pytest.raises(LegacyExtractionError, match="colspan/rowspan"):
        extract_text(b"<table>" + row * 3000 + b"</table>", "html")


async def test_legacy_parser_fails_a_page_with_no_visible_text(tmp_path):
    from lightrag.parser.base import ParseContext
    from lightrag.parser.legacy.parser import LegacyParser

    class _Rag:
        def __init__(self):
            self.persisted = []

        async def _persist_parsed_full_docs(self, doc_id, payload):
            self.persisted.append(payload)

        def _resolve_source_file_for_parser(
            self, file_path, *, source_file=None, parser_engine=None
        ):
            return file_path

    source = tmp_path / "app.html"
    source.write_text(
        "<html><head><script>render()</script></head>"
        "<body><div id=root></div></body></html>",
        encoding="utf-8",
    )
    rag = _Rag()
    with pytest.raises(LegacyExtractionError, match="no usable text"):
        await LegacyParser().parse(ParseContext(rag, "doc-html", str(source), {}))
    assert rag.persisted == []
