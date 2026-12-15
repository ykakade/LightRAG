"""MinerU 4.x ``structured_content.json`` → content list conversion."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from lightrag.parser.external.mineru import MinerUIRBuilder
from lightrag.parser.external.mineru.structured_content import (
    structured_content_to_content_list,
)

pytestmark = pytest.mark.offline

# Block shapes follow MinerU 4.4's structured_content renderer: titles carry
# ``level``, visual blocks carry Markdown ``content`` plus ``captions`` /
# ``footnotes`` objects and ``image_source``, bboxes are 0-1 floats.
_STRUCTURED = {
    "pages": [
        {
            "page_idx": 0,
            "blocks": [
                {"type": "header", "content": "Running head"},
                {"type": "doc_title", "level": 1, "content": "Annual report"},
                {"type": "paragraph_title", "level": 2, "content": "Results"},
                {
                    "type": "text",
                    "bbox": [0.1, 0.2, 0.5, 0.25],
                    "content": "Revenue grew.",
                },
                {"type": "list", "content": "- first point\n- second point"},
                {
                    "type": "table",
                    "content": "<table><tr><td>Q1</td><td>10</td></tr></table>",
                    "captions": [{"content": "Table 1"}],
                    "footnotes": [{"content": "Unaudited"}],
                    "image_source": "images/page_0_table_0.jpg",
                },
            ],
        },
        {
            "page_idx": 1,
            "blocks": [
                {
                    "type": "equation",
                    "content": "E = mc^2",
                    "image_source": "images/page_1_equation_0.png",
                },
                {
                    "type": "image",
                    "content": "",
                    "captions": [{"content": "Figure 2"}],
                    "footnotes": [],
                    "image_source": "images/page%201%20chart.png",
                },
                {
                    "type": "code",
                    "sub_type": "code",
                    "content": "```python\nprint('hi')\n```",
                    "captions": [],
                    "footnotes": [],
                },
                {"type": "ref_text", "content": "[1] A. Author, 2026."},
                {"type": "page_number", "content": "2"},
            ],
        },
    ],
    "metadata": {"file_suffix": "pdf"},
    "is_full_document": True,
}


def test_structured_content_converts_to_content_list_the_ir_builder_reads(
    tmp_path: Path,
) -> None:
    content_list = structured_content_to_content_list(_STRUCTURED)

    assert content_list == [
        {"type": "header", "text": "Running head", "page_idx": 0},
        {"type": "text", "text": "Annual report", "text_level": 1, "page_idx": 0},
        {"type": "text", "text": "Results", "text_level": 2, "page_idx": 0},
        {
            "type": "text",
            "text": "Revenue grew.",
            "bbox": [100, 200, 500, 250],
            "page_idx": 0,
        },
        {
            "type": "list",
            "sub_type": "text",
            "list_items": ["first point", "second point"],
            "page_idx": 0,
        },
        {
            "type": "table",
            "img_path": "images/page_0_table_0.jpg",
            "table_caption": ["Table 1"],
            "table_footnote": ["Unaudited"],
            "table_body": "<table><tr><td>Q1</td><td>10</td></tr></table>",
            "page_idx": 0,
        },
        {
            "type": "equation",
            "img_path": "images/page_1_equation_0.png",
            "text": "E = mc^2",
            "text_format": "latex",
            "page_idx": 1,
        },
        {
            "type": "image",
            "img_path": "images/page 1 chart.png",
            "image_caption": ["Figure 2"],
            "image_footnote": [],
            "page_idx": 1,
        },
        {
            "type": "code",
            "sub_type": "code",
            "code_body": "print('hi')",
            "code_caption": [],
            "code_footnote": [],
            "page_idx": 1,
        },
        {
            "type": "list",
            "sub_type": "ref_text",
            "list_items": ["[1] A. Author, 2026."],
            "page_idx": 1,
        },
        {"type": "page_number", "text": "2", "page_idx": 1},
    ]

    # The converted list must drive the unchanged IR builder: headings open
    # blocks, the table and the picture land as sidecar objects.
    raw = tmp_path / "doc.mineru_raw"
    raw.mkdir()
    (raw / "content_list.json").write_text(json.dumps(content_list), "utf-8")
    ir = MinerUIRBuilder().normalize_from_workdir(raw, document_name="doc.pdf")

    assert ir.doc_title == "Annual report"
    results = next(b for b in ir.blocks if b.heading == "Results")
    assert results.parent_headings == ["Annual report"]
    assert "Revenue grew." in results.content_template
    assert "first point\nsecond point" in results.content_template
    assert results.tables[0].caption == "Table 1"
    assert any(b.drawings and b.drawings[0].caption == "Figure 2" for b in ir.blocks)
    assert any(b.equations and b.equations[0].latex == "E = mc^2" for b in ir.blocks)


@pytest.mark.parametrize(
    "payload",
    [[{"type": "text"}], {"pages": None}, "not json object"],
    ids=["list", "pages_not_list", "string"],
)
def test_structured_content_rejects_unreadable_payload(payload: object) -> None:
    with pytest.raises(ValueError, match="'pages' list"):
        structured_content_to_content_list(payload)
