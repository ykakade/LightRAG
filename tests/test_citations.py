"""Citation check: what an answer cites versus the references it was given."""

import pytest

from lightrag.citations import check_citations, mark_cited_references

pytestmark = pytest.mark.offline

REFS = [
    {"reference_id": "1", "file_path": "/docs/pump_manual.pdf"},
    {"reference_id": "2", "file_path": "specs/revised.md"},
    {"reference_id": "3", "file_path": "notes.txt"},
]


def test_clean_answer_reports_cited_and_uncited_in_list_order():
    answer = (
        "The pump weighs 35 kg [2] and runs at 3000 rpm [2][1].\n\n"
        "### References\n\n"
        "- [2] revised.md\n"
        "- [1] Pump Manual\n"
    )
    report = check_citations(answer, REFS)
    assert report.cited == ["1", "2"]
    assert report.uncited == ["3"]
    assert report.unknown == []
    assert report.title_mismatches == []
    assert report.has_references_section is True
    assert report.inline_citation_count == 3
    assert report.ok is True


def test_unknown_ids_and_misnumbered_title_are_reported():
    # [7] is not in the list; the section lists notes.txt under [2].
    answer = (
        "Weight is 18 kg [7], see also [2].\n\n"
        "### References\n"
        "- [2] notes.txt\n"
        "- [9] Something else\n"
    )
    report = check_citations(answer, REFS)
    assert report.unknown == ["7", "9"]
    assert [
        (m.reference_id, m.file_path, m.matching_reference_id)
        for m in report.title_mismatches
    ] == [("2", "specs/revised.md", "3")]
    assert report.ok is False
    assert report.to_dict()["ok"] is False


@pytest.mark.parametrize(
    ("answer", "cited", "unknown"),
    [
        pytest.param("Facts [1, 3].", ["1", "3"], [], id="comma-group"),
        pytest.param("Facts [1-3].", ["1", "2", "3"], [], id="range"),
        pytest.param("Facts [1–2].", ["1", "2"], [], id="en-dash-range"),
        pytest.param("Facts [^3].", ["3"], [], id="caret"),
        pytest.param("Facts [03].", ["3"], [], id="leading-zero"),
        pytest.param("See [1](https://x.test) and items[2].", [], [], id="link-index"),
        pytest.param("```\nx = a[2]\n```\nAnd `b[3]` [1].", ["1"], [], id="code"),
        pytest.param("Years [1-2024] and [3-1].", [], [], id="implausible-range"),
    ],
)
def test_inline_citation_forms(answer, cited, unknown):
    report = check_citations(answer, REFS)
    assert report.cited == cited
    assert report.unknown == unknown


def test_section_ends_at_next_heading_and_body_after_is_not_section():
    answer = (
        "Body [1].\n**References:**\n- [3] notes.txt\n## Appendix\n- [2] not a ref\n"
    )
    report = check_citations(answer, REFS)
    assert report.has_references_section is True
    # The appendix line is neither a section entry nor body text.
    assert report.cited == ["1", "3"]


def test_empty_answer_cites_nothing():
    report = check_citations("", REFS)
    assert report.cited == []
    assert report.uncited == ["1", "2", "3"]
    assert report.has_references_section is False


def test_mark_cited_references_keeps_ids_and_optionally_filters():
    report = check_citations("Only [2].", REFS)
    marked = mark_cited_references(REFS, report)
    assert [(r["reference_id"], r["cited"]) for r in marked] == [
        ("1", False),
        ("2", True),
        ("3", False),
    ]
    assert mark_cited_references(REFS, report, only_cited=True) == [
        {"reference_id": "2", "file_path": "specs/revised.md", "cited": True}
    ]
    # The input list is not modified.
    assert "cited" not in REFS[1]
