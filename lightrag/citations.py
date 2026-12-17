"""Check the ``[n]`` citations in a generated answer against its reference list.

The answer prompts ask the LLM to cite evidence as ``[n]`` and to end with a
``### References`` section of ``- [n] Document Title`` lines, where ``n`` is a
``reference_id`` from the reference list built for that query. Nothing checks
what the model wrote. An answer can cite an id that is not in the list, list
a document under the wrong number, or leave most retrieved documents uncited.

:func:`check_citations` parses the answer and reports, per reference, whether
the answer cites it, and which citations point nowhere or name a different
document. It runs on text only: no LLM call, no storage access. The REST
flags and the report fields are described in docs/LightRAG-API-Server.md.
"""

from __future__ import annotations

import os
import re
from dataclasses import asdict, dataclass, field
from typing import Any, Iterable

__all__ = [
    "CitationReport",
    "TitleMismatch",
    "check_citations",
    "mark_cited_references",
]

# A range wider than this is not a citation (``[1-2024]``) and is not expanded.
_MAX_RANGE_SPAN = 50

_FENCE_RE = re.compile(r"^[ \t]*(```|~~~)")
_INLINE_CODE_RE = re.compile(r"(`+)(?:(?!\1).)+?\1")
_REF_HEADING_RE = re.compile(
    r"^[ \t]*(?:#{1,6}[ \t]*|\*\*[ \t]*)?"
    r"(?:references?|sources?|参考文献|参考资料|引用来源|引用)"
    r"[ \t]*:?[ \t]*(?:\*\*)?[ \t]*:?[ \t]*$",
    re.IGNORECASE,
)
_HEADING_RE = re.compile(r"^[ \t]*#{1,6}[ \t]+\S")
_REF_ENTRY_RE = re.compile(
    r"^[ \t]*(?:[-*+][ \t]+|\d+\.[ \t]+)?\[\^?(\d+)\][ \t]*(.*)$"
)
# ``[1]``, ``[1, 2]``, ``[1-3]``, ``[^1]``. Not a markdown link (``[1](url)``)
# and not an index (``items[1]``): the bracket must not follow a word char.
_INLINE_RE = re.compile(
    r"(?<![\w\]\\])\[\^?(\d+(?:[ \t]*(?:[,，;；]|[-–])[ \t]*\d+)*)\](?![(:])"
    r"|(?<=\])\[\^?(\d+(?:[ \t]*(?:[,，;；]|[-–])[ \t]*\d+)*)\](?![(:])"
)
_MD_LINK_RE = re.compile(r"\[([^\]]*)\]\([^)]*\)")


@dataclass
class TitleMismatch:
    """A References-section line whose title does not name its document."""

    reference_id: str
    cited_title: str
    file_path: str
    # The reference whose document the title does name, if exactly one does.
    matching_reference_id: str | None = None


@dataclass
class CitationReport:
    """What an answer cites, compared with the references it was given."""

    # Ids of the reference list the answer cites, in reference-list order.
    cited: list[str] = field(default_factory=list)
    # Ids of the reference list the answer never cites, in reference-list order.
    uncited: list[str] = field(default_factory=list)
    # Ids the answer cites that the reference list does not have.
    unknown: list[str] = field(default_factory=list)
    # References-section lines whose title names another (or no) document.
    title_mismatches: list[TitleMismatch] = field(default_factory=list)
    # Whether the answer ends with a recognised References section.
    has_references_section: bool = False
    # Citations in the answer body, before any References section.
    inline_citation_count: int = 0

    @property
    def ok(self) -> bool:
        """No citation points outside the list or at the wrong document."""
        return not self.unknown and not self.title_mismatches

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["ok"] = self.ok
        return data


def _normalize_id(raw: str) -> str:
    raw = raw.strip()
    return str(int(raw)) if raw.isdigit() else raw


def _expand(group: str) -> list[str]:
    ids: list[str] = []
    for part in re.split(r"[ \t]*[,，;；][ \t]*", group.strip()):
        bounds = re.split(r"[ \t]*[-–][ \t]*", part)
        if len(bounds) == 2 and bounds[0].isdigit() and bounds[1].isdigit():
            low, high = int(bounds[0]), int(bounds[1])
            if low <= high and high - low <= _MAX_RANGE_SPAN:
                ids.extend(str(n) for n in range(low, high + 1))
            # A reversed or huge range (``[1-2024]``) is not a citation.
            continue
        ids.extend(_normalize_id(b) for b in bounds if b.strip())
    return ids


def _strip_code(lines: Iterable[str]) -> list[str]:
    """Blank out fenced code blocks and inline code spans, keeping line count."""
    out: list[str] = []
    fence: str | None = None
    for line in lines:
        match = _FENCE_RE.match(line)
        if fence is None and match:
            fence = match.group(1)
            out.append("")
            continue
        if fence is not None:
            if line.strip().startswith(fence):
                fence = None
            out.append("")
            continue
        out.append(_INLINE_CODE_RE.sub(" ", line))
    return out


def _fold(text: str) -> str:
    # "Pump Manual", "pump_manual" and "pump-manual" name the same file.
    return " ".join(re.sub(r"[_\-\s]+", " ", text).split()).casefold()


def _clean_title(title: str) -> str:
    title = _MD_LINK_RE.sub(r"\1", title)
    title = title.strip().strip("*_`\"'“”‘’「」《》").strip()
    # "Title (p. 3)" still names the document; the comparison below is a
    # containment test, so only spelling variants are folded here.
    return _fold(title)


def _path_names(file_path: str) -> list[str]:
    path = file_path.strip()
    base = os.path.basename(path.replace("\\", "/")) or path
    stem, _ext = os.path.splitext(base)
    names = {_fold(path), _fold(base)}
    if stem:
        names.add(_fold(stem))
    return [n for n in names if n]


def _title_names_path(title: str, file_path: str) -> bool:
    if not title or not file_path:
        return False
    for name in _path_names(file_path):
        if title == name or name in title or (len(title) >= 4 and title in name):
            return True
    return False


def check_citations(
    answer: str | None, references: Iterable[dict[str, Any]] | None
) -> CitationReport:
    """Compare the citations in ``answer`` with ``references``.

    ``references`` is the list a query returns: dicts with ``reference_id``
    and ``file_path``. Citations are read from the answer body (``[1]``,
    ``[1, 2]``, ``[1-3]``, ``[1][2]``) and from the References section
    (``- [1] Title``). Code blocks and inline code are ignored, and so are
    markdown links such as ``[1](https://...)``.

    A References-section title is a mismatch when it names neither its own
    document's path, file name nor file stem. When it names exactly one other
    reference, that id is given as ``matching_reference_id``.
    """
    refs = [r for r in (references or []) if r.get("reference_id") not in (None, "")]
    order = [_normalize_id(str(r["reference_id"])) for r in refs]
    paths = {
        _normalize_id(str(r["reference_id"])): str(r.get("file_path") or "")
        for r in refs
    }
    report = CitationReport()
    if not answer:
        report.uncited = list(order)
        return report

    lines = _strip_code(answer.splitlines())

    section_start: int | None = None
    for index in range(len(lines) - 1, -1, -1):
        if _REF_HEADING_RE.match(lines[index]):
            section_start = index
            break

    body = lines if section_start is None else lines[:section_start]
    section = [] if section_start is None else lines[section_start + 1 :]
    report.has_references_section = section_start is not None

    cited: list[str] = []
    for line in body:
        for match in _INLINE_RE.finditer(line):
            ids = _expand(match.group(1) or match.group(2))
            report.inline_citation_count += len(ids)
            cited.extend(ids)

    for line in section:
        if _HEADING_RE.match(line):
            # Another section follows; the References section has ended.
            break
        entry = _REF_ENTRY_RE.match(line)
        if not entry:
            continue
        ref_id = _normalize_id(entry.group(1))
        cited.append(ref_id)
        file_path = paths.get(ref_id)
        title = _clean_title(entry.group(2))
        if file_path is None or not title:
            continue
        if _title_names_path(title, file_path):
            continue
        others = [
            other
            for other in order
            if other != ref_id and _title_names_path(title, paths[other])
        ]
        report.title_mismatches.append(
            TitleMismatch(
                reference_id=ref_id,
                cited_title=entry.group(2).strip(),
                file_path=file_path,
                matching_reference_id=others[0] if len(others) == 1 else None,
            )
        )

    cited_set = set(cited)
    report.cited = [ref_id for ref_id in order if ref_id in cited_set]
    report.uncited = [ref_id for ref_id in order if ref_id not in cited_set]
    known = set(order)
    unknown = sorted(
        {ref_id for ref_id in cited if ref_id not in known},
        key=lambda v: (not v.isdigit(), int(v) if v.isdigit() else 0, v),
    )
    report.unknown = unknown
    return report


def mark_cited_references(
    references: list[dict[str, Any]],
    report: CitationReport,
    *,
    only_cited: bool = False,
) -> list[dict[str, Any]]:
    """Return copies of ``references`` with a ``cited`` flag from ``report``.

    With ``only_cited`` the uncited references are dropped. Reference ids are
    kept as they are, so the answer's ``[n]`` markers still match.
    """
    cited = set(report.cited)
    marked: list[dict[str, Any]] = []
    for ref in references:
        is_cited = _normalize_id(str(ref.get("reference_id", ""))) in cited
        if only_cited and not is_cited:
            continue
        marked.append({**ref, "cited": is_cited})
    return marked
