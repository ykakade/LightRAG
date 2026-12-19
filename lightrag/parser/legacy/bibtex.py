"""BibTeX (``.bib``) extraction for the legacy engine.

A ``.bib`` file is a bibliography database, not prose: indexed verbatim, the
entity extractor reads ``author = {M{\\"u}ller, J. and others}`` and
``journal = jacs`` instead of "Jörg Müller" and the journal the ``@string``
macro names. :func:`bibtex_to_text` parses the database and writes one labeled
block per reference, in file order, with the TeX markup resolved to plain text.

What the parser follows (BibTeX's own rules, so a file BibTeX accepts reads the
same here):

* An entry is ``@type{key, field = value, ...}`` or the same with
  parentheses. Text outside entries is a comment and is ignored, as is the
  body of ``@comment``; ``@preamble`` is read and discarded.
* A value is a ``{braced}`` or ``"quoted"`` string, a bare number, or a macro
  name, joined with ``#``. ``@string`` defines macros (names are
  case-insensitive); ``jan`` to ``dec`` are predefined, and an undefined
  macro reads as empty, as in BibTeX.
* Braces nest and are counted without regard to backslashes. A repeated
  field keeps its first value.
* ``crossref = {key}`` copies the fields the entry lacks from the referenced
  entry (``@inproceedings`` inheriting ``booktitle`` and ``year``).
* Names are split on ``and`` outside braces, so ``{Barnes and Noble}`` stays
  one corporate author; ``Last, First`` and ``Last, Jr, First`` are turned to
  reading order and ``others`` becomes ``et al.``.

TeX accents (``\\"o``, ``{\\'e}``, ``\\v{c}``), the special letters (``\\ss``,
``\\o``, ``\\aa`` ...), escaped specials (``\\&``, ``\\%``), dashes and ties are
converted; other commands keep their argument text (``\\emph{x}`` -> ``x``).

An entry or ``@string`` that does not close fails the whole file with the line
where it starts, instead of silently indexing a truncated bibliography.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from typing import NoReturn

from lightrag.parser.legacy.extractors import LegacyExtractionError

_MONTH_MACROS = {
    "jan": "January",
    "feb": "February",
    "mar": "March",
    "apr": "April",
    "may": "May",
    "jun": "June",
    "jul": "July",
    "aug": "August",
    "sep": "September",
    "oct": "October",
    "nov": "November",
    "dec": "December",
}

# Fields written first, in this order, under these labels; any other field
# follows in file order under its own (capitalized) name.
_FIELD_LABELS = {
    "title": "Title",
    "author": "Author",
    "editor": "Editor",
    "year": "Year",
    "month": "Month",
    "date": "Date",
    "journal": "Journal",
    "journaltitle": "Journal",
    "booktitle": "Book title",
    "series": "Series",
    "volume": "Volume",
    "number": "Number",
    "pages": "Pages",
    "chapter": "Chapter",
    "edition": "Edition",
    "publisher": "Publisher",
    "organization": "Organization",
    "institution": "Institution",
    "school": "School",
    "address": "Address",
    "howpublished": "Published",
    "type": "Type",
    "note": "Note",
    "abstract": "Abstract",
    "keywords": "Keywords",
    "doi": "DOI",
    "isbn": "ISBN",
    "issn": "ISSN",
    "url": "URL",
}
_NAME_FIELDS = frozenset({"author", "editor"})

# Characters that end a field name, entry type or macro name.
_NAME_STOP = frozenset(' \t\r\n=,#{}()"%')


@dataclass
class _Entry:
    entry_type: str
    key: str
    fields: dict[str, str] = field(default_factory=dict)


class _BibReader:
    """Single forward pass over the database text."""

    def __init__(self, text: str) -> None:
        self.text = text
        self.pos = 0
        self.macros: dict[str, str] = dict(_MONTH_MACROS)
        self.entries: list[_Entry] = []

    # -- helpers -----------------------------------------------------------
    def _line(self, pos: int) -> int:
        return self.text.count("\n", 0, pos) + 1

    def _fail(self, start: int, message: str) -> NoReturn:
        raise LegacyExtractionError(
            f"BibTeX entry starting at line {self._line(start)}: {message}"
        )

    def _skip_space(self) -> None:
        text, n = self.text, len(self.text)
        while self.pos < n and text[self.pos].isspace():
            self.pos += 1

    def _peek(self) -> str:
        return self.text[self.pos] if self.pos < len(self.text) else ""

    def _name(self) -> str:
        start = self.pos
        text, n = self.text, len(self.text)
        while self.pos < n and text[self.pos] not in _NAME_STOP:
            self.pos += 1
        return text[start : self.pos]

    def _balanced(self, start: int, closer: str) -> str:
        """Read up to ``closer`` at brace depth 0; ``self.pos`` is past it."""
        text, n = self.text, len(self.text)
        depth = 0
        begin = self.pos
        while self.pos < n:
            ch = text[self.pos]
            if ch == "{":
                depth += 1
            elif ch == "}":
                if depth == 0:
                    if closer == "}":
                        self.pos += 1
                        return text[begin : self.pos - 1]
                    self._fail(start, "unbalanced '}'")
                depth -= 1
            elif ch == closer and depth == 0:
                self.pos += 1
                return text[begin : self.pos - 1]
            self.pos += 1
        self._fail(start, f"missing closing {closer!r}")

    def _value(self, start: int) -> str:
        """A ``#``-joined value; stops before the separator that follows it."""
        parts: list[str] = []
        while True:
            self._skip_space()
            ch = self._peek()
            if ch == "{":
                self.pos += 1
                parts.append(self._balanced(start, "}"))
            elif ch == '"':
                self.pos += 1
                parts.append(self._balanced(start, '"'))
            elif ch.isdigit():
                begin = self.pos
                while self._peek().isdigit():
                    self.pos += 1
                parts.append(self.text[begin : self.pos])
            elif ch and ch not in _NAME_STOP:
                parts.append(self.macros.get(self._name().lower(), ""))
            else:
                self._fail(start, f"expected a value at line {self._line(self.pos)}")
            self._skip_space()
            if self._peek() != "#":
                return "".join(parts)
            self.pos += 1

    # -- top level ---------------------------------------------------------
    def read(self) -> list[_Entry]:
        text = self.text
        while True:
            at = text.find("@", self.pos)
            if at < 0:
                return self.entries
            self.pos = at + 1
            self._skip_space()
            entry_type = self._name().lower()
            self._skip_space()
            opener = self._peek()
            # An "@" that does not start an entry (an e-mail address in the
            # comment text between entries) is comment text too. Every entry
            # type is a plain word, so "@example.org (" is not one.
            if not entry_type.isalpha() or not entry_type.isascii():
                continue
            if not opener or opener not in "{(":
                continue
            self.pos += 1
            closer = "}" if opener == "{" else ")"
            if entry_type == "comment":
                self._balanced(at, closer)
            elif entry_type == "preamble":
                self._value(at)
                self._expect_close(at, closer)
            elif entry_type == "string":
                self._string(at, closer)
            else:
                self._entry(at, entry_type, closer)

    def _expect_close(self, start: int, closer: str) -> None:
        self._skip_space()
        if self._peek() == ",":  # tolerated trailing comma
            self.pos += 1
            self._skip_space()
        if self._peek() != closer:
            self._fail(start, f"missing closing {closer!r}")
        self.pos += 1

    def _string(self, start: int, closer: str) -> None:
        self._skip_space()
        name = self._name().lower()
        self._skip_space()
        if not name or self._peek() != "=":
            self._fail(start, "@string needs 'name = value'")
        self.pos += 1
        self.macros[name] = self._value(start)
        self._expect_close(start, closer)

    def _entry(self, start: int, entry_type: str, closer: str) -> None:
        text, n = self.text, len(self.text)
        self._skip_space()
        key_start = self.pos
        while self.pos < n and text[self.pos] not in ",\r\n" + closer:
            self.pos += 1
        entry = _Entry(entry_type, text[key_start : self.pos].strip())
        while True:
            self._skip_space()
            ch = self._peek()
            if ch == closer:
                self.pos += 1
                break
            if ch == ",":
                self.pos += 1
                continue
            if not ch:
                self._fail(start, f"missing closing {closer!r}")
            name = self._name().lower()
            self._skip_space()
            if not name or self._peek() != "=":
                self._fail(
                    start, f"expected 'field = value' at line {self._line(self.pos)}"
                )
            self.pos += 1
            value = self._value(start)
            entry.fields.setdefault(name, value)
            if not self._peek():
                self._fail(start, f"missing closing {closer!r}")
            if self._peek() not in (",", closer):
                self._fail(
                    start, f"expected ',' or {closer!r} at line {self._line(self.pos)}"
                )
        self.entries.append(entry)


# ---------------------------------------------------------------------------
# TeX -> text
# ---------------------------------------------------------------------------
_ACCENTS = {
    "`": "\u0300",
    "'": "\u0301",
    "^": "\u0302",
    "~": "\u0303",
    "=": "\u0304",
    "u": "\u0306",
    ".": "\u0307",
    '"': "\u0308",
    "r": "\u030a",
    "H": "\u030b",
    "v": "\u030c",
    "d": "\u0323",
    "c": "\u0327",
    "k": "\u0328",
    "b": "\u0331",
}
_ACCENT_BASE = r"(\\[ij](?![A-Za-z])|[A-Za-z])"
# Symbol accents may touch their letter (\"o); letter accents need a brace or
# a space (\v{c}, \c c) so that \cite or \bf is not read as an accent.
_SYMBOL_ACCENT = re.compile(
    r"\{?\\([`'^\"~=.])\s*(?:\{\s*" + _ACCENT_BASE + r"\s*\}|" + _ACCENT_BASE + r")\}?"
)
_LETTER_ACCENT = re.compile(
    r"\{?\\([uvHckrbd])(?:\s*\{\s*"
    + _ACCENT_BASE
    + r"\s*\}|\s+"
    + _ACCENT_BASE
    + r")\}?"
)
_SYMBOLS = {
    "ss": "ß",
    "ae": "æ",
    "AE": "Æ",
    "oe": "œ",
    "OE": "Œ",
    "aa": "å",
    "AA": "Å",
    "o": "ø",
    "O": "Ø",
    "l": "ł",
    "L": "Ł",
    "i": "ı",
    "j": "ȷ",
    "dots": "…",
    "ldots": "…",
    "textendash": "–",
    "textemdash": "—",
    "textquoteright": "’",
    "textquoteleft": "‘",
    "textregistered": "®",
    "texttrademark": "™",
    "copyright": "©",
    "S": "§",
    "P": "¶",
    "TeX": "TeX",
    "LaTeX": "LaTeX",
    "BibTeX": "BibTeX",
}
_SYMBOL_COMMAND = re.compile(
    r"\\("
    + "|".join(sorted(_SYMBOLS, key=len, reverse=True))
    + r")(?![A-Za-z])(?:\{\}|\s*)"
)
_ESCAPED = {
    "&": "&",
    "%": "%",
    "$": "\x02",
    "#": "#",
    "_": "_",
    "{": "\x00",
    "}": "\x01",
}
_ESCAPE = re.compile(r"\\([&%$#_{}])")
_SPACE_COMMAND = re.compile(r"\\(?:\\|[ ,;:!])")
_COMMAND = re.compile(r"\\[A-Za-z]+\*?\s*|\\.")
_SPACES = re.compile(r"\s+")


def _accent(match: re.Match[str]) -> str:
    base = match.group(2) or match.group(3)
    base = base[-1] if base.startswith("\\") else base
    return unicodedata.normalize("NFC", base + _ACCENTS[match.group(1)])


def latex_to_text(value: str) -> str:
    """Plain text of one BibTeX field value (TeX markup resolved, braces gone)."""
    value = _SPACE_COMMAND.sub(" ", value)
    value = _ESCAPE.sub(lambda m: _ESCAPED[m.group(1)], value)
    value = _SYMBOL_ACCENT.sub(_accent, value)
    value = _LETTER_ACCENT.sub(_accent, value)
    value = _SYMBOL_COMMAND.sub(lambda m: _SYMBOLS[m.group(1)], value)
    value = _COMMAND.sub("", value)
    value = value.replace("---", "—").replace("--", "–")
    value = value.replace("``", "“").replace("''", "”").replace("~", " ")
    value = value.replace("$", "").replace("{", "").replace("}", "")
    value = value.replace("\x00", "{").replace("\x01", "}").replace("\x02", "$")
    return _SPACES.sub(" ", value).strip()


def _split_top_level(value: str, pattern: re.Pattern[str]) -> list[str]:
    """Split ``value`` on ``pattern`` matches that sit outside braces."""
    depth_at: list[int] = []
    depth = 0
    for ch in value:
        depth_at.append(depth)
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth = max(depth - 1, 0)
    parts: list[str] = []
    last = 0
    for match in pattern.finditer(value):
        if depth_at[match.start()] == 0:
            parts.append(value[last : match.start()])
            last = match.end()
    parts.append(value[last:])
    return parts


_AND = re.compile(r"\s+and\s+", re.IGNORECASE)
_COMMA = re.compile(r",")


def bibtex_names(value: str) -> list[str]:
    """The names of an ``author`` / ``editor`` field, in reading order."""
    names: list[str] = []
    for raw in _split_top_level(value.strip(), _AND):
        raw = raw.strip()
        if not raw:
            continue
        if raw.lower() == "others":
            names.append("et al.")
            continue
        parts = [part.strip() for part in _split_top_level(raw, _COMMA)]
        if len(parts) == 2:
            raw = f"{parts[1]} {parts[0]}"
        elif len(parts) >= 3:
            raw = f"{parts[2]} {parts[0]}, {parts[1]}"
        name = latex_to_text(raw)
        if name:
            names.append(name)
    return names


def _resolve_crossrefs(entries: list[_Entry]) -> None:
    by_key = {entry.key.lower(): entry for entry in reversed(entries) if entry.key}
    for entry in entries:
        target = entry.fields.get("crossref")
        parent = by_key.get(latex_to_text(target).lower()) if target else None
        if parent is None or parent is entry:
            continue
        for name, value in parent.fields.items():
            if name != "crossref":
                entry.fields.setdefault(name, value)


def _render(index: int, entry: _Entry) -> str:
    header = f"Reference {index}"
    if entry.key:
        header += f": {entry.key}"
    lines = [f"{header} ({entry.entry_type})"]
    ordered = [name for name in _FIELD_LABELS if name in entry.fields]
    ordered += [name for name in entry.fields if name not in _FIELD_LABELS]
    for name in ordered:
        label = _FIELD_LABELS.get(name) or name.capitalize()
        raw = entry.fields[name]
        if name in _NAME_FIELDS:
            lines.extend(f"{label}: {person}" for person in bibtex_names(raw))
            continue
        text = latex_to_text(raw)
        if text:
            lines.append(f"{label}: {text}")
    return "\n".join(lines)


def bibtex_to_text(text: str) -> str:
    """Render a BibTeX database as one labeled text block per reference.

    Raises :class:`LegacyExtractionError` for an entry that does not close or
    holds a malformed field, and for a file with no entries at all.
    """
    entries = _BibReader(text).read()
    if not entries:
        raise LegacyExtractionError("File contains no BibTeX entries")
    _resolve_crossrefs(entries)
    return "\n\n".join(
        _render(index, entry) for index, entry in enumerate(entries, start=1)
    )
