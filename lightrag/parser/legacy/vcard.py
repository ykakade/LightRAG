"""Read vCard contact exports (``.vcf`` / ``.vcard``) as labelled plain text.

A raw vCard is a poor document: values are folded across lines, escaped
(``\\,`` ``\\;`` ``\\n``), split into positional components (``N``, ``ADR``,
``ORG``), and a contact photo is an inline base64 blob that can dwarf the
rest of the file. :func:`vcard_to_text` turns each card into one block of
``Label: value`` lines a chunker and an entity extractor can use, and drops
the payloads that carry no text.

Rules a caller relies on:

- Returns ``None`` when the text is not a vCard (its first non-blank line is
  not ``BEGIN:VCARD``). ``.vcf`` is also the genomics Variant Call Format,
  which must stay readable as plain text.
- Returns ``""`` for a vCard with no readable property; the caller decides
  whether that is an error.
- vCard 2.1, 3.0 and 4.0 (RFC 2426, RFC 6350) are read. Quoted-printable
  values are decoded with their ``CHARSET``; so are raw 8-bit values when the
  file is not UTF-8 (``raw_bytes``).
- Binary values (``ENCODING=b`` / ``BASE64``, ``data:`` URIs), identifiers
  (``UID``, ``REV``, ``PRODID``...) and unknown ``X-`` extensions are left
  out. A line that does not parse as a property is skipped, not an error.
"""

from __future__ import annotations

from collections.abc import Iterator
import quopri
import re

# Property -> label. Order of the output follows the order in the card.
_LABELS = {
    "NICKNAME": "Nickname",
    "ORG": "Organization",
    "TITLE": "Title",
    "ROLE": "Role",
    "EMAIL": "Email",
    "TEL": "Phone",
    "ADR": "Address",
    "BDAY": "Birthday",
    "ANNIVERSARY": "Anniversary",
    "X-ANNIVERSARY": "Anniversary",
    "GENDER": "Gender",
    "LANG": "Language",
    "URL": "Website",
    "IMPP": "Instant messaging",
    "X-SOCIALPROFILE": "Social profile",
    "RELATED": "Related",
    "X-ABRELATEDNAMES": "Related",
    "MEMBER": "Member",
    "CATEGORIES": "Categories",
    "NOTE": "Note",
}
# Relationship extensions some clients write instead of RELATED.
for _client in ("X", "X-EVOLUTION", "X-MS", "X-KADDRESSBOOK"):
    for _role in ("ASSISTANT", "MANAGER", "SPOUSE"):
        _LABELS[f"{_client}-{_role}"] = _role.capitalize()

# Type parameters that say nothing a reader needs.
_NOISE_TYPES = frozenset({"internet", "pref", "voice", "x400", "x-internet"})
_GENDERS = {"M": "male", "F": "female", "O": "other", "N": "none", "U": "unknown"}
# Values written as a list of comma-separated items (RFC 6350 "text-list").
_LIST_PROPERTIES = frozenset({"NICKNAME", "CATEGORIES"})

_NAME = re.compile(r"(?:([A-Za-z0-9-]+)\.)?([A-Za-z0-9-]+)")
# Apple wraps its built-in labels as "_$!<Spouse>!$_".
_APPLE_LABEL = re.compile(r"^_\$!<(.*)>!\$_$")


class _Property:
    __slots__ = ("group", "name", "params", "value")

    def __init__(
        self, group: str, name: str, params: dict[str, list[str]], value: str
    ) -> None:
        self.group = group
        self.name = name
        self.params = params
        self.value = value


def _split_unescaped(value: str, sep: str) -> list[str]:
    """Split on ``sep`` where it is not backslash-escaped; escapes are kept."""
    parts, current, i = [], [], 0
    while i < len(value):
        char = value[i]
        if char == "\\" and i + 1 < len(value):
            current.append(value[i : i + 2])
            i += 2
            continue
        if char == sep:
            parts.append("".join(current))
            current = []
        else:
            current.append(char)
        i += 1
    parts.append("".join(current))
    return parts


def _unescape(value: str) -> str:
    return re.sub(
        r"\\(.)",
        lambda m: "\n" if m.group(1) in "nN" else m.group(1),
        value,
    )


def _parse_params(raw: str) -> dict[str, list[str]]:
    """``;TYPE=work,voice;PREF=1;HOME`` -> ``{"type": ["work", "voice", "home"], ...}``.

    A bare vCard 2.1 parameter (``HOME``, ``QUOTED-PRINTABLE``, ``BASE64``)
    is filed under the parameter it abbreviates.
    """
    params: dict[str, list[str]] = {}
    for item in _split_params(raw):
        if not item:
            continue
        name, eq, values = item.partition("=")
        if not eq:
            bare = name.upper()
            if bare in ("QUOTED-PRINTABLE", "BASE64", "B", "8BIT"):
                name, values = "ENCODING", bare
            else:
                name, values = "TYPE", name
        params.setdefault(name.lower(), []).extend(
            v.strip().strip('"') for v in values.split(",") if v.strip().strip('"')
        )
    return params


def _split_params(raw: str) -> list[str]:
    items, current, quoted = [], [], False
    for char in raw:
        if char == '"':
            quoted = not quoted
        if char == ";" and not quoted:
            items.append("".join(current))
            current = []
        else:
            current.append(char)
    items.append("".join(current))
    return items


def _parse_line(line: str) -> _Property | None:
    match = _NAME.match(line)
    if match is None:
        return None
    pos = match.end()
    # Parameters run to the first ':' outside a quoted parameter value.
    quoted = False
    while pos < len(line):
        char = line[pos]
        if char == '"':
            quoted = not quoted
        elif char == ":" and not quoted:
            break
        elif pos == match.end() and char != ";":
            return None  # the name is followed by neither ';' nor ':'
        pos += 1
    if pos >= len(line):
        return None
    group, name = match.group(1) or "", match.group(2).upper()
    params = (
        _parse_params(line[match.end() + 1 : pos]) if line[match.end()] == ";" else {}
    )
    return _Property(group.lower(), name, params, line[pos + 1 :])


def _is_quoted_printable(params: dict[str, list[str]]) -> bool:
    return any(v.upper() == "QUOTED-PRINTABLE" for v in params.get("encoding", []))


def _logical_lines(text: str) -> Iterator[str]:
    """Unfold lines, preserving whitespace after a quoted-printable soft break."""
    parts: list[str] = []
    quoted_printable = None
    for physical in re.split(r"\r\n|\r|\n", text):
        if parts and parts[-1].endswith("="):
            if quoted_printable is None:
                prop = _parse_line("".join(parts))
                quoted_printable = prop is not None and _is_quoted_printable(
                    prop.params
                )
            if quoted_printable:
                parts[-1] = parts[-1][:-1]
                parts.append(physical)
                continue
        if parts and physical.startswith((" ", "\t")):
            parts.append(physical[1:])
            continue
        if parts:
            yield "".join(parts)
        parts = [physical]
        quoted_printable = None
    if parts:
        yield "".join(parts)


def _charset_decode(data: bytes, charset: str | None) -> str:
    for candidate in (charset, "utf-8"):
        if not candidate:
            continue
        try:
            return data.decode(candidate)
        except (LookupError, ValueError):
            continue
    return data.decode("cp1252", errors="replace")


def _decoded_value(prop: _Property, raw_bytes: bool) -> str | None:
    """The property's text, or ``None`` when it carries binary data."""
    text = _raw_value(prop, raw_bytes)
    return None if text is None else text.replace("\r\n", "\n").replace("\r", "\n")


def _raw_value(prop: _Property, raw_bytes: bool) -> str | None:
    encodings = {v.upper() for v in prop.params.get("encoding", [])}
    if encodings & {"B", "BASE64"} or prop.value.lstrip().lower().startswith("data:"):
        return None
    charset = (prop.params.get("charset") or [None])[0]
    if "QUOTED-PRINTABLE" in encodings:
        source = prop.value.encode("latin-1" if raw_bytes else "utf-8", "replace")
        return _charset_decode(quopri.decodestring(source), charset)
    if raw_bytes:
        return _charset_decode(prop.value.encode("latin-1"), charset)
    return prop.value


def _types(prop: _Property, labels: dict[str, str]) -> list[str]:
    if prop.group and prop.group in labels:
        return [labels[prop.group]]
    seen: list[str] = []
    for value in prop.params.get("type", []):
        value = value.lower()
        if value not in _NOISE_TYPES and value not in seen:
            seen.append(value)
    return seen


def _components(value: str) -> list[str]:
    return [_unescape(part).strip() for part in _split_unescaped(value, ";")]


def _format_name(value: str) -> str:
    # family; given; additional; prefixes; suffixes
    parts = [
        " ".join(_unescape(p).strip() for p in _split_unescaped(part, ",") if p.strip())
        for part in _split_unescaped(value, ";")
    ] + [""] * 5
    family, given, additional, prefix, suffix = parts[:5]
    name = " ".join(p for p in (prefix, given, additional, family) if p)
    return f"{name}, {suffix}" if name and suffix else name or suffix


def _format_value(name: str, value: str) -> str:
    if name == "ADR":
        # PO box; extended; street; locality; region; postal code; country
        return ", ".join(
            line.strip()
            for part in _components(value)
            for line in part.splitlines()
            if line.strip()
        )
    if name == "ORG":
        return " / ".join(part for part in _components(value) if part)
    if name == "GENDER":
        sex, _, identity = value.partition(";")
        words = [_GENDERS.get(sex.strip().upper(), _unescape(sex).strip())]
        words.append(_unescape(identity).strip())
        return ", ".join(w for w in words if w)
    if name in _LIST_PROPERTIES:
        return ", ".join(
            _unescape(item).strip()
            for item in _split_unescaped(value, ",")
            if item.strip()
        )
    text = _unescape(value).strip()
    if name == "TEL" and text.lower().startswith("tel:"):
        text = text[4:]
    elif name == "EMAIL" and text.lower().startswith("mailto:"):
        text = text[7:]
    return text


def _card_text(props: list[_Property], raw_bytes: bool) -> str:
    # Apple groups a property with an X-ABLabel naming its type.
    labels: dict[str, str] = {}
    for prop in props:
        if prop.name == "X-ABLABEL" and prop.group:
            text = _decoded_value(prop, raw_bytes)
            if text:
                text = _unescape(text).strip()
                apple = _APPLE_LABEL.match(text)
                labels[prop.group] = (apple.group(1) if apple else text).lower()

    full_name = structured = kind = ""
    lines: list[str] = []
    for prop in props:
        text = _decoded_value(prop, raw_bytes)
        if text is None or not text.strip():
            continue
        if prop.name == "FN" and not full_name:
            full_name = _unescape(text).strip()
            continue
        if prop.name == "N" and not structured:
            structured = _format_name(text)
            continue
        if prop.name == "KIND":
            kind = _unescape(text).strip().lower()
            continue
        label = _LABELS.get(prop.name)
        if label is None:
            continue
        if prop.name == "RELATED" and text.lower().startswith("urn:"):
            continue  # an identifier of another card, not a name
        value = _format_value(prop.name, text)
        if not value:
            continue
        types = _types(prop, labels)
        line = (
            f"{label} ({', '.join(types)}): {value}" if types else f"{label}: {value}"
        )
        if line not in lines:
            lines.append(line)

    if not (full_name or structured or lines):
        return ""
    header = [f"Contact: {full_name or structured or 'Unnamed contact'}"]
    if structured and full_name and structured != full_name:
        header.append(f"Name: {structured}")
    if kind and kind != "individual":
        header.append(f"Kind: {kind}")
    return "\n".join(header + lines)


def vcard_to_text(text: str, *, raw_bytes: bool = False) -> str | None:
    """Readable text of every card in ``text``; see the module docstring.

    ``raw_bytes``: ``text`` is the file's bytes decoded as Latin-1 because they
    were not UTF-8, so each value is re-decoded with its ``CHARSET`` (default
    UTF-8, then CP1252).
    """
    lines = _logical_lines(text)
    first = next((line for line in lines if line.strip()), "")
    if first.strip().upper() != "BEGIN:VCARD":
        return None

    cards: list[str] = []
    props: list[_Property] = []
    depth = 1  # The first BEGIN:VCARD was consumed above.
    for line in lines:
        marker = line.strip().upper()
        # vCard 2.1 nests an AGENT's card on the lines after "AGENT:";
        # some writers start it on the same line.
        if marker in ("BEGIN:VCARD", "AGENT:BEGIN:VCARD"):
            depth += 1
            if depth == 1:
                props = []
            continue
        if marker == "END:VCARD":
            if depth == 1:
                cards.append(_card_text(props, raw_bytes))
            depth = max(depth - 1, 0)
            continue
        # Outside a card, or inside a 2.1 AGENT card nested in one.
        if depth != 1:
            continue
        prop = _parse_line(line)
        if prop is not None:
            props.append(prop)
    if depth:
        cards.append(_card_text(props, raw_bytes))  # unterminated last card
    return "\n\n".join(card for card in cards if card)
