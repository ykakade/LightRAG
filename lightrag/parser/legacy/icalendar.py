"""Extract searchable event and task text from iCalendar exports."""

from __future__ import annotations

import re
from datetime import datetime

_COMPONENTS = {"VEVENT": "Event", "VTODO": "Task"}
_LABELS = {
    "SUMMARY": "Summary",
    "DESCRIPTION": "Description",
    "LOCATION": "Location",
    "STATUS": "Status",
    "ORGANIZER": "Organizer",
    "ATTENDEE": "Attendee",
    "DTSTART": "Start",
    "DTEND": "End",
    "DUE": "Due",
    "COMPLETED": "Completed",
    "DURATION": "Duration",
    "RRULE": "Recurrence",
    "RECURRENCE-ID": "Original occurrence",
    "EXDATE": "Excluded dates",
    "RDATE": "Additional dates",
}
_DATES = {"DTSTART", "DTEND", "DUE", "COMPLETED", "RECURRENCE-ID", "EXDATE", "RDATE"}


def _content_line(line: str) -> tuple[str, dict[str, str], str]:
    # Quoted parameter values can themselves contain ':' and ';'.
    parts = []
    start = 0
    quoted = False
    for index, char in enumerate(line):
        if char == '"':
            quoted = not quoted
        elif not quoted and char in ";:":
            parts.append(line[start:index])
            start = index + 1
            if char == ":":
                break
    else:
        raise ValueError("Missing property delimiter")

    params = {}
    for part in parts[1:]:
        key, _, value = part.partition("=")
        params[key.upper()] = value.strip('"')
    return parts[0].upper(), params, line[start:].strip()


def _date(value: str) -> str:
    try:
        if len(value) == 8:
            return datetime.strptime(value, "%Y%m%d").date().isoformat()
        if len(value.removesuffix("Z")) == 15:
            stamp = datetime.strptime(value.removesuffix("Z"), "%Y%m%dT%H%M%S")
            return str(stamp) + (" UTC" if value.endswith("Z") else "")
    except ValueError:
        pass
    # Preserve unfamiliar values (including RDATE periods) verbatim.
    return value


def _field(name: str, params: dict[str, str], value: str) -> str:
    label = _LABELS[name]
    if name in _DATES:
        if name == "DTEND" and re.fullmatch(r"[0-9]{8}", value):
            label = "End (exclusive)"
        value = ", ".join(_date(item) for item in value.split(","))
        if params.get("TZID"):
            value += f" ({params['TZID']})"
    elif name in {"ATTENDEE", "ORGANIZER"}:
        value = params.get("CN") or re.sub("^mailto:", "", value, flags=re.I)
    elif name in {"SUMMARY", "DESCRIPTION", "LOCATION"}:
        value = re.sub(r"\\([nN,;\\])", lambda m: "\n" if m[1] in "nN" else m[1], value)
    return f"{label}: {value}"


def extract_calendar(data: bytes) -> str:
    """Keep direct VEVENT/VTODO fields in source order, without expanding rules."""
    # Unfold before decoding: some exporters split a UTF-8 character across lines.
    text = re.sub(rb"\r?\n[ \t]", b"", data).decode("utf-8-sig")
    stack: list[str] = []
    records = []
    fields = []
    seen_calendar = False
    for line in text.split("\n"):
        if not line.strip():
            continue
        name, params, value = _content_line(line)
        if name == "BEGIN":
            component = value.upper()
            if not stack and component != "VCALENDAR":
                raise ValueError("Expected VCALENDAR")
            stack.append(component)
            if len(stack) == 2:
                fields = []
        elif name == "END":
            if not stack or stack[-1] != value.upper():
                raise ValueError("Mismatched component")
            component = stack.pop()
            if not stack:
                seen_calendar = True
            elif len(stack) == 1 and fields:
                records.append("\n".join([_COMPONENTS[component], *fields]))
        elif not stack:
            raise ValueError("Property outside VCALENDAR")
        elif len(stack) == 2 and stack[-1] in _COMPONENTS and name in _LABELS and value:
            fields.append(_field(name, params, value))
    if stack or not seen_calendar:
        raise ValueError("Incomplete calendar")
    return "\n\n".join(records)
