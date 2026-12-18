"""Calendar exports should contribute human-readable records, not wire data."""

import pytest

from lightrag.parser.legacy.extractors import extract_text

pytestmark = pytest.mark.offline


def test_calendar_event_unfolds_before_utf8_decode_and_skips_noise():
    data = (
        b"\xef\xbb\xbfBEGIN:VCALENDAR\r\nVERSION:2.0\r\n"
        b"BEGIN:VTIMEZONE\r\nTZID:Europe/Paris\r\nEND:VTIMEZONE\r\n"
        b"BEGIN:VEVENT\r\nUID:internal\r\n"
        b"summary:Caf\xc3\r\n \xa9 review\r\n"
        b"DTSTART;TZID=Europe/Paris:20260302T093000\r\n"
        b"DTEND:20260302T093000Z\r\n"
        b'ORGANIZER;CN="Ops: East; Team":mailto:ops@example.org\r\n'
        b"ATTENDEE;CN=Alex:mailto:alex@example.org\r\n"
        b"ATTENDEE:mailto:lee@example.org\r\n"
        b"LOCATION:Room 2\\, East\r\n"
        b"DESCRIPTION:Topic: costs\\nBring A\\;B and C\\\\notes\r\n"
        b"ATTACH;ENCODING=BASE64;VALUE=BINARY:AAAA\r\n\tBBBB\r\n"
        b"BEGIN:VALARM\r\nDESCRIPTION:Reminder\r\nEND:VALARM\r\n"
        b"END:VEVENT\r\nEND:VCALENDAR\r\n"
    )
    assert extract_text(data, ".ICS") == (
        "Event\nSummary: Café review\nStart: 2026-03-02 09:30:00 (Europe/Paris)\n"
        "End: 2026-03-02 09:30:00 UTC\nOrganizer: Ops: East; Team\n"
        "Attendee: Alex\nAttendee: lee@example.org\nLocation: Room 2, East\n"
        "Description: Topic: costs\nBring A;B and C\\notes"
    )


def test_all_day_recurrence_and_task_stay_separate():
    data = b"""BEGIN:VCALENDAR
BEGIN:VEVENT
SUMMARY:Release
DTSTART;VALUE=DATE:20261001
DTEND;VALUE=DATE:20261002
RRULE:FREQ=YEARLY
EXDATE;VALUE=DATE:20271001,20281001
END:VEVENT
BEGIN:VTODO
SUMMARY:Prepare notes
DUE:20260930T170000
STATUS:NEEDS-ACTION
END:VTODO
END:VCALENDAR
"""
    assert extract_text(data, "ics") == (
        "Event\nSummary: Release\nStart: 2026-10-01\nEnd (exclusive): 2026-10-02\n"
        "Recurrence: FREQ=YEARLY\nExcluded dates: 2027-10-01, 2028-10-01\n\n"
        "Task\nSummary: Prepare notes\nDue: 2026-09-30 17:00:00\nStatus: NEEDS-ACTION"
    )
