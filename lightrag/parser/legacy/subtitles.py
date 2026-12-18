"""Subtitle and caption files (WebVTT ``.vtt``, SubRip ``.srt``) as transcripts.

A caption file is a transcript cut into display-sized cues, each carrying a
timing line and markup. Indexed as raw text, the timing lines and tags fill
the chunks with noise, a sentence is split across cues, and the "rolling"
captions that YouTube and other live-caption tools write repeat every line
two or three times. That noise reaches the chunks, the embeddings and the
entity extractor.

:func:`extract_subtitles` turns the cues back into the transcript:

* timing lines, cue numbers and identifiers, ``NOTE``/``STYLE``/``REGION``
  blocks and the ``WEBVTT`` header are dropped;
* cue markup is removed and its text kept: ``<b>``/``<i>``/``<u>``/``<c.x>``,
  ``<ruby>``/``<rt>``, ``<lang>``, inline karaoke timestamps
  (``<00:00:01.500>``), SubRip ``<font>`` tags and ``{\\an8}``-style
  positioning codes; character references (``&amp;``, ``&nbsp;``) are decoded;
* a WebVTT voice span (``<v Alice>``, ``<v.loud Bob>``) names the speaker;
* lines that only describe sound (``[Music]``, ``(laughs)``, ``♪ ♪``) are
  dropped;
* rolling-caption repeats are removed: a cue's leading lines that repeat
  the last lines already written are skipped, and so is a cue identical to
  the one before it;
* the cues are joined into paragraphs. A paragraph breaks when the speaker
  changes, after a pause of :data:`PARAGRAPH_GAP_SECONDS`, or once it passes
  :data:`PARAGRAPH_MAX_CHARS`. Each paragraph starts with its start time,
  ``[HH:MM:SS]``, and its speaker, when there is one, so that a chunk, and
  an answer that cites it, can still be placed in the recording.

Best effort, like the other legacy extractors: a malformed cue is skipped,
not fatal. A file with no readable cue raises ``LegacyExtractionError`` so
the document fails at the parse stage instead of indexing an empty text.
"""

from __future__ import annotations

import html
import re
from dataclasses import dataclass

# A pause between two cues longer than this starts a new paragraph.
PARAGRAPH_GAP_SECONDS = 4.0
# A paragraph that has passed this many characters ends at its next cue, so
# that long monologues still get a timestamp every few sentences.
PARAGRAPH_MAX_CHARS = 1200

# ``[HH:]MM:SS(.|,)mmm``. Hours are optional in WebVTT, and real SubRip files
# use either separator before the milliseconds, or 1-2 digit fields.
_TIMESTAMP = r"(?:\d+:)?\d{1,2}:\d{1,2}(?:[.,]\d{1,3})?"
_TIMING_LINE = re.compile(rf"^\s*({_TIMESTAMP})\s*-->\s*({_TIMESTAMP})(?:\s+.*)?$")

# WebVTT voice span: ``<v Name>``, ``<v.class Name>``. The name runs to ``>``.
_VOICE_TAG = re.compile(r"<v(?:\.[^\s>]*)?(?:\s+([^>]*))?>", re.IGNORECASE)
# Ruby annotation text (``<rt>…</rt>``) is a pronunciation guide, not speech.
_RUBY_TEXT = re.compile(r"<rt>.*?</rt>", re.IGNORECASE | re.DOTALL)
# Any remaining tag, including inline karaoke timestamps ``<00:01.000>``.
_TAG = re.compile(r"</?[A-Za-z0-9:.][^<>]*>")
# SubRip/ASS override blocks such as ``{\an8}`` or ``{\i1}``.
_ASS_OVERRIDE = re.compile(r"\{\\[^{}]*\}")
# A line that only describes sound: ``[Music]``, ``(applause)``, ``♪ ♪``.
_SOUND_ONLY = re.compile(r"^(?:\[[^\[\]]*\]|\([^()]*\)|[♪♫#\s]+)$")
_SPACES = re.compile(r"[ \t ]+")
# Unicode direction marks that ``&lrm;``/``&rlm;`` decode to.
_DIRECTION_MARKS = dict.fromkeys(map(ord, "‎‏‪‫‬"))


@dataclass
class _Cue:
    start: float
    end: float
    speaker: str | None
    lines: list[str]


def _seconds(stamp: str) -> float:
    """Seconds in a cue timestamp (``[HH:]MM:SS[.mmm]``)."""
    clock, _, fraction = stamp.replace(",", ".").partition(".")
    total = 0
    for part in clock.split(":"):
        total = total * 60 + int(part)
    return total + (float(f"0.{fraction}") if fraction else 0.0)


def _clock(seconds: float) -> str:
    whole = int(seconds)
    return f"{whole // 3600:02d}:{whole % 3600 // 60:02d}:{whole % 60:02d}"


def _clean_line(line: str) -> str:
    line = _RUBY_TEXT.sub("", line)
    line = _ASS_OVERRIDE.sub("", line)
    line = _TAG.sub("", line)
    line = html.unescape(line).translate(_DIRECTION_MARKS)
    return _SPACES.sub(" ", line).strip()


def _parse_cue_text(raw_lines: list[str]) -> tuple[str | None, list[str]]:
    """The speaker named by the cue's first voice span, and its clean lines."""
    speaker = None
    lines: list[str] = []
    for raw in raw_lines:
        match = _VOICE_TAG.search(raw)
        if match and speaker is None and match.group(1):
            name = _clean_line(match.group(1))
            speaker = name or None
        line = _clean_line(raw)
        if line and not _SOUND_ONLY.match(line):
            lines.append(line)
    return speaker, lines


def _parse_cues(text: str) -> list[_Cue]:
    """Every timed cue in ``text``, in file order.

    Line based, which covers both formats: a timing line opens a cue and an
    empty line closes it. A line of spaces does not: WebVTT allows one inside
    a cue, and YouTube writes one. The header, ``NOTE``, ``STYLE`` and
    ``REGION`` blocks sit outside any cue and fall out. The line just before
    a timing line is the cue's number or identifier and is dropped, also when
    a malformed file separates cues with a line of spaces instead of an
    empty line.
    """
    blocks: list[tuple[str, str, list[str]]] = []
    payload: list[str] | None = None
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    for line in normalized.split("\n"):
        match = _TIMING_LINE.match(line)
        if match:
            if payload and (
                payload[-1].strip().isdigit()
                or (len(payload) > 1 and not payload[-2].strip())
            ):
                payload.pop()
            payload = []
            blocks.append((match.group(1), match.group(2), payload))
        elif line == "":
            payload = None
        elif payload is not None:
            payload.append(line)

    cues: list[_Cue] = []
    for start, end, raw_lines in blocks:
        try:
            start_s, end_s = _seconds(start), _seconds(end)
        except ValueError:
            continue
        speaker, cue_lines = _parse_cue_text(raw_lines)
        if cue_lines:
            cues.append(_Cue(start_s, end_s, speaker, cue_lines))
    return cues


def _new_lines(previous: list[str], lines: list[str]) -> list[str]:
    """``lines`` without the leading lines that repeat the end of ``previous``.

    Rolling captions show a line, then the same line with the next one under
    it, then that line with the next, and so on. The longest suffix of what
    was already written that is also a prefix of this cue is the repeat.
    """
    for overlap in range(min(len(previous), len(lines)), 0, -1):
        if previous[-overlap:] == lines[:overlap]:
            return lines[overlap:]
    return lines


def _join(lines: list[str]) -> str:
    """One paragraph body. Display line breaks become spaces, except before a
    dialogue dash (``- Hi.`` ``- Hello.``), which marks a new speaker."""
    out = ""
    for line in lines:
        if not out:
            out = line
        elif line.startswith("-"):
            out += "\n" + line
        else:
            out += " " + line
    return out


def extract_subtitles(text: str) -> str:
    """Transcript text of a decoded ``.vtt`` or ``.srt`` file.

    Raises :class:`~lightrag.parser.legacy.extractors.LegacyExtractionError`
    when the file holds no cue with text.
    """
    from lightrag.parser.legacy.extractors import LegacyExtractionError

    cues = _parse_cues(text.lstrip("﻿"))
    if not cues:
        raise LegacyExtractionError("subtitle file contains no timed cue with text")

    paragraphs: list[tuple[float, str | None, list[str]]] = []
    written: list[str] = []  # every line written so far, for repeat detection
    last_cue: _Cue | None = None
    last_end = 0.0
    size = 0
    for cue in cues:
        # A WebVTT voice span names the speaker of that cue only; a cue
        # without one continues the current speaker's turn.
        speaker = cue.speaker or (paragraphs[-1][1] if paragraphs else None)
        if last_cue is not None and cue.lines == last_cue.lines:
            last_end = max(last_end, cue.end)
            continue
        lines = _new_lines(written, cue.lines)
        last_cue = cue
        if not lines:
            last_end = max(last_end, cue.end)
            continue
        if (
            not paragraphs
            or speaker != paragraphs[-1][1]
            or cue.start - last_end > PARAGRAPH_GAP_SECONDS
            or size >= PARAGRAPH_MAX_CHARS
        ):
            paragraphs.append((cue.start, speaker, []))
            size = 0
        paragraphs[-1][2].extend(lines)
        written.extend(lines)
        size += sum(len(line) + 1 for line in lines)
        last_end = max(last_end, cue.end)

    rendered = []
    for start, speaker, lines in paragraphs:
        prefix = f"[{_clock(start)}] " + (f"{speaker}: " if speaker else "")
        rendered.append(prefix + _join(lines))
    return "\n\n".join(rendered)
