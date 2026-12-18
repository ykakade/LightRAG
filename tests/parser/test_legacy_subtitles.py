"""Tests for the WebVTT / SubRip extractor of the legacy engine."""

from __future__ import annotations

import pytest

from lightrag.parser.legacy import subtitles
from lightrag.parser.legacy.extractors import LegacyExtractionError, extract_text

pytestmark = pytest.mark.offline


# Shape of a YouTube auto-caption track: karaoke timestamps inside the first
# showing of a line, a line of spaces inside each cue, 10 ms "hold" cues that
# repeat the line, and every line shown again above the next one.
_SPACES = " "  # the line of spaces YouTube puts inside a cue
_YOUTUBE_VTT = "\n".join(
    [
        "WEBVTT",
        "Kind: captions",
        "Language: en",
        "",
        "00:00:00.160 --> 00:00:02.869 align:start position:0%",
        _SPACES,
        "so<00:00:00.480><c> today</c><00:00:00.880><c> we're</c>"
        "<00:00:01.120><c> talking</c>",
        "",
        "00:00:02.869 --> 00:00:02.879 align:start position:0%",
        "so today we're talking",
        _SPACES,
        "",
        "00:00:02.879 --> 00:00:05.430 align:start position:0%",
        "so today we're talking",
        "about<00:00:03.200><c> graph</c><00:00:03.600><c> retrieval</c>",
        "",
        "00:00:05.430 --> 00:00:05.440 align:start position:0%",
        "about graph retrieval",
        _SPACES,
        "",
        "00:00:05.440 --> 00:00:08.000 align:start position:0%",
        "about graph retrieval",
        "[Music]",
    ]
)


def test_youtube_rolling_captions_collapse_to_one_line_of_speech():
    assert extract_text(_YOUTUBE_VTT.encode(), "vtt") == (
        "[00:00:00] so today we're talking about graph retrieval"
    )


def test_vtt_speakers_metadata_blocks_markup_and_pauses():
    vtt = (
        "﻿WEBVTT - meeting\n\n"
        "NOTE exported by the meeting tool\n"
        "00:00:59.000 --> 00:01:00.000 is not a cue inside a note\n\n"
        "STYLE\n::cue { color: yellow }\n\n"
        "intro\n"
        "00:01.000 --> 00:04.000 line:90%\n"
        "<v.loud Alice Chen>Welcome to the Q&amp;A &lt;review&gt;.</v>\n\n"
        "00:04.200 --> 00:06.000\n"
        "<v Bob>Thanks, Alice.\nI have <b>two</b> updates.\n\n"
        # No voice span: the cue continues Bob's turn.
        "00:06.100 --> 00:08.000\n"
        "First, the index is <i>done</i>. <ruby>漢<rt>kan</rt></ruby>\n\n"
        # Same speaker after a long pause: a new paragraph with its own time.
        "1:05:20.000 --> 1:05:22.000\n"
        "<v Bob>Second, the &lrm;rollout.\n"
    )
    assert extract_text(vtt.encode(), "vtt") == (
        "[00:00:01] Alice Chen: Welcome to the Q&A <review>.\n\n"
        "[00:00:04] Bob: Thanks, Alice. I have two updates. "
        "First, the index is done. 漢\n\n"
        "[01:05:20] Bob: Second, the rollout."
    )


def test_srt_positioning_fonts_dialogue_dashes_and_loose_separators():
    srt = (
        "1\r\n"
        "00:00:01,000 --> 00:00:03,500\r\n"
        '{\\an8}<font color="#ffffff">Where were you</font>\r\n'
        "last night?\r\n"
        # A line of spaces instead of an empty line before the next number.
        "  \r\n"
        "2\r\n"
        "00:00:03,600 --> 00:00:05,000\r\n"
        "- At the lab.\r\n"
        "- Again?\r\n"
        "\r\n"
        "3\r\n"
        "00:00:05,100 --> 00:00:06,000\r\n"
        "(door slams)\r\n"
        "♪ ♪\r\n"
        "\r\n"
        "4\r\n"
        "00:00:06,100 --> 00:00:07,000\r\n"
        "42\r\n"
    )
    assert extract_text(srt.encode(), "srt") == (
        "[00:00:01] Where were you last night?\n- At the lab.\n- Again? 42"
    )


def test_long_monologue_gets_a_timestamp_every_paragraph(monkeypatch):
    monkeypatch.setattr(subtitles, "PARAGRAPH_MAX_CHARS", 40)
    cues = "".join(
        f"{i}\n00:00:{i:02d},000 --> 00:00:{i:02d},900\nSentence number {i}.\n\n"
        for i in range(1, 6)
    )
    assert extract_text(cues.encode(), "srt") == (
        "[00:00:01] Sentence number 1. Sentence number 2. Sentence number 3.\n\n"
        "[00:00:04] Sentence number 4. Sentence number 5."
    )


@pytest.mark.parametrize(
    "suffix, payload",
    [
        pytest.param("srt", "Just some prose, not captions.\n", id="no-timing"),
        pytest.param("vtt", "WEBVTT\n\nNOTE nothing here\n", id="header-only"),
        pytest.param(
            "vtt",
            "WEBVTT\n\n00:00.000 --> 00:02.000\n[Music]\n\n"
            "00:02.000 --> 00:03.000\n<c> </c>\n",
            id="sound-and-markup-only",
        ),
    ],
)
def test_file_without_spoken_cues_fails_the_parse(suffix, payload):
    with pytest.raises(LegacyExtractionError, match="no timed cue"):
        extract_text(payload.encode(), suffix)
