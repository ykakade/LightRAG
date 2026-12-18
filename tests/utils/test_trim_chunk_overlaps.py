"""Query-context trimming of the overlap that neighbouring chunks share.

Chunkers repeat ``CHUNK_OVERLAP_SIZE`` tokens between consecutive chunks. When a
query selects two neighbours, ``trim_chunk_overlaps`` drops the repeat from the
later-ranked one, so the LLM sees each passage once and the freed tokens can
hold another chunk.
"""

from __future__ import annotations

import random

import pytest

from lightrag.base import QueryParam
from lightrag.chunker.token_size import chunking_by_token_size
from lightrag.operate import _overlap_cache_key
from lightrag.utils import (
    TiktokenTokenizer,
    Tokenizer,
    TokenizerInterface,
    process_chunks_unified,
    trim_chunk_overlaps,
)

pytestmark = pytest.mark.offline

OVERLAP = "the shared overlap text that both neighbouring chunks carry verbatim"
assert len(OVERLAP) >= 32


def _chunk(chunk_id: str, content: str, doc: str | None = "doc-1", path="a.md"):
    row = {"chunk_id": chunk_id, "content": content, "file_path": path}
    if doc is not None:
        row["full_doc_id"] = doc
    return row


def _contents(chunks: list[dict]) -> list[str]:
    return [c["content"] for c in chunks]


# ---------------------------------------------------------------------------
# trim_chunk_overlaps
# ---------------------------------------------------------------------------


def test_later_chunk_loses_the_head_it_repeats():
    chunks = [
        _chunk("c1", f"First part. {OVERLAP}"),
        _chunk("c2", f"{OVERLAP} Second part."),
    ]
    trimmed, removed = trim_chunk_overlaps(chunks)
    assert _contents(trimmed) == [f"First part. {OVERLAP}", "Second part."]
    assert removed == len(OVERLAP) + 1  # the overlap and the space after it
    # The input is not modified; the changed chunk is a copy.
    assert chunks[1]["content"] == f"{OVERLAP} Second part."
    assert trimmed[0] is chunks[0]


def test_later_chunk_loses_the_tail_it_repeats():
    # The document's second chunk ranks first; its predecessor comes later.
    chunks = [
        _chunk("c2", f"{OVERLAP} Second part."),
        _chunk("c1", f"First part. {OVERLAP}"),
    ]
    trimmed, _ = trim_chunk_overlaps(chunks)
    assert _contents(trimmed) == [f"{OVERLAP} Second part.", "First part."]


def test_middle_chunk_loses_both_ends():
    left = "L" * 70
    right = "R" * 70
    chunks = [
        _chunk("c1", f"Start {left}"),
        _chunk("c3", f"{right} End"),
        _chunk("c2", f"{left} Middle {right}"),
    ]
    trimmed, _ = trim_chunk_overlaps(chunks)
    assert _contents(trimmed)[2] == "Middle"


def test_chunk_already_shown_in_full_is_dropped():
    chunks = [
        _chunk("c1", f"Intro. {OVERLAP} and more"),
        _chunk("c2", f"{OVERLAP} and more"),
    ]
    trimmed, removed = trim_chunk_overlaps(chunks)
    assert [c["chunk_id"] for c in trimmed] == ["c1"]
    assert removed == len(chunks[1]["content"])


@pytest.mark.parametrize(
    ("first", "second"),
    [
        (
            _chunk("c1", f"First part. {OVERLAP}", doc="doc-1"),
            _chunk("c2", f"{OVERLAP} Second part.", doc="doc-2"),
        ),
        # Without full_doc_id the file path decides, and it differs here.
        (
            _chunk("c1", f"First part. {OVERLAP}", doc=None, path="a.md"),
            _chunk("c2", f"{OVERLAP} Second part.", doc=None, path="b.md"),
        ),
        # unknown_source is shared by every document inserted without a path.
        (
            _chunk("c1", f"First part. {OVERLAP}", doc=None, path="unknown_source"),
            _chunk("c2", f"{OVERLAP} Second part.", doc=None, path="unknown_source"),
        ),
    ],
    ids=["other_doc", "other_path", "unknown_source"],
)
def test_chunks_from_other_documents_are_left_alone(first, second):
    trimmed, removed = trim_chunk_overlaps([first, second])
    assert removed == 0
    assert trimmed == [first, second]


def test_file_path_matches_when_doc_ids_are_missing():
    chunks = [
        _chunk("c1", f"First part. {OVERLAP}", doc=None),
        _chunk("c2", f"{OVERLAP} Second part.", doc=None),
    ]
    trimmed, _ = trim_chunk_overlaps(chunks)
    assert _contents(trimmed)[1] == "Second part."


def test_short_coincidental_overlap_is_kept():
    shared = "x" * 31
    chunks = [_chunk("c1", f"First {shared}"), _chunk("c2", f"{shared} second")]
    trimmed, removed = trim_chunk_overlaps(chunks)
    assert removed == 0
    assert trimmed == chunks


def test_text_in_the_middle_of_an_earlier_chunk_does_not_count():
    # The earlier chunk contains the later chunk's head, but not at its end:
    # that is repetition, not a chunk boundary, so nothing is trimmed.
    chunks = [
        _chunk("c1", f"{OVERLAP} continues elsewhere."),
        _chunk("c2", f"{OVERLAP} Second part."),
    ]
    trimmed, removed = trim_chunk_overlaps(chunks)
    assert removed == 0


def test_longest_overlap_wins():
    # "ab" repeated: several suffixes of c1 start c2; the longest must be used.
    unit = "abcd efgh " * 10
    chunks = [_chunk("c1", f"Head {unit}"), _chunk("c2", f"{unit}Tail")]
    trimmed, _ = trim_chunk_overlaps(chunks)
    assert _contents(trimmed)[1] == "Tail"


def test_non_text_content_is_passed_through():
    chunks = [_chunk("c1", f"First part. {OVERLAP}"), {"chunk_id": "c2"}]
    trimmed, removed = trim_chunk_overlaps(chunks)
    assert removed == 0
    assert trimmed == chunks


# ---------------------------------------------------------------------------
# Against the real fixed-token chunker
# ---------------------------------------------------------------------------

_EN = " ".join(
    f"Sentence {i} says that component {i % 11} depends on service {i * 7 % 13}."
    for i in range(500)
)
_ZH = "".join(
    f"第{i}条记录说明模块{i % 9}依赖服务{i * 7 % 13}，并且需要重新部署。"
    for i in range(500)
)


def _squash(text: str) -> str:
    return "".join(text.split())


@pytest.mark.parametrize("text", [_EN, _ZH], ids=["english", "chinese"])
@pytest.mark.parametrize("seed", range(5))
def test_selected_neighbours_cover_their_span_exactly_once(text, seed):
    """Trimmed neighbours, read in document order, rebuild the source span with
    no text lost and none repeated, whatever order the query ranked them in."""
    tokenizer = TiktokenTokenizer()
    stored = chunking_by_token_size(
        tokenizer, text, chunk_token_size=200, chunk_overlap_token_size=40
    )
    assert len(stored) > 10
    rng = random.Random(seed)
    start = rng.randrange(0, len(stored) - 6)
    span = list(range(start, start + 6))
    ranked = span[:]
    rng.shuffle(ranked)
    chunks = [_chunk(f"c{i}", stored[i]["content"], doc="doc-1") for i in ranked]

    trimmed, removed = trim_chunk_overlaps(chunks)

    assert removed > 0
    by_order = {int(c["chunk_id"][1:]): c["content"] for c in trimmed}
    rebuilt = "".join(by_order[i] for i in sorted(by_order))
    expected = stored[span[0]]["content"]
    for i in span[1:]:
        # Append what each chunk adds past its predecessor's overlap.
        prev, cur = stored[i - 1]["content"], stored[i]["content"]
        k = max(
            n for n in range(1, min(len(prev), len(cur)) + 1) if prev.endswith(cur[:n])
        )
        expected += cur[k:]
    assert _squash(rebuilt) == _squash(expected)
    assert _squash(rebuilt) in _squash(text)


def test_every_prefix_keeps_the_overlap_it_relies_on():
    """Token truncation keeps a prefix of the list; each trimmed chunk must
    still find its removed text in a chunk ranked before it."""
    tokenizer = TiktokenTokenizer()
    stored = chunking_by_token_size(
        tokenizer, _EN, chunk_token_size=200, chunk_overlap_token_size=40
    )
    ranked = [5, 3, 4, 6, 2]
    chunks = [_chunk(f"c{i}", stored[i]["content"]) for i in ranked]
    full, _ = trim_chunk_overlaps(chunks)
    for n in range(1, len(chunks) + 1):
        prefix, _ = trim_chunk_overlaps(chunks[:n])
        assert prefix == full[:n]


# ---------------------------------------------------------------------------
# process_chunks_unified
# ---------------------------------------------------------------------------


class _CharTokenizer(TokenizerInterface):
    def encode(self, content: str) -> list[int]:
        return [0] * len(content)

    def decode(self, tokens: list[int]) -> str:
        return "x" * len(tokens)


def _neighbours() -> list[dict]:
    body = "B" * 100
    return [
        _chunk("c1", f"{'A' * 100} {OVERLAP}"),
        _chunk("c2", f"{OVERLAP} {body} {OVERLAP.upper()}"),
        _chunk("c3", f"{OVERLAP.upper()} {'C' * 100}"),
    ]


async def _process(chunks, limit, trim):
    outcome: dict = {}
    result = await process_chunks_unified(
        query="",
        unique_chunks=chunks,
        query_param=QueryParam(enable_rerank=False, chunk_top_k=None),
        global_config={
            "tokenizer": Tokenizer("char", _CharTokenizer()),
            "trim_chunk_overlap": trim,
        },
        chunk_token_limit=limit,
        overlap_outcome=outcome,
    )
    return result, outcome


@pytest.mark.asyncio
async def test_trimming_lets_another_chunk_fit_the_budget():
    # Enough for all three chunks only once the overlaps are gone.
    limit = 600
    untrimmed, off = await _process(_neighbours(), limit, trim=False)
    trimmed, on = await _process(_neighbours(), limit, trim=True)

    assert [c["chunk_id"] for c in untrimmed] == ["c1", "c2"]
    assert off == {"trimmed_chars": 0}
    assert [c["chunk_id"] for c in trimmed] == ["c1", "c2", "c3"]
    assert on["trimmed_chars"] == 2 * (len(OVERLAP) + 1)
    # c2 loses the head c1 already shows; c3 loses the head c2 already shows.
    assert _contents(trimmed)[1:] == [f"{'B' * 100} {OVERLAP.upper()}", "C" * 100]
    assert [c["id"] for c in trimmed] == ["DC1", "DC2", "DC3"]


@pytest.mark.asyncio
async def test_trimming_defaults_on_when_config_omits_it():
    outcome: dict = {}
    result = await process_chunks_unified(
        query="",
        unique_chunks=_neighbours(),
        query_param=QueryParam(enable_rerank=False, chunk_top_k=None),
        global_config={"tokenizer": Tokenizer("char", _CharTokenizer())},
        chunk_token_limit=10_000,
        overlap_outcome=outcome,
    )
    assert len(result) == 3
    assert outcome["trimmed_chars"] > 0


def test_answer_cache_key_changes_only_when_text_was_trimmed():
    assert _overlap_cache_key(0, "context") == ()
    assert _overlap_cache_key(12, "context") == ("\n<chunk_overlap_trim>\n", "context")
