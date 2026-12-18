"""Shared validation for query text entering the server and the core API."""

from __future__ import annotations


MIN_RAG_QUERY_WEIGHT = 3

# East Asian characters count as two English-equivalent ones: a two-character
# CJK word carries about as much retrieval signal as a three-letter English one.
#
# WHOLE UNICODE BLOCKS, deliberately — never per assigned character, and never a
# boundary drawn inside a block. That choice is the point, not a shortcut:
#
#   * It cannot rot. U+20000-U+3FFFD is the whole of planes 2 and 3, which
#     Unicode allocates to CJK ideographs, so every extension from B through J
#     and every future one is covered. A table enumerated per assigned character
#     needs an edit — in two languages — on every Unicode release, and silently
#     under-counts real characters until someone makes it.
#   * The precision it gives up is worth nothing here. Punctuation, fillers and
#     unassigned code points inside these ranges weigh 2, so two of them clear a
#     minimum they should not. The cost of that is one retrieval that finds
#     nothing. Nobody types "・・" meaning to ask something, and a
#     three-character floor is a coarse heuristic for "did the user actually ask
#     anything", not a correctness boundary.
#
# The blocks are the ones that write CHINESE, JAPANESE and KOREAN, which is what
# the minimum's contract says here, in both API guides and in all eleven locale
# strings. Scripts that are East Asian and wide but write other languages —
# Tangut, Khitan, Yi — are out. They were briefly in, from reading "East Asian
# wide" off a width table instead of the contract, and the only thing that came
# of it was a report that Tangut was covered inconsistently. Widening to every
# wide block would have answered that report by growing the table and invited
# the next one; matching the contract answers it by shrinking.
#
# Ranges therefore end on BLOCK boundaries. Ending one early is a real bug and
# has happened: carrying U+115F over from an older per-character table cut
# Hangul Jamo in half, so Korean medial and final jamo weighed 1.
#
# Keep these ranges in sync with ``lightrag_webui/src/utils/queryValidation.ts``;
# ``test_the_frontend_range_table_matches_this_one`` enforces it.
_WIDE_CODEPOINT_RANGES = (
    (0x1100, 0x11FF),  # Hangul Jamo
    (0x2E80, 0x33FF),  # CJK Radicals, Kangxi, Symbols, Kana, Bopomofo, Hangul
    (0x3400, 0x4DBF),  # CJK Unified Ideographs Extension A
    (0x4E00, 0x9FFF),  # CJK Unified Ideographs
    (0xA960, 0xA97F),  # Hangul Jamo Extended-A
    (0xAC00, 0xD7FF),  # Hangul Syllables and Hangul Jamo Extended-B
    (0xF900, 0xFAFF),  # CJK Compatibility Ideographs
    (0xFE30, 0xFE4F),  # CJK Compatibility Forms
    (0xFF00, 0xFFEE),  # Halfwidth and Fullwidth Forms
    (0x16FE0, 0x16FFF),  # Ideographic Symbols and Punctuation
    (0x1AFF0, 0x1B2FF),  # Kana Extended-B/Supplement/Extended-A, Small Kana, Nushu
    (0x20000, 0x3FFFD),  # Planes 2 and 3 — every CJK extension, present and future
)


_TOO_SHORT_MESSAGE = (
    "RAG query is too short. Enter at least 3 English characters or an "
    "equivalent combination where each Chinese, Japanese or Korean character "
    "counts as 2."
)


class QueryValidationError(ValueError):
    """Base class for rejections of a user-supplied query: its text or its
    retrieval parameters."""


class EmptyQueryError(QueryValidationError):
    """Raised when query text is empty or only whitespace.

    This applies to every path, ``bypass`` and ``/api/generate`` included: an
    empty prompt has no meaning to send to an LLM, and forwarding it only buys
    a provider-side error or a hallucinated answer to nothing.
    """


class RAGQueryTooShortError(QueryValidationError):
    """Raised when query text is too short for meaningful RAG retrieval."""


class QueryTopKError(QueryValidationError):
    """Raised when ``top_k`` or ``chunk_top_k`` asks for fewer than one item."""


def validate_query_top_k(top_k: int, chunk_top_k: int | None) -> None:
    """Reject a retrieval size below 1 before any storage is queried.

    A non-positive size selects nothing meaningful, and the vector backends
    disagree on it (an error, an empty result, or every stored row), so it is
    refused here rather than left to the backend. ``chunk_top_k`` may be
    ``None``, which means "use ``top_k``".
    """

    if top_k is None or top_k < 1:
        raise QueryTopKError(f"top_k must be a positive integer (got {top_k!r}).")
    if chunk_top_k is not None and chunk_top_k < 1:
        raise QueryTopKError(
            f"chunk_top_k must be a positive integer or None (got {chunk_top_k!r})."
        )


def _is_wide_character(character: str) -> bool:
    codepoint = ord(character)
    return any(start <= codepoint <= end for start, end in _WIDE_CODEPOINT_RANGES)


def rag_query_weight(query: str) -> int:
    """Return English-equivalent query length after trimming outer whitespace.

    Each East Asian character counts as two; every other Unicode code point
    counts as one. Internal whitespace remains part of the query, matching the
    previous character-length contract.

    Prefer :func:`meets_min_rag_query_weight` when only the comparison against
    :data:`MIN_RAG_QUERY_WEIGHT` matters: this function walks the whole string,
    which is up to 64 KiB of synchronous work on the event loop.
    """

    return sum(2 if _is_wide_character(char) else 1 for char in query.strip())


def meets_min_rag_query_weight(query: str) -> bool:
    """Return whether ``query`` reaches :data:`MIN_RAG_QUERY_WEIGHT`.

    Short-circuits as soon as the threshold is reached, so a 64 KiB query costs
    two iterations rather than 65,536. The full :func:`rag_query_weight` walk
    added ~69 ms of event-loop-blocking CPU to every max-size RAG request.
    """

    weight = 0
    for character in query.strip():
        weight += 2 if _is_wide_character(character) else 1
        if weight >= MIN_RAG_QUERY_WEIGHT:
            return True
    return False


def validate_query_not_empty(query: str) -> str:
    """Normalize query text and reject it when nothing but whitespace remains.

    Applies to every mode, including ``bypass`` and ``/api/generate``, which are
    exempt from the RAG minimum but not from having to say something.
    """

    normalized = query.strip()
    if not normalized:
        raise EmptyQueryError("Query must not be empty.")
    return normalized


def validate_rag_query(query: str) -> str:
    """Normalize and validate query text used by RAG retrieval modes."""

    normalized = validate_query_not_empty(query)
    if not meets_min_rag_query_weight(normalized):
        raise RAGQueryTooShortError(_TOO_SHORT_MESSAGE)
    return normalized


# Limits on ``QueryParam.entity_types``. Entity types are short labels such as
# "person" or "organization"; the caps only stop a request from shipping an
# unbounded list into every retrieval branch.
MAX_QUERY_ENTITY_TYPES = 64
MAX_QUERY_ENTITY_TYPE_CHARS = 128

# Modes whose retrieval reads the knowledge graph, so an entity type means
# something there. ``naive`` searches chunks only and ``bypass`` searches
# nothing.
ENTITY_TYPE_FILTER_MODES = frozenset({"local", "global", "hybrid", "mix"})


def fold_entity_type(value: object) -> str:
    """The form entity types are compared in: whitespace removed, case-folded.

    Extraction stores types the same way (``"Natural Object"`` becomes
    ``"naturalobject"``), while types written through the graph-editing API or
    a custom KG keep what the caller sent. Folding both sides lets a filter of
    ``"Natural Object"`` match either. A missing or non-string stored type
    folds to ``""``, which no filter value can equal.
    """

    if not isinstance(value, str):
        return ""
    return "".join(value.split()).casefold()


class QueryEntityTypeError(QueryValidationError):
    """Raised when ``entity_types`` is malformed or used with a mode that does
    not read the knowledge graph."""


def normalize_query_entity_types(
    entity_types: object, mode: str | None = None
) -> tuple[str, ...] | None:
    """Return ``entity_types`` folded (:func:`fold_entity_type`), deduplicated
    and sorted.

    ``None`` means no filter. Matching against stored ``entity_type`` values
    ignores case and whitespace, so ``["Person", "PERSON"]`` collapses to
    ``("person",)``.
    A sorted tuple gives a stable answer-cache key whatever order the caller
    listed the types in.

    With ``mode`` given, a mode outside :data:`ENTITY_TYPE_FILTER_MODES` is
    refused: silently ignoring the filter there would return evidence of every
    type to a caller who asked for some.
    """

    if entity_types is None:
        return None
    if isinstance(entity_types, str) or not isinstance(
        entity_types, (list, tuple, set, frozenset)
    ):
        raise QueryEntityTypeError("entity_types must be a list of entity types")
    if mode is not None and mode not in ENTITY_TYPE_FILTER_MODES:
        raise QueryEntityTypeError(
            f"entity_types needs a mode that reads the knowledge graph "
            f"(local, global, hybrid or mix), not {mode!r}"
        )
    normalized: set[str] = set()
    for value in entity_types:
        if not isinstance(value, str):
            raise QueryEntityTypeError("each entity type must be a string")
        if len(value) > MAX_QUERY_ENTITY_TYPE_CHARS:
            raise QueryEntityTypeError(
                f"each entity type must be at most "
                f"{MAX_QUERY_ENTITY_TYPE_CHARS} characters"
            )
        folded = fold_entity_type(value)
        if folded:
            normalized.add(folded)
    if not normalized:
        raise QueryEntityTypeError(
            "entity_types is empty; omit it to retrieve entities of every type"
        )
    if len(normalized) > MAX_QUERY_ENTITY_TYPES:
        raise QueryEntityTypeError(
            f"entity_types may list at most {MAX_QUERY_ENTITY_TYPES} types"
        )
    return tuple(sorted(normalized))
