"""``trim_conversation_history``: the token budget for a query's chat history."""

from types import SimpleNamespace

import pytest

from lightrag.utils import atrim_conversation_history, trim_conversation_history

pytestmark = pytest.mark.offline

# One token per whitespace-separated word, so each budget below is readable.
_WORDS = SimpleNamespace(encode=str.split)


def _msg(role, words):
    return {"role": role, "content": " ".join(f"w{i}" for i in range(words))}


# user(5) assistant(4) user(3) assistant(2) user(1): 15 tokens in all.
_HISTORY = [
    _msg("user", 5),
    _msg("assistant", 4),
    _msg("user", 3),
    _msg("assistant", 2),
    _msg("user", 1),
]


@pytest.mark.parametrize(
    "budget, kept_from",
    [
        pytest.param(15, 0, id="fits-exactly"),
        pytest.param(14, 2, id="cut-lands-on-assistant-realigns-to-user"),
        pytest.param(6, 2, id="fits-from-a-user-message"),
        pytest.param(5, 4, id="cut-before-assistant-skips-it"),
        pytest.param(1, 4, id="newest-only"),
    ],
)
def test_keeps_the_newest_messages_that_fit_starting_at_a_user(budget, kept_from):
    kept, dropped = trim_conversation_history(_HISTORY, budget, _WORDS)

    assert kept == _HISTORY[kept_from:]
    assert dropped == kept_from
    # The same message objects, and the caller's list is left as it was.
    assert all(a is b for a, b in zip(kept, _HISTORY[kept_from:]))
    assert len(_HISTORY) == 5


@pytest.mark.parametrize("budget", [0, -3], ids=["zero", "negative"])
def test_a_non_positive_budget_sends_the_history_whole(budget):
    kept, dropped = trim_conversation_history(_HISTORY, budget, _WORDS)
    assert kept == _HISTORY
    assert dropped == 0


def test_a_history_that_fits_keeps_its_first_role():
    """Realigning to a user turn is for a cut history only."""
    history = [_msg("assistant", 2), _msg("user", 2)]
    assert trim_conversation_history(history, 10, _WORDS) == (history, 0)


def test_a_newest_message_over_the_budget_leaves_no_history():
    history = [_msg("user", 1), _msg("assistant", 1), _msg("user", 9)]
    assert trim_conversation_history(history, 8, _WORDS) == ([], 3)


def test_the_kept_history_has_no_gaps():
    """A small old message is not kept once a larger newer one did not fit."""
    history = [_msg("user", 1), _msg("assistant", 9), _msg("user", 2)]
    kept, dropped = trim_conversation_history(history, 4, _WORDS)
    assert kept == [history[2]]
    assert dropped == 2


def test_only_content_is_counted_and_non_text_content_is_stringified():
    history = [
        {"role": "user", "content": None, "name": "a very long name " * 50},
        {"role": "assistant", "content": 12345},
        {"role": "user", "content": "x y"},
    ]
    # None counts 0, 12345 counts 1, "x y" counts 2.
    assert trim_conversation_history(history, 3, _WORDS) == (history, 0)
    assert trim_conversation_history(history, 2, _WORDS) == ([history[2]], 2)


@pytest.mark.asyncio
async def test_async_variant_matches_the_sync_one():
    assert await atrim_conversation_history(
        _HISTORY, 5, _WORDS
    ) == trim_conversation_history(_HISTORY, 5, _WORDS)
    assert await atrim_conversation_history(None, 5, _WORDS) == ([], 0)
