"""Pure helpers of ``lightrag.structured_answer``.

The end-to-end path (prompt, provider call, repair turn, HTTP status) is pinned
in ``tests/api/routes/test_query_structured_answer.py``; this file pins the
parsing and composition rules those tests do not enumerate.
"""

import pytest

from lightrag.structured_answer import (
    MAX_RESPONSE_SCHEMA_CHARS,
    STRUCTURED_RESPONSE_TYPE,
    apply_response_schema,
    canonical_schema_text,
    parse_structured_answer,
    validate_response_schema,
)
from lightrag.utils import resolve_user_prompt

pytestmark = pytest.mark.offline

SCHEMA = {
    "type": "object",
    "properties": {"items": {"type": "array", "items": {"type": "integer"}}},
    "required": ["items"],
}


@pytest.mark.parametrize(
    "reply,expected,error",
    [
        ('{"items": [1, 2]}', {"items": [1, 2]}, None),
        ('~~~\n{"items": []}\n~~~', {"items": []}, None),
        ("", None, "the reply is empty"),
        ("<think>only thinking</think>", None, "the reply is empty"),
        ('{"items": [1, 2', None, "not valid JSON"),
        ('"items"', None, "JSON str, not an object"),
        ('{"items": [1, "two"]}', None, "schema violation at /items/1"),
        ("{}", None, "'items' is a required property"),
    ],
    ids=[
        "plain",
        "tilde-fence",
        "empty",
        "reasoning-only",
        "truncated",
        "string",
        "nested-path",
        "missing-required",
    ],
)
def test_parse_structured_answer(reply, expected, error):
    value, message = parse_structured_answer(reply, SCHEMA)

    assert value == expected
    if error is None:
        assert message is None
    else:
        assert error in message


def test_schema_over_the_size_limit_is_refused():
    schema = {"type": "object", "description": "x" * MAX_RESPONSE_SCHEMA_CHARS}

    with pytest.raises(ValueError, match="character limit"):
        validate_response_schema(schema)


def test_schema_is_appended_after_the_composed_user_instructions():
    base = resolve_user_prompt("Answer in French.", "Operator rules. ")

    unchanged = apply_response_schema(base, "Bullet Points", None)
    prompt, response_type = apply_response_schema(base, "Bullet Points", SCHEMA)

    assert unchanged == (base, "Bullet Points")
    assert response_type == STRUCTURED_RESPONSE_TYPE
    assert prompt.text.startswith("Operator rules. Answer in French.\n\n")
    assert prompt.text.endswith(canonical_schema_text(SCHEMA))
    assert prompt.slot == f"\n\n{prompt.text}"
    # Key order does not change the text, so equal schemas share cache entries.
    reordered = dict(reversed(list(SCHEMA.items())))
    assert apply_response_schema(base, "x", reordered)[0] == prompt
