"""Schema-constrained query answers (``QueryParam.response_schema``).

A caller that wants to consume an answer programmatically passes a JSON Schema
with the query. The answer prompt then asks for one JSON object that validates
against it, the provider is asked for JSON mode, and the reply is parsed and
validated here. A reply that does not validate gets ONE repair turn that names
the validation error; if the repaired reply still fails,
:class:`StructuredAnswerError` is raised, so an invalid answer is never
returned, and never cached, as if it were valid.

Everything here is pure (no LLM calls, no storage): ``operate.py`` and
``lightrag.py`` own the call sites. The schema text is appended to the composed
user instructions, so the token budget, the answer-cache key and the
``only_need_prompt`` preview all see exactly what is sent.
"""

from __future__ import annotations

import json
from typing import Any

from jsonschema import exceptions as jsonschema_exceptions
from jsonschema.validators import validator_for

from lightrag.exceptions import StructuredAnswerError
from lightrag.utils import (
    EffectiveUserPrompt,
    remove_think_tags,
    strip_markdown_code_fence,
)

MAX_RESPONSE_SCHEMA_CHARS = 20_000
"""Upper bound on the serialized schema. It is sent with every answer prompt and
counts against ``max_total_tokens``, so a schema this large already leaves
little room for retrieved context."""

STRUCTURED_RESPONSE_TYPE = (
    "a single JSON object that follows the JSON Schema in Additional Instructions"
)
"""Rendered into the ``{response_type}`` slot when a schema is set, replacing
the caller's ``response_type`` (a prose-shape hint that a schema supersedes)."""

_MAX_ERROR_CHARS = 500

_REPAIR_PROMPT = (
    "Your previous reply is not valid: {error}\n"
    "Reply again with only the corrected JSON object. It must validate against "
    "the JSON Schema in the instructions. No Markdown, no code fence, no text "
    "before or after the JSON."
)


def canonical_schema_text(schema: dict[str, Any]) -> str:
    """Deterministic serialization: equal schemas share prompts and cache keys."""
    return json.dumps(schema, ensure_ascii=False, sort_keys=True)


def validate_response_schema(schema: Any) -> dict[str, Any]:
    """Check that ``schema`` is a usable answer schema and return it.

    The root must describe an object (``"type": "object"``): provider JSON
    mode returns an object, and a named-field object is what a caller can
    consume. The schema itself must be valid for the draft it declares
    (``$schema``; Draft 2020-12 when absent).

    Raises:
        ValueError: the schema is not a dict, is too large, does not describe
            an object, or is not a valid JSON Schema.
    """
    if not isinstance(schema, dict):
        raise ValueError("response_schema must be a JSON object (a JSON Schema)")
    try:
        text = canonical_schema_text(schema)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"response_schema is not JSON-serializable: {exc}") from exc
    if len(text) > MAX_RESPONSE_SCHEMA_CHARS:
        raise ValueError(
            f"response_schema is {len(text)} characters when serialized, over "
            f"the {MAX_RESPONSE_SCHEMA_CHARS} character limit"
        )
    if schema.get("type") != "object":
        raise ValueError('response_schema must have "type": "object" at its root')
    validator_cls = validator_for(schema)
    try:
        validator_cls.check_schema(schema)
    except jsonschema_exceptions.SchemaError as exc:
        raise ValueError(
            f"response_schema is not a valid JSON Schema: {_short(exc.message)}"
        ) from exc
    return schema


def schema_instructions(schema: dict[str, Any]) -> str:
    """The instruction block appended to the user instructions for ``schema``."""
    return (
        "Answer format override: reply with ONLY one JSON object that validates "
        "against the JSON Schema below. This replaces the Markdown, References "
        "section and citation format rules above: write no Markdown, no code "
        "fence, and no text before or after the JSON object. The grounding "
        "rules still apply to every value. When the Context does not support a "
        "value, use null or leave the field out where the schema allows it; "
        "never invent one.\n"
        "JSON Schema:\n" + canonical_schema_text(schema)
    )


def apply_response_schema(
    user_prompt: EffectiveUserPrompt,
    response_type: str,
    schema: dict[str, Any] | None,
) -> tuple[EffectiveUserPrompt, str]:
    """Add the schema instructions to the composed user instructions.

    Returns the inputs unchanged when ``schema`` is None, so a query without a
    schema renders, budgets and keys its cache exactly as before.
    """
    if schema is None:
        return user_prompt, response_type
    block = schema_instructions(schema)
    text = f"{user_prompt.text}\n\n{block}" if user_prompt.text else block
    return (
        EffectiveUserPrompt(text=text, slot=f"\n\n{text}"),
        STRUCTURED_RESPONSE_TYPE,
    )


def bypass_system_prompt(system_prompt: str | None, schema: dict[str, Any]) -> str:
    """System prompt for a ``bypass`` query that asks for ``schema``."""
    block = schema_instructions(schema)
    return f"{system_prompt}\n\n{block}" if system_prompt else block


def parse_structured_answer(
    text: str, schema: dict[str, Any]
) -> tuple[dict[str, Any] | None, str | None]:
    """Parse and validate one model reply.

    Tolerates what providers add around JSON despite instructions: a
    ``<think>`` block and a surrounding code fence. Returns ``(object, None)``
    on success and ``(None, error)`` otherwise, where ``error`` is a short
    description fit to show the model in a repair turn.
    """
    candidate = strip_markdown_code_fence(remove_think_tags(str(text)).strip()).strip()
    if not candidate:
        return None, "the reply is empty"
    try:
        value = json.loads(candidate)
    except json.JSONDecodeError as exc:
        return None, f"the reply is not valid JSON ({exc.msg} at character {exc.pos})"
    if not isinstance(value, dict):
        return None, f"the reply is a JSON {type(value).__name__}, not an object"
    validator = validator_for(schema)(schema)
    error = jsonschema_exceptions.best_match(validator.iter_errors(value))
    if error is not None:
        location = "/".join(str(part) for part in error.absolute_path)
        where = f" at /{location}" if location else ""
        return None, f"schema violation{where}: {_short(error.message)}"
    return value, None


def serialize_structured_answer(value: dict[str, Any]) -> str:
    """The answer text returned (and cached) for a validated object."""
    return json.dumps(value, ensure_ascii=False)


def repair_prompt(error: str) -> str:
    return _REPAIR_PROMPT.format(error=error)


def raise_invalid(error: str, attempts: int) -> None:
    raise StructuredAnswerError(
        f"the model's answer did not match response_schema after {attempts} "
        f"attempt(s): {error}"
    )


def _short(message: str) -> str:
    message = " ".join(str(message).split())
    if len(message) <= _MAX_ERROR_CHARS:
        return message
    return message[: _MAX_ERROR_CHARS - 3] + "..."
