# Structured answers

A query normally returns a Markdown answer with a References section. That is
right for a person reading a chat, and awkward for a program that needs fields:
it must parse prose, and nothing tells it when the model left a field out.

`response_schema` asks for the answer as **one JSON object that validates
against a JSON Schema** you supply. Retrieval does not change; only the answer
step does.

## Request

Python:

```python
from lightrag import QueryParam

result = await rag.aquery_llm(
    "Which suppliers were added in 2024, and in which country is each one?",
    param=QueryParam(
        mode="mix",
        response_schema={
            "type": "object",
            "properties": {
                "suppliers": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "name": {"type": "string"},
                            "country": {"type": ["string", "null"]},
                            "reference_ids": {
                                "type": "array",
                                "items": {"type": "string"},
                            },
                        },
                        "required": ["name", "country"],
                    },
                }
            },
            "required": ["suppliers"],
        },
    ),
)
answer = json.loads(result["llm_response"]["content"])
```

REST:

```json
POST /query
{
  "query": "Which suppliers were added in 2024, and in which country is each one?",
  "mode": "mix",
  "response_schema": {"type": "object", "properties": {"suppliers": {"type": "array"}}, "required": ["suppliers"]}
}
```

```json
{
  "response": "{\"suppliers\": [{\"name\": \"Acme\", \"country\": \"NL\"}]}",
  "structured": {"suppliers": [{"name": "Acme", "country": "NL"}]},
  "references": [{"reference_id": "1", "file_path": "suppliers-2024.xlsx"}],
  "llm_generated": true
}
```

`response` is the validated object serialized as JSON, so it can be parsed
safely. `structured` is that object, present only when the LLM wrote the answer:
the canned no-context reply and the `only_need_context` / `only_need_prompt`
output do not carry it (check `llm_generated`).

## How the answer is produced

1. **Prompt.** The schema, serialized with sorted keys, is appended to the
   user instructions (after `USER_PROMPT_PREFIX` and `user_prompt`) together
   with an instruction to return only that JSON object. The instruction
   overrides the template's Markdown and References-section rules; the
   grounding rules still apply to every value, and the model is told to use
   `null` or leave a field out rather than invent a value. `response_type` is
   replaced, because a schema already defines the shape. Custom templates work
   unchanged: the schema travels in the `{user_prompt}` slot.
2. **Provider JSON mode.** The answer call passes
   `response_format={"type": "json_object"}`. If the provider rejects the field
   (some OpenAI-compatible servers accept only `json_schema` or `text`), the
   call is repeated once without it, the same rule keyword extraction follows.
   Reasoning output is not requested (`enable_cot=False`).
3. **Validation.** A `<think>` block and a surrounding code fence are removed,
   then the reply is parsed and validated with `jsonschema` against the draft
   the schema declares in `$schema` (Draft 2020-12 when absent).
4. **One repair turn.** An invalid reply is sent back once, with the
   validation error (for example `schema violation at /suppliers/0: 'country'
   is a required property`), and the model is asked for a corrected object.
5. **Failure.** If the repaired reply is still invalid, the query raises
   `StructuredAnswerError`; the server answers HTTP 502 with the validation
   error. An invalid answer is never returned as valid.

## Rules

- The schema root must be `"type": "object"`; an invalid schema is refused
  before retrieval (HTTP 422 on the server, `ValueError` from `aquery_llm`).
- The serialized schema is limited to 20,000 characters. It is sent with every
  answer prompt and counts against `max_total_tokens`, so a large schema leaves
  less room for retrieved context.
- The answer is never streamed. `/query/stream` sends it as one complete
  `response` line; references and progress lines are unchanged.
- Works in every mode. In `bypass` the instructions go into the system prompt.
- **Cache.** The schema is part of the answer-cache key (through the composed
  instructions), so equal schemas share entries regardless of key order, and a
  request without a schema never receives a JSON answer. Only validated answers
  are cached.
- **Citations.** The References section is suppressed. To keep citations, add a
  field for them to the schema (as `reference_ids` above); the context lists
  each chunk's `reference_id`, and `references` in the response maps them to
  files.
- `/query/data` returns no answer. A schema sent to it still counts against
  `max_total_tokens`, so it retrieves the same context `/query` would.

## Limits

- JSON mode guarantees JSON, not the schema. The model is shown the schema and
  validated against it; providers' native schema enforcement
  (`json_schema` / `strict`) is not used, because its supported subset of JSON
  Schema differs by provider.
- Validation proves shape, not truth: a value that follows the schema can still
  be wrong. The grounding instructions are the same as for a Markdown answer.
