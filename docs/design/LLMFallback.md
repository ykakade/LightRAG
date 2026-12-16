# LLM Fallback

`lightrag/llm/fallback.py::with_llm_fallback` chains LLM model functions. The API server builds the same chain from `LLM_FALLBACK_*` and `{ROLE}_LLM_FALLBACK_*`. User documentation: [ProgramingWithCore.md](../ProgramingWithCore.md#llm-fallback) and [RoleSpecificLLMConfiguration.md](../RoleSpecificLLMConfiguration.md#fallback-models). This page records the decisions behind it.

## Where the chain sits

The chain is a **raw model function**. It sits below the role layer (`_RoleLLMMixin._wrap_llm_role_func`), not above it:

```
role queue (priority_limit_async_func_call, max_async, 2 × timeout)
  └─ call_with_role_timeout (sets the role timeout ContextVar)
       └─ with_llm_fallback
            ├─ primary   (binding retries inside)
            └─ fallback  (binding retries inside)
```

So the role queue, the role timeout, `apply_llm_timeout`, the LLM response cache (`use_llm_func_with_cache`) and token tracking do not change. Every candidate gets the role's timeout as its client timeout.

Rejected: one queue per candidate, with the chain above the queues. It would give each candidate its own execution limit, but it needs a second set of queues per role, a second `max_async` and timeout per role, more `/health` queue entries, and changes to the role rebuild and retire flow. The cost is not justified by the one case it improves (see the next section).

## Timeout budget (accepted limit)

The role queue limits one call to `2 × timeout` (`max_execution_timeout` in `priority_limit_async_func_call`), and that limit covers the whole chain.

- Most failures that a fallback is for come back fast: connection refused, DNS errors, 5xx responses, 401/403/404, a permanent 429 (`insufficient_quota`, `budget_exceeded`). The fallback then has almost the whole limit.
- A primary that uses its whole client timeout leaves the fallback the rest of the limit, about one timeout. A primary whose binding retries a timeout several times can use the whole limit; the queue then raises its own timeout error and the fallback does not get its turn.

The second case is accepted. To get a fallback for a slow provider, set the role's timeout lower than the provider's retry schedule would use. Operators can see it: the queue logs the worker timeout, and the chain logs nothing for a fallback that did not start.

## What falls back

By default every `Exception` except `PipelineCancelledException` (a user cancellation must stop the work, not move it to another provider). `asyncio.CancelledError` is a `BaseException`, so it is never caught.

The default does not separate transient from permanent errors. Several "permanent" errors are exactly the ones a fallback fixes: an expired API key, a removed model, a used-up quota, a context window that is too small for the prompt. A content-moderation refusal (`ContentPolicyViolationError`) also falls back by default: the operator configured a second provider for this role, and that provider gets to decide. Callers that want a narrower rule pass `should_fallback=`.

## Which error is raised

When every candidate fails, the **last** error is raised unchanged, with the earlier failures added as exception notes (`BaseException.add_note`).

Callers classify LLM errors by type: the pipeline handles `ContentPolicyViolationError`, the flush retry checks for transient errors, the query routes map errors to HTTP status codes. An `ExceptionGroup` would hide the type from every `except` clause. The last error is the one the last provider gave, and the notes keep why the earlier ones failed for the log.

When `should_fallback` returns `False`, that error is raised at once, also unchanged.

## Streaming

A candidate that returns an async iterator is checked by pulling its first chunk inside the chain. A stream that fails before that chunk falls back to the next candidate. After the first chunk, a failure is raised: the caller already holds part of the answer, and starting a second answer from another model would mix two answers in one response.

## Cache

The LLM response cache key does not include the model, so an answer from the fallback is cached like an answer from the primary. This is the same as any other model change today. For extraction it is the right result: a rebuild after a document deletion reuses the cached extraction and does not call an LLM again.

## `cache_system_prompt`

The role layer passes `{ROLE}_LLM_CACHE_SYSTEM_PROMPT` only to a function that declares `cache_system_prompt`. The chain declares the parameter when any candidate does, and passes it on only to the candidates that declare it. So an Anthropic or Bedrock candidate still gets the prompt-cache breakpoint, and an OpenAI candidate never gets an unknown keyword that its SDK would reject.

## Server credentials

A fallback carries its own resolved API key and never inherits the role's key or the base key when it uses another binding. Inheriting would send one provider's key to another provider's host. The server marks the fallback's settings with `exact_api_key` so that `resolve_role_llm_settings` takes the key as given. A fallback on the base binding without its own key takes `LLM_BINDING_API_KEY`, because it is the same provider.

The `vlm` role does not inherit `LLM_FALLBACK_*`: a text-only fallback would fail on every image, so the VLM fallback is configured only through `VLM_LLM_FALLBACK_*`.

## Out of scope

- Embedding fallback. A second embedding model writes vectors in another space, which corrupts the vector store (see [VectorSpaceProvenance.md](VectorSpaceProvenance.md)).
- Load balancing and health-based routing. The chain always tries the primary first, so it adds no state to share between workers.
