# Token usage after ingestion

To see which part of processing a document consumed the most tokens, read
`documents[].metadata.token_usage` from `GET /documents/track_status/{track_id}`.
In Python, read the same record from document status after processing.

```python
row = await rag.doc_status.get_by_id(doc_id)
usage = (row.get("metadata") or {}).get("token_usage")
if usage is not None:
    for stage, counts in usage.items():
        print(stage, counts["total_tokens"], counts["unreported_calls"])
```

The record covers one processing attempt. It is written when extraction or
merge fails or the document reaches processed status. A retry starts fresh.
An absent record means usage is unavailable, for example on older documents
or when parsing failed before processing began. Save previous attempts
separately if you need a historical total.

| Stage | What contributes |
| --- | --- |
| `extraction` | Initial entity and relationship extraction for each chunk |
| `gleaning` | Follow-up extraction, including the conversation history sent to the model |
| `merge_summary` | Entity and relationship summaries, including every map and reduce call |
| `embedding` | Embedding batches during processing, including chunk, entity and relationship vectors |

**Embedding attribution follows the calling attempt.** Vector stores can
defer embedding until a shared flush. A batch can contain vectors from
several documents, and a document can have its vectors embedded by another
document's flush. The provider supplies one count for the batch.
`embedding.attribution` is `calling_attempt` to make this explicit. Sum the
reports across all attempts in the drain for aggregate usage. A single
document's embedding count cannot establish its individual cost.

Each stage uses the existing `TokenTracker` fields. `call_count` counts usage
reports. `prompt_tokens` and `completion_tokens` are input and output tokens.
`total_tokens` uses the provider total when supplied and otherwise sums the
components. Optional `cached_prompt_tokens` and `cache_creation_tokens` are
already included in prompt tokens. A LightRAG response cache hit contributes
nothing. A provider prompt cache hit still contributes the reported usage.

**Check `unreported_calls` before comparing costs.** It counts invocations
that yielded no usable report, including unsupported bindings. Zero reports
and zero unreported calls mean the stage made no instrumented calls.
A single invocation can perform multiple requests. Missing usage on internal
retries or individual subrequests can go undetected if another request reports
usage. Providers can also omit individual fields. Failed attempts capture
only reports received by the time the status is written.

## Apply your own rates

For a flat rate per million tokens, supply the rates for the model used by
each stage. This example assumes a single model per stage and no cache
discounts, minimum charges or tiered pricing.

```python
def stage_cost(counts, input_rate, output_rate):
    if counts["unreported_calls"]:
        return None
    return (
        counts["prompt_tokens"] * input_rate
        + counts["completion_tokens"] * output_rate
    ) / 1_000_000
```

For a provider with separate cache rates, subtract cache reads and writes
from regular input tokens before pricing those categories separately.
Reconcile with the provider for billing. Parsing, multimodal analysis before
processing, queries and maintenance operations are outside this record.

## Provider integration

OpenAI Chat and Responses, Anthropic, Bedrock, Gemini, Ollama and Zhipu
completion bindings forward their existing tracker reports automatically.
Custom completion bindings can call
`lightrag.ingestion_usage.ingestion_tracker(token_tracker)` and send their
normalized counts to the returned tracker's `add_usage` method when present.
Do this once at the binding that consumes the provider response. A wrapper
that delegates to an instrumented binding can leave accounting to that binding.

Embedding bindings use `lightrag.embedding_usage.report_embedding_usage` with
the provider's input count for the batch. Collection is independent of the
embedding limit monitor's sampling schedule. Existing caller-supplied
trackers continue to receive their own usage.
