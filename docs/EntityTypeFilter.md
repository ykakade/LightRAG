# Restricting graph retrieval to entity types (`entity_types`)

`QueryParam.entity_types` limits the knowledge-graph part of a query to entities
of the listed types. Use it when the question is about one kind of thing and
the graph holds many: "which people worked on the merger?" should not fill
its entity budget with the companies and places near the word "merger".

```python
from lightrag import QueryParam

result = await rag.aquery_data(
    "Who worked on the Acme merger?",
    QueryParam(mode="hybrid", entity_types=["person"]),
)
```

The same field is on `/query`, `/query/stream` and `/query/data`:

```json
{
  "query": "Who worked on the Acme merger?",
  "mode": "hybrid",
  "entity_types": ["person"]
}
```

and on the client tools:

```bash
lightrag query "Who worked on the Acme merger?" --mode hybrid --entity-type person
lightrag retrieve "Acme merger" --entity-type person --entity-type organization
```

The `lightrag_query` and `lightrag_retrieve` MCP tools take an `entity_types`
list.

## What is kept

- **Local retrieval** (`local`, `hybrid`, `mix`) ranks only entities of a
  listed type, in vector-similarity order, and takes their relations. Every
  such relation touches at least one entity of a listed type.
- **Global retrieval** (`global`, `hybrid`, `mix`) keeps only relations with at
  least one endpoint of a listed type, in vector-similarity order, and returns
  only the endpoints of a listed type. A relation from a person to a company
  survives a `["person"]` filter; the company does not appear as an entity.
- **Chunks** the graph contributes come from the kept entities and relations,
  so they follow the filter too.
- **Vector chunks** that `mix` adds from the chunk store are not typed and are
  not filtered.

Every entity in the returned context has a listed type, and every relation
touches one.

## Matching

Types are compared after removing whitespace and folding case, on both sides.
Extraction stores types that way already (`"Natural Object"` becomes
`naturalobject`); types written through the graph-editing API or a custom KG
keep what the caller sent, such as `Person`. A filter of `["Person"]` or
`["natural object"]` matches either form. Types you do not know can be read
from the WebUI graph legend or from `/query/data` results.

## `top_k` and over-fetching

The vector stores do not hold the entity type, so the filter runs after the
vector search. When the filter is set, the entity and relation searches fetch
four times `top_k` candidates (`ENTITY_TYPE_FILTER_OVERSAMPLE` in
`lightrag/operate.py`) and keep the first `top_k` that pass. The cosine
threshold still applies, so no weaker match is admitted than without the
filter. When the listed types are rare among the nearest candidates, fewer
than `top_k` records come back; a type nobody has returns no graph evidence,
and `mix` then answers from its vector chunks alone.

The filter adds no graph round trips. Local retrieval reads the same node
batch an unfiltered query reads, over more candidates. Global retrieval reads
endpoint types with the one `get_nodes_batch` it already makes for its
entities, now over every candidate's endpoints, and reuses that result.

## Refusals

The query is refused before any retrieval (`QueryEntityTypeError`, a
`ValueError`; HTTP **422** from the API) when:

- the mode is `naive` or `bypass`: neither reads the graph, and ignoring the
  filter would return evidence of every type to a caller who asked for some;
- `entity_types` is not a list of strings, or holds no non-blank type;
- it lists more than 64 types, or a type longer than 128 characters.

## Caching

The folded, sorted types are part of the answer cache key when the filter is
set, so a filtered answer is never served for an unfiltered question or the
other way round, and `["Person", "org"]` shares entries with `["ORG", "person"]`.
Requests without the filter keep their existing keys.

## With `doc_ids`

The two filters combine: `doc_ids` first narrows the graph to what the
selected documents' chunks name, and `entity_types` then keeps the listed
types within it. The over-fetch applies to the ranking inside the selection.
