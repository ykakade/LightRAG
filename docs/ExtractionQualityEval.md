# Extraction Quality Evaluation

`lightrag.evaluation.extraction_quality` scores the knowledge graph LightRAG
extracted against a **gold set**: the entities and relations a careful reader
lists for the same documents. It reports precision, recall and F1 for entities
and relations, entity-type accuracy, and the nodes that split one real entity
into several.

The RAGAS evaluation (`eval_rag_quality.py`) measures answers. This tool
measures the graph those answers are built from, so you can see whether a
change to the chunker, the extraction prompt, the entity types, the gleaning
setting or the LLM made extraction better or worse, before you spend on query
evaluation.

It reads files only. It never calls an LLM, an embedding service, the API
server or a storage backend, so it runs in CI.

## Workflow

1. Index the documents into a workspace as usual.
2. Export the graph: `lightrag-export-graph --workspace demo --output run1`
   (the default `jsonl` format, see `lightrag/tools/README_EXPORT_GRAPH.md`).
3. Write a gold file for some or all of the documents (below).
4. Score it:

```bash
python -m lightrag.evaluation.extraction_quality gold.json run1/graph.jsonl
```

To compare runs, index the same documents again with the setting you are
testing (another workspace), export it, and pass both graphs. The first is the
baseline; the summary adds each later run's per-metric delta against it:

```bash
python -m lightrag.evaluation.extraction_quality gold.json \
    baseline=run1/graph.jsonl paragraph-chunker=run2/graph.jsonl
```

A graph given without `LABEL=` is named after its directory (`run1`).

## Gold file

```json
{
  "format": "lightrag-extraction-gold",
  "version": 1,
  "files": ["history.pdf"],
  "entities": [
    {"name": "118e régiment d'infanterie", "type": "organization"},
    {"name": "Marne", "type": "location", "aliases": ["Battle of the Marne"]},
    {"name": "Joffre"}
  ],
  "relations": [
    {"source": "118e régiment d'infanterie", "target": "Marne"},
    {"source": "Joffre", "target": "Battle of the Marne"}
  ]
}
```

| Field | Meaning |
|---|---|
| `entities[].name` | the entity's name |
| `entities[].type` | optional; when set, the matched node's `entity_type` is checked (case-insensitive) |
| `entities[].aliases` | optional other names that count as the same entity |
| `relations[]` | undirected pairs; each end is a gold name or alias |
| `files` | optional; score only graph objects whose `file_path` names one of these |

The file is refused (exit `2`) when two names or aliases of different entities
compare equal, when a relation names an unknown entity, links an entity to
itself, or repeats a pair. Each predicted name must resolve to at most one gold
entity, or the scores would depend on the order of the file.

A gold set does not have to cover every document in the workspace. List the
labelled documents in `files` (or pass `--file NAME`, repeatable): a node or
edge is scored only when its `file_path` names one of them, by full path or base
name. Objects shared with other documents stay in scope. The summary counts what
the scope left out.

Only label what the documents state. An entity a reader would not list is a
false positive for the extractor, so a gold set that is too sparse lowers
precision for the wrong reason.

## How names match

With `--match normalized` (the default) both sides are compared after NFKC,
mapping dash and apostrophe look-alikes (U+2011, U+2013, U+2019, ...) to `-`
and `'`, removing surrounding quotes, collapsing whitespace and case-folding.
`Sous‑lieutenant` (U+2011) therefore matches `sous-lieutenant`.
`--match exact` compares the names as stored, which shows how many matches
depend on that folding.

## Metrics

Each gold entity is matched by at most one node.

- **Entities**: `precision = matched / predicted nodes`,
  `recall = matched / gold entities`, `f1`. A further node that resolves to an
  already matched entity is a **duplicate**: it counts against precision,
  because it splits that entity's descriptions and relations across nodes.
  `duplicate_nodes` counts them and `duplicate_groups` names them.
- **`type_accuracy`**: among matched entities that have a gold `type`, the share
  whose `entity_type` equals it. `typed` is the denominator.
- **Relations**: an edge matches when both ends resolve to gold entities whose
  pair is a gold relation, in either direction. An edge between duplicate nodes
  of the right entities still matches, so relation scores are not penalized
  twice for a duplicate. Later edges for an already matched pair are
  `duplicate_edges`. `precision = matched pairs / predicted edges`,
  `recall = matched pairs / gold relations`. `unresolved_endpoint_edges` counts
  edges with an end that is not a gold entity.

A metric with an empty denominator is `null` (for example relation precision of
a graph with no edges in scope).

`examples` lists, sorted and capped by `--max-examples` (default 20, `-1` for
all): missed and spurious entities, duplicate groups, type mismatches, missed
and spurious relations, and **near misses**: for each missed gold entity, the
unmatched node whose normalized name is most similar to it, at or above
`--near-miss` (default `0.85`). A near miss is a hint (`Jofre` for `Joffre`); it
does not count as a match.

## Thresholds and exit codes

`--min METRIC=VALUE` (repeatable) fails the run when any graph scores below
`VALUE` or the metric is `null`. Metrics are `entities.precision`,
`entities.recall`, `entities.f1`, `entities.type_accuracy`,
`relations.precision`, `relations.recall` and `relations.f1`.

```bash
python -m lightrag.evaluation.extraction_quality gold.json run/graph.jsonl \
    --min entities.f1=0.7 --min relations.recall=0.5 --output scores.json
```

| Exit code | Meaning |
|---|---|
| `0` | scored, every threshold holds |
| `1` | scored, a threshold failed (listed on stderr and under `thresholds.failures`) |
| `2` | an input is missing or malformed, an argument is invalid, or `--output` names an input |

The JSON summary is printed on stdout (and written to `--output`). It holds
entity names from the graph and the gold file, but no descriptions or document
text.
