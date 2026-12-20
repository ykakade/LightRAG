# Measuring ranking quality from saved retrieval diagnostics

A reranker can retain every labeled chunk while moving the answer below several
weaker matches. Use normalized discounted cumulative gain (nDCG) to measure
where the best evidence appears in each ranked list.

Save [retrieval diagnostics](LightRAG-API-Server.md) from `POST /query/data`
with `include_retrieval_diagnostics` enabled. Give each response a unique
`question_id` matching the labels. Use the same `snapshot_id` for both files
to identify the exact index used to assign chunk IDs.

For example, save the following as `labels.json`. Each distinct expected chunk
defaults to grade 1. Optionally assign integer grades from 1 (supporting) to
3 (decisive) to any subset of those IDs.

```json
{
  "snapshot_id": "manual-v2",
  "test_cases": [
    {"question_id": "q1", "expected_chunk_ids": ["intro", "answer"],
     "chunk_relevance": {"answer": 3}}
  ]
}
```

Save the corresponding capture as `responses.json`. This minimal example
omits chunk text and other response fields.

```json
{
  "snapshot_id": "manual-v2",
  "responses": [
    {"question_id": "q1", "metadata": {"retrieval_diagnostics": {
      "stages": {
        "merged": ["intro", "answer"],
        "after_rerank_top_n": ["answer", "intro"],
        "final_context": ["answer"]
      }
    }}}
  ]
}
```

Run from the repository root with Python alone.

```sh
python lightrag/evaluation/offline_retrieval_check.py \
  --dataset labels.json --diagnostics responses.json --ndcg-at 1
```

At cutoff 1, `results.q1.ndcg` rises from 1/7 at merge to 1 after reranking.
The `ranking.rerank` summary counts improvements, ties and regressions and
averages the difference over questions with both stages. This includes the
reranker's top-N cut and precedes the minimum score filter.

- Each rank r through K earns `(2^grade - 1) / log2(r + 1)`. Divide the sum
  by the ideal score from all distinct labels sorted by descending grade at
  the same cutoff. Unlabeled chunks and repeated occurrences earn zero but
  occupy a rank. Incomplete labels can undervalue good results.
- `ranking.stages` reports the mean and contributing question count for each
  ordered stage. An observed empty list scores zero. Missing stages, invalid
  traces and unlabeled questions are excluded. A mean with no observations
  is null. Raw `retrieved` hits may mix search channels and have no joint rank.
- Omit `--ndcg-at` to keep the original evidence-loss report.
