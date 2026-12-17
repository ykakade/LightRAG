# Tune MongoDB vector search recall

Set `MONGO_VECTOR_SEARCH` before constructing `MongoVectorDBStorage` or starting
the server. Restart workers after a change. The setting applies to entity,
relationship and chunk searches on MongoDB. It requires no index rebuild.

| Setting | Search for 200 results |
| --- | --- |
| Unset or `1x` | Approximate search with 200 candidates |
| `20x` | Approximate search with 4,000 candidates |
| `exact` | Exhaustive search over eligible vectors |

For approximate search, use a whole number from `1x` through `10000x`.
LightRAG multiplies the requested result count by this number and keeps
the candidate count between 100 and 10,000. For example, `20x` with
800 requested results considers 10,000 candidates and returns at most 800.
Both modes retain LightRAG's limit of 10,000 results per MongoDB vector query.
Invalid settings raise an error when the storage is constructed.

## Compare recall on your data

1. Choose representative queries and a stable, fully indexed collection.
   Keep query embeddings, document filters, cosine threshold and result
   count fixed. Compare IDs from the storage's `query()` before reranking.
2. Run with `exact` to collect reference IDs. This can be expensive on large
   collections. Check [MongoDB's vector search requirements](https://www.mongodb.com/docs/vector-search/query/aggregation-stages/vector-search-stage/)
   first. If the deployment rejects exact search, the query fails.
3. Repeat with `1x` and `20x`. For each query, divide the number of shared
   IDs by the number of reference IDs. Skip empty reference sets and report
   their count. Compare latency alongside recall before choosing a multiplier.

A larger candidate pool can improve recall at the cost of more search work.
Document filtering still happens inside the search. The cosine threshold can
leave fewer results than requested in either mode.
