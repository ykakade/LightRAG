# Qdrant Quantization and Search Tuning

`QdrantVectorDBStorage` can store its vectors quantized, keep the original
vectors on disk, and pass search parameters to every query. All of it is
opt-in through environment variables. With none of them set, LightRAG behaves
as before: float32 vectors, no quantization, and Qdrant's own search defaults.

## Variables

| Variable | Values | Effect |
|---|---|---|
| `QDRANT_QUANTIZATION` | `none`, `scalar`, `binary` | Quantization of the collection. `scalar` is int8 (4x smaller than float32), `binary` is 1 bit per dimension (32x smaller). |
| `QDRANT_QUANTIZATION_ALWAYS_RAM` | `true` (default), `false` | Keep the quantized vectors in RAM. |
| `QDRANT_VECTORS_ON_DISK` | `true`, `false` | Store the original float32 vectors on disk (memory-mapped). Searches run on the quantized vectors and read only the originals they rescore. |
| `QDRANT_SEARCH_HNSW_EF` | positive integer | `hnsw_ef` of every query: a larger value searches more of the graph, so recall goes up and latency goes up. |
| `QDRANT_SEARCH_RESCORE` | `true`, `false` | Rescore the quantized candidates with the original vectors. Qdrant's default is `true`. |
| `QDRANT_SEARCH_OVERSAMPLING` | number >= 1 | Fetch `oversampling * top_k` quantized candidates, then rescore and keep `top_k`. |

An invalid value (for example `QDRANT_QUANTIZATION=product` or
`QDRANT_SEARCH_OVERSAMPLING=0.5`) fails when `LightRAG` is constructed, with an
error that names the variable. A blank value (`QDRANT_QUANTIZATION=` in `.env`
or Compose) counts as unset.

## How the settings reach the collection

- **New collection:** created with the configured quantization and on-disk
  setting.
- **Existing collection:** on startup, each setting that is **set** and
  **differs** from the collection is applied with `update_collection`. Qdrant
  re-quantizes or moves the vectors in the background and keeps serving
  queries while it does. `QDRANT_QUANTIZATION=none` removes quantization from a
  collection that has it.
- **Unset variable:** an existing collection keeps what it has. This is
  deliberate: a second server started with an older `.env` does not undo a
  setting the first one applied.
- **Search variables** are sent with every `query_points` call. When none is
  set, no `search_params` are sent and Qdrant uses its defaults.

### One collection, many workspaces

LightRAG keeps one collection per namespace and embedding model, and separates
workspaces by payload (see *Data Isolation Between LightRAG Instances* in
[LightRAG-API-Server.md](./LightRAG-API-Server.md#data-isolation-between-lightrag-instances)). Quantization and on-disk
storage are properties of the collection, so they apply to **every workspace
that shares it**. Servers that share a Qdrant collection should use the same
`QDRANT_QUANTIZATION` and `QDRANT_VECTORS_ON_DISK` values, or leave them unset
on all but one.

## Which setting to choose

| Goal | Settings |
|---|---|
| Lower RAM, same recall (the usual choice) | `QDRANT_QUANTIZATION=scalar`, `QDRANT_VECTORS_ON_DISK=true` |
| More recall | `QDRANT_SEARCH_HNSW_EF=128` or higher; measure the latency you can accept |
| Smallest RAM, model trained for binary | `QDRANT_QUANTIZATION=binary`, `QDRANT_VECTORS_ON_DISK=true`, `QDRANT_SEARCH_OVERSAMPLING=3` |

Binary quantization keeps only the sign of each dimension. It works for
embedding models whose dimensions are centred on zero and that are large
(1024 dimensions or more); check your model's documentation, or measure it on
your own data as below before you use it in production. On embeddings with a
strong shared direction it loses a large part of the recall (see the
measurements).

## Measurements

Measured with `QdrantVectorDBStorage` itself against Qdrant 1.16.3 in Docker
on one host: 100,000 chunk vectors of 1024 dimensions, `top_k=20`, 300
queries, recall against an exact cosine search over the same vectors. Memory is
the Qdrant process after a restart and the 300 queries: anonymous memory
(heap, quantized vectors) plus file-backed pages (memory-mapped vectors and
index).

The vectors are synthetic and imitate text embeddings: a shared direction, 2000
tight clusters and noise. The clusters are tight on purpose, so plain HNSW
recall is low and the effect of each setting is easy to see. Your recall will
be different; measure it on your own data before you choose.

| Settings | recall@20 | p50 | p95 | Resident memory (anonymous + file) |
|---|---|---|---|---|
| none (default) | 0.418 | 6.8 ms | 11.9 ms | 1168 MiB (523 + 645) |
| `scalar` | 0.422 | 6.2 ms | 10.6 ms | 1249 MiB (602 + 647) |
| `scalar` + on disk | 0.403 | 3.6 ms | 6.1 ms | 753 MiB (601 + 152) |
| `binary` + on disk, oversampling 3 | 0.220 | 2.5 ms | 3.0 ms | 1076 MiB (532 + 543) |
| `hnsw_ef=256` | 0.685 | 8.9 ms | 15.7 ms | 1169 MiB (522 + 647) |
| `scalar` + on disk + `hnsw_ef=256` | 0.652 | 7.7 ms | 13.0 ms | 743 MiB (590 + 152) |

What the numbers show:

- **`scalar` + on disk** is the useful default for saving memory. The original
  vectors leave RAM (file-backed pages drop from 645 to 152 MiB), the int8
  copy adds about 80 MiB of anonymous memory, and the process is 36% smaller
  overall. Queries are faster because int8 distances are cheaper. Recall stays
  within about 0.03 of float32.
- **`scalar` alone** saves nothing: the float32 vectors stay resident next to
  the int8 copy. Combine it with `QDRANT_VECTORS_ON_DISK=true`.
- **`hnsw_ef`** is the recall knob. On this data, 256 raised recall from 0.42
  to 0.69 for about 2 ms more per query.
- **`binary`** halved the recall on these embeddings, even with oversampling
  3. Use it only with a model made for binary quantization.

Latencies are single runs on a shared machine; repeated runs of the same
setting differed by up to about 50%. The memory and recall figures were stable.

## Example `.env`

```bash
VECTOR_STORAGE=QdrantVectorDBStorage
QDRANT_URL=http://localhost:6333
QDRANT_QUANTIZATION=scalar
QDRANT_VECTORS_ON_DISK=true
QDRANT_SEARCH_HNSW_EF=128
```
