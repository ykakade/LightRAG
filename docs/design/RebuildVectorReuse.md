# Reusing stored vectors in `lightrag-rebuild-vdb`

`lightrag-rebuild-vdb` drops a vector storage and rebuilds it from its
authoritative source (graph nodes, graph edges, `text_chunks`). Without the
options below, every record is embedded again. That is the right cost after a
model change, but most rebuilds are not model changes:

- **Consistency repair.** A few graph records lost their vectors (an embedder
  outage during a merge, for example). The other vectors are fine.
- **Backend switch.** A workspace moves from `NanoVectorDBStorage` to
  `PGVectorStorage` (or any other pair). The model is the same, and every
  vector already exists in the old backend. On a large corpus, embedding
  everything again can take days and cost real money.

Two mutually exclusive options copy the stored vectors instead:

```bash
# Repair: reuse each target's own vectors, read before the target is dropped
lightrag-rebuild-vdb --reuse-vectors

# Switch: LIGHTRAG_VECTOR_STORAGE names the new backend, the flag names the old one
LIGHTRAG_VECTOR_STORAGE=PGVectorStorage \
  lightrag-rebuild-vdb --reuse-vectors-from NanoVectorDBStorage
```

The rebuild report shows how many vectors were reused and how many were
embedded, and how many of the embedded records had changed content.

## When a stored vector is reused

A record's stored vector is copied only when all of these hold:

1. The source opened in the **configured embedding space**. The source vector
   storage is opened with the same embedding function as the target, so a
   source written with another model or dimension refuses to attach
   (`VectorSpaceMismatchError`, see `VectorSpaceProvenance.md`). The run then
   stops before anything is dropped. With `--reuse-vectors`, a target that
   refused to attach, or whose snapshot is corrupt, is rebuilt by embedding
   every record.
2. The source holds a row for the record's id, and the row's stored `content`
   is **exactly equal** to the content the rebuild is about to embed. The
   rebuild builds that content from the authoritative source with the same
   truncation as the ingestion write path, so an entity or relation whose
   description changed after its vector was written is detected and
   re-embedded. A row with no stored `content` is never trusted.
3. The stored vector has the configured dimension and only finite values.

Every other record goes to the embedding provider as usual, in the same call
that would have embedded it.

## How it works

`StoredVectorReuse` (`lightrag/tools/vector_reuse.py`) needs no change to any
storage backend:

- **Collect, before the drop.** The rebuild already spools the whole prepared
  source to a private temporary file before it drops the target. For each
  prepared batch, the reuse layer reads the source rows (`get_by_ids_strict`,
  or `get_by_ids` on a backend without strict reads) and the vectors
  (`get_vectors_by_ids`), and writes the matching vectors into the spool next
  to the payload, keyed by content. Because every source read happens before
  the drop, the target can be its own source.
- **Serve, through the embedding function.** During the upsert phase the
  target's `embedding_func` is replaced by a copy whose inner function looks
  each text up among the offered vectors and sends only the misses to the
  real provider, keeping input order. The copy keeps the model name,
  dimension and limits, so the shape checks in `EmbeddingFunc.__call__` and
  the backend's provenance checks see the same function. The original is
  restored when the rebuild returns or fails.
- **Bounded memory.** Offered vectors are kept until the target's next
  periodic flush (deferred-embedding backends such as NanoVectorDB and Faiss
  embed at flush time), then released: at most `FLUSH_EVERY_N_BATCHES`
  batches of vectors are held at once.

Query-context calls are never answered from stored vectors when the embedding
function is asymmetric. A symmetric function drops the context and embeds
queries and documents the same way, so serving a stored vector is still
correct.

## Accepted limits

- **Precision follows the source.** Vectors are copied as the source returns
  them. `NanoVectorDBStorage` stores float16, so vectors copied from it carry
  float16 precision into the new backend. A full re-embed (no flag) restores
  float32 precision.
- **Same text, same vector.** Two records with identical content share one
  stored vector. That is correct for a deterministic embedding model.
- **Prefix changes are not detected.** The vector space check covers model
  name and dimension. A changed `EMBEDDING_DOCUMENT_PREFIX` (or a binding that
  changes how it formats input) is not recorded. Run a full rebuild without
  the flags after such a change.
- **Opening the source runs its startup.** A source backend initializes the
  way a server start would, including any one-time schema setup or legacy
  migration. That is the same caveat the consistency check carries.
