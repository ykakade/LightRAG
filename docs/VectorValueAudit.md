# Check stored embeddings before rebuilding an index

Stop the server and all other writers. Run `lightrag-rebuild-vdb` with the
same working directory, workspace, storage settings and embedding model as the
server. Use `--workspace team-a` to select an exact SDK workspace. Confirm the
workspace and embedding dimension before interpreting the results.

Choose **1** for the usual ID and count check. Choose **5** when counts look
right but retrieval still misses records. Option 5 also fetches vectors for
the IDs found in the entity, relationship and chunk stores. It reads one
batch at a time, but can transfer the entire index over the network. The
check does not rebuild an index. As with option 1, storage initialization
can create schema objects or run migrations.

For example, a chunk index with four matching IDs can still fail the check.

```text
- chunks: inconsistent [source=4, target=4]
  vectors checked=4, unavailable=0, invalid=1 (expected dimension=3)
  zero_vector: 1
    'chunk-abc': zero_vector
```

Each invalid vector counts once. The check tests dimension first, then
looks for NaN or infinity, then checks whether every component is zero.
Non-unit vectors are valid. The report shows up to 20 affected IDs per
target. Check the embedding provider and configuration before rebuilding
an affected target. Repeating a bad embedding request can reproduce the problem.

An incomplete vector read alone gives an **inconclusive** result. Check
backend access and retry. A confirmed problem still counts if a later read
fails. The check examines vectors returned by the backend, which may be
compressed copies. It cannot verify model identity, semantic accuracy or
the internal search index.

Library callers can pass `expected_dimension=embedding_func.embedding_dim`
to `check_vdb_consistency` in `lightrag.tools.rebuild_vdb`. Use freshly
opened stores without pending writes. Some backends embed buffered records
on demand. Each applicable target includes a `vector_audit` entry when the
option is enabled.
