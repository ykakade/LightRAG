# Compare chunk boundaries against labeled passages

A product code can land in one chunk and its operating limit in the next.
Use the evaluator to check whether a single chunk contains the complete
passage a reader would need to cite. It runs LightRAG's fixed-token and
recursive character chunkers locally, without a workspace, embeddings or
LLM calls.

Save this example as `cases.json`.

```json
{
  "baseline": "whole",
  "profiles": {
    "whole": {"strategy": "fixed_token", "chunk_token_size": 128, "chunk_overlap_token_size": 0},
    "fields": {"strategy": "fixed_token", "chunk_token_size": 128, "chunk_overlap_token_size": 16, "split_by_character": "|"},
    "pack": {"strategy": "recursive_character", "chunk_token_size": 128, "chunk_overlap_token_size": 16, "separators": ["|", " ", ""]}
  },
  "documents": {
    "manual": {
      "text": "A1|30 C\nB2|30 C",
      "evidence": {
        "limit": {"start": 8, "quote": "B2|30 C"},
        "value": {"start": 11, "quote": "30 C"}
      }
    }
  }
}
```

```sh
python -m lightrag.evaluation.chunk_evidence cases.json --fail-on-loss
```

The command prints JSON and exits with status 1. The fixed delimiter
removes the pipe between B2 and its limit. Overlap applies within long
segments and cannot cross that delimiter. The recursive splitter packs
the short fields together, retaining both labels. For `value`, only
the second occurrence counts.

## Prepare a comparison

- Supply the exact text entering the chunker, including line endings.
  Each quote must match at its zero-based Python character offset.
  Ends in the report are exclusive. Document and label names appear in
  the report, while source text and quotes are omitted.
- Give each profile a token size of at least 64 and a nonnegative overlap
  smaller than that size. Omit `separators` for the recursive defaults.
  Recursive profiles require `langchain-text-splitters`.
- To include the final hard split, add a top-level
  `"embedding_window": {"chunk_token_size": 96, "chunk_overlap_token_size": 8}`.
  This applies the same content tokenizer to every profile. It cannot
  simulate provider-specific prefixes or a separate embedding tokenizer.
  Without this setting the report measures the initial chunker output.
- The CLI uses tiktoken for `gpt-4o-mini` by default. Select another
  model with `--model`. Cache the encoding before running offline.
  For a custom tokenizer call `compare(experiment, tokenizer)` in Python.

## Read the report

`coverage` divides intact labels by all labels across documents. Each
label counts once even if several chunks contain it. `chunk_index` and
`chunk_span` identify one containing window, or are null on a miss.
`prefix_chars` measures the longest prefix of the quote present at its
source position in any one chunk. This measures containment before
storage and retrieval. A hit does not guarantee a correct answer.

Compare `tokens` (sum across emitted chunks) and `repeated_chars`
(extra copies of covered source positions, including triple overlap)
alongside coverage. Identical strings at distinct offsets are distinct
source positions. `gained` and `lost` list document and label pairs
relative to the named baseline. With `--fail-on-loss`, even a gain that
keeps the overall score steady cannot hide a lost passage. Otherwise
a successful comparison exits 0. Invalid input exits 2.
