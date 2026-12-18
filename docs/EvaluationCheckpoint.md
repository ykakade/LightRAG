# Resumable RAGAS evaluation runs

`lightrag/evaluation/eval_rag_quality.py` scores every test case with a judge LLM. A run over a few hundred cases takes a long time and costs money. Before this option, the script wrote its results only after the last case finished. So a judge rate limit, a dropped connection or Ctrl-C near the end lost every score of the run.

With `--checkpoint`, each case is written to a JSONL file as soon as it finishes. Run the same command again to continue: scored cases are read back and not sent to the judge again.

```bash
python lightrag/evaluation/eval_rag_quality.py -d my_test.json --checkpoint runs/my_test.jsonl
# ... interrupted after 150 of 200 cases ...
python lightrag/evaluation/eval_rag_quality.py -d my_test.json --checkpoint runs/my_test.jsonl
# 150 cases reused, 50 evaluated; the results files cover all 200
```

`-c` is the short form. Without the option, a run behaves exactly as before.

## What is reused and what runs again

| Case state in the checkpoint | Next run |
| --- | --- |
| Scored (has metrics, no `error`) | Reused as recorded, including any metric RAGAS left unscored (NaN) |
| Failed (LightRAG or the judge raised, or every metric was NaN) | Runs again; the new record replaces the old one |
| Missing (still in flight when the run stopped) | Runs |

The final `results_*.json` and `results_*.csv` hold every case in dataset order, reused or new, so they look the same as the files of a run that was never interrupted. The JSON summary has a `resumed_tests` count. `Avg Time/Test` averages only the cases evaluated in this run, because reused cases took no time in it.

## When a checkpoint is refused

The first line of the file holds a SHA-256 fingerprint of everything that decides a score:

- the dataset's test cases (questions, ground truths, case IDs, source judgments),
- the LightRAG endpoint URL and `EVAL_QUERY_TOP_K`,
- the judge model, its reasoning effort and base URL,
- the embedding model and its base URL.

If any of these changed, the run stops with an error before it sends any request, and the file is not changed. Scores from different settings must not be mixed into one result. To start over, delete the file or pass another path. API keys are not part of the fingerprint: a new key changes who pays, not what is scored.

The fingerprint does not see changes on the server side, such as new documents in the workspace, another LLM or a new prompt. If you change the server, use a new checkpoint path.

## File format

One JSON object per line, UTF-8:

```json
{"type": "header", "version": 1, "fingerprint": "<sha256>", "created_at": "2026-12-17T23:22:31"}
{"type": "result", "key": "case:faq-007", "result": {"test_number": 7, "question": "...", "metrics": {...}, "ragas_score": 0.81}}
{"type": "result", "key": "test:8", "result": {"test_number": 8, "question": "...", "error": "...", "metrics": {}, "ragas_score": 0}}
```

- `key` is `case:<case_id>` when the dataset has case IDs, otherwise `test:<1-based position>`. The fingerprint already pins the dataset, so the position cannot point at another question.
- Records are in completion order, not dataset order, because cases run concurrently. For a case recorded more than once, the last record is the one used.
- Each record is flushed and `fsync`ed before the next case is reported done. A crash can lose only the cases still in flight.
- An unscored metric is written as the bare token `NaN`. The checkpoint is read only by Python's `json` module, which reads it back as NaN, so a resumed run computes the same statistics. The final `results_*.json` still writes `null`, as before.

## Damaged files

- **Torn last line.** If the process dies during a write, the file ends with part of a record. The next run logs a warning, cuts that fragment off and runs that case again. New records then start on a clean line.
- **Any other unreadable line**, a missing or wrong header, or a different format version: the run stops with an error that names the line. The file is not repaired, because guessing could reuse a wrong score.

The file is append-only and is written by one evaluation process. Do not run two evaluations against the same checkpoint at once.
