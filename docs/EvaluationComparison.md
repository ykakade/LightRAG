# How sensitive is a RAGAS score change to the questions?

Compare two JSON exports from `eval_rag_quality.py` offline. For example, use
the same questions with and without reranking, then run

```bash
python -m lightrag.evaluation.compare_eval_runs baseline.json candidate.json \
  --bootstrap-samples 5000 --bootstrap-seed 42
```

Read `metrics.context_recall.delta` as the candidate mean minus the baseline
mean. If the delta is 0.02 and `delta_ci` spans −0.01 to 0.05, the observed
gain is two percentage points, but the interval also includes a small loss.
Check `paired_cases` and the failure transitions before drawing conclusions.

The comparator matches cases by ID when both exports have complete IDs,
otherwise by unique question text. For each metric, including `ragas_score`,
it keeps only cases scored on both sides. Each bootstrap draw resamples
that many paired differences with replacement and takes their mean.
The bounds are the 2.5th and 97.5th percentiles of those means, linearly
interpolated and rounded to six decimal places. Fewer than two usable pairs
give `delta_ci: null`.

Use at least 100 draws. Several thousand make the endpoints more stable.
The seed defaults to zero. The top-level `bootstrap` object records the
method, confidence level, sample count and seed. Omit `--bootstrap-samples`
to skip resampling and omit both new fields. Existing pass/fail thresholds
always use the original comparison.

The interval estimates variation across independently sampled cases. Small
datasets or many questions from the same source can give misleadingly narrow
intervals. This procedure uses saved scores, so it cannot measure variability
from running a model or judge again.
