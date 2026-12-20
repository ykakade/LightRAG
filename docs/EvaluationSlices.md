# Check evaluation regressions by case group

A change that improves lookup questions can still hurt multi-hop questions.
Use `--slices` to check both groups in one offline comparison of two exported
RAGAS runs. Each result in both runs needs a stable `case_id`.

Save a JSON object like this as `slices.json`. Use IDs from your dataset.

```json
{
  "multi-hop": ["q1", "q2"],
  "lookup": ["q3", "q4"],
  "French": ["q2", "q4"]
}
```

```sh
python -m lightrag.evaluation.compare_eval_runs before.json after.json \
  --slices slices.json --max-decline context_recall=0.05 \
  --max-new-failures 0 --output comparison.json
```

The Python equivalent is `compare_eval_runs(before, after, slices_path="slices.json",
max_decline={"context_recall": 0.05}, max_new_failures=0)`.

The command checks the entire run and each slice independently. If multi-hop
recall falls from 0.85 to 0.75 while lookup recall rises from 0.60 to 0.80
with equal numbers of scored pairs, overall recall improves by 0.05.
The command still exits with **1**. The top-level `violations` entry for that
decline includes `"slice": "multi-hop"`. Inspect `slices["multi-hop"]` for
paired counts, metric deltas, failure transitions, violations and pass status.

- A case can belong to several groups or none. It counts once overall.
- A metric uses only pairs with finite scores on both sides. A threshold
  with no scored pairs fails. The failure limit measures the net increase
  within each group and across the full run.
- Omit thresholds to report the groups without enforcing limits. A successful
  comparison exits with **0**. Omit `--slices` to keep the original report format.
- Invalid inputs exit with **2**. Supply at least one named group. Names and
  IDs must be nonblank strings. Each group needs a nonempty list of distinct
  IDs present in both exports, even with `--allow-case-mismatch`. Duplicate
  group names are rejected. Keep the output separate from all three inputs.
