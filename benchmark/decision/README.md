# Decision-model benchmark

A small, dependency-light harness for evaluating System One decision models
(`Noul`, `Choice`, `Score`) on labeled, synthetic fixtures shaped like
OpenViking's decisions.

## Usage

```bash
export OPENVIKING_DECISION_BASE=http://127.0.0.1:<port>
export OPENVIKING_DECISION_KEY=<systemone-api-key>
python benchmark/decision/run_decision_bench.py \
    --models d3-lite-oQ8e,d3-mini-oQ8e,d3-flash-oQ8e
```

Add `--json` for machine-readable output, `--timeout` for slow/cold servers, and
`--fixtures <path>` for a local set. If the endpoint is unreachable the harness
prints a notice and exits 0, so it is safe to run in CI with no model server.

## Metrics

| Column | Meaning |
|---|---|
| `acc` | Accuracy over all cases in the suite. |
| `gate` | Fraction of cases where the model was confident (`>= 0.9`). |
| `gAcc` | Accuracy on the confident subset. |
| `actP` | **Precision on the risky action** for gate suites: among the times the model chose to skip retrieval / skip rewrite / drop, how often that was correct. A wrong skip silently drops context, so this is the safety metric. |
| `p50`, `p95` | Latency percentiles per case (ms). |

## Fixtures

`fixtures/decisions.jsonl`, one JSON object per line:

```json
{"id":"relevance-001","suite":"relevance","protocol":"noul",
 "state":{"query":"...","candidate_document":"..."},
 "question":{"type":"noul","instructions":"...","criteria":{"true":"Yes","false":"No"}},
 "label":1,"action_label":0}
```

- `suite`: `retrieval_need`, `relevance`, `rewrite`, `admission`, `relationship`,
  `skill`, `strategy`, `priority`.
- `label`: the correct answer — an int for `noul`/`score`, an option key for `choice`.
- `action_label` (gate suites): the answer that triggers the risky action
  (here `0` = skip/drop). Drives `actP`.

## Policy

- **Checked-in fixtures are synthetic only.** Never commit real queries, memory
  text, rule content, or any user data.
- Real-traffic cases may be used from an untracked local file via `--fixtures`.
- Promote a model for a slot only after the suite has enough cases (target ≥ 30
  per slot) and it clears the accuracy / `actP` bar. This harness decides; do not
  pick a model from a handful of examples.
