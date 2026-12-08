# Benchmark methodology

Use the frozen 180-query fixture independently of routing model training.

```powershell
.\.venv\Scripts\python.exe scripts/train_router.py
.\.venv\Scripts\python.exe scripts/run_benchmark.py --limit 8 --output reports/offline_smoke
.\.venv\Scripts\python.exe scripts/run_benchmark.py --limit 0 --repeats 1 --seed 42
```

The runner writes JSON, CSV and Markdown in `reports/offline_benchmark`. Each query runs through four variants in seeded shuffled order. Instances are reused without an explicit warm-up pass.

| Variant | Classifier | Execution |
| --- | --- | --- |
| Advanced only | Rules for category and document dependency | Advanced generator with shared attachment access. Calculator and verifier ablation. |
| Rules | Deterministic | Mandatory tools and verification with no adaptive escalation. |
| Hybrid | Experimental hybrid | Mandatory tools and verification with no adaptive escalation. |
| Full | Experimental hybrid | Mandatory tools and verification with bounded adaptive escalation and fallback. |

The provider returns a placeholder or an uncertain verification verdict. Results describe route execution and local orchestration timings. When reported cost is unavailable, the unknown count accompanies the known subtotal. Paired eligibility requires completed results in both variants. The included outputs establish no real model latency, answer quality or savings.

For later quality review, compare numeric conclusions against independent expected values and check required document facts against the fixture. A reviewer should score reasoning for correctness of conclusion, validity of reasoning, completeness, evidence support and unsupported claims. Mark unreviewed responses unknown. The legacy numeric helper compares exact numeric token sets, which conservatively rejects answers containing additional numbers. It cannot identify all natural language conclusions.

Live benchmarking is disabled in the CLI and for the app's default configured provider. Before implementing a live run, require confirmed maximum request count and spend, current pricing for each model, response token bounds, and accounting for verifier calls and failed retries. For a 180-query four-variant pass, there are up to 720 initial generations before verifier, retry and escalation calls. Actual calls depend on the routes. Live quality review, paired uncertainty intervals and cost-per-acceptable-answer remain pending.

## Availability and cost comparisons

The advanced-only baseline attempts its configured model directly, with no adaptive fallback or retry. The rules and hybrid fixed-route variants neither read nor update circuit breaker state. The full adaptive variant uses a process-local breaker, so run order, cooldowns and process lifetime can affect availability-dependent results. Record those factors and count availability skips, provider failures, and recovered requests separately from completed model calls.

A row with any unknown provider charge is excluded from complete-cost averages. The request trace can still show the known subtotal, failed-call count, and missing-cost status. Report successful matched pairs and missing-cost counts alongside any comparison.
