# C1-Q1 Quality Analysis (C1-Q1-v1.0)

Verdict: **INCONCLUSIVE**

Execution status: **STOPPED_BY_USER**.

Complete jobs: 2/12; complete seed pairs: 1/6; converged jobs: 0/12.

Primary metric: filtered test MRR, GPU/BL ratio, 5% non-inferiority margin.

| Metric | n | Geometric ratio | 95% CI | One-sided lower bound | p | Holm p |
|---|---:|---:|---|---:|---:|---:|
| filtered_mrr | 1 | unavailable | — | — | — | — |
| filtered_hits@10 | 1 | unavailable | — | — | — | — |
| filtered_hits@5 | 1 | unavailable | — | — | — | — |
| filtered_hits@1 | 1 | unavailable | — | — | — | — |

## Descriptive completed-pair results

These values are descriptive only because only one planned seed pair completed.

| Seed | Metric | BL | GPU | GPU/BL | GPU-BL |
|---:|---|---:|---:|---:|---:|
| 42 | filtered_mrr | 0.096050263 | 0.065140881 | 0.678196 | -0.030909382 |
| 42 | filtered_hits@10 | 0.262703997 | 0.178955341 | 0.681205 | -0.083748656 |
| 42 | filtered_hits@5 | 0.188727646 | 0.128945568 | 0.683236 | -0.059782078 |
| 42 | filtered_hits@1 | 0.004446399 | 0.004446399 | 1.000000 | 0.000000000 |

## Interrupted jobs

| Job | Completed epochs | Last validation epoch | Last filtered MRR | Test run |
|---|---:|---:|---:|---|
| gpu_seed43 | 83 | 80 | 0.06308971732322947 | False |

Statistical fallacy scan: 11/11 checked; survivorship/incomplete-execution risk is disclosed.

Quality loss and non-inferiority are not inferred from the incomplete formal experiment.
