# C1 Runtime Replacement Audit (C1-R1-v1.1)

The source artifacts are the frozen, unrounded C1-R1 throughput and trace passes.
BL and GPU sampler semantics differ; these are declared runtime-path comparisons, not semantic equivalence tests.

| Estimand | BL mean | GPU mean | Geometric paired ratio | 95% CI |
|---|---:|---:|---:|---|
| Negative Sampling (ms) | 414.487536435 | 3.002619603 | 138.039963495 | [136.135765342, 139.970796608] |
| Synchronized full Step (ms) | 493.434326129 | 79.988539683 | 6.168645362 | [6.115061101, 6.222699164] |
| End-to-end Epoch (s) | 26.278531390 | 4.369806428 | 6.013389740 | [5.943567835, 6.084031876] |

The historical 198x and 8.5x figures are superseded because their CPU comparator was synthetic and non-equivalent.
