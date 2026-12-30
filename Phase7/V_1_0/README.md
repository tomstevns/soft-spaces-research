# Phase 7 — Orthogonal Information Test

Phase 7 is a one-shot preregistered test of whether the frozen Phase 2/3 Soft Spaces mechanism contains predictive information about perturbation-induced eigenspace reorganisation after controlling for EN2 energetic importance.

Primary preregistration:

`docs/preregistration/v70_0_ORTHOGONAL_INFORMATION_PREREGISTRATION.md`

No post-hoc threshold or target tuning is permitted for the v70_0 claim.

## Subsequent theoretical benchmark (v70_3)

The reported benchmark compares direct eigenspace-sensitivity quantities with Soft Spaces prominence. It is a subsequent descriptive benchmark, not a new preregistered success claim.

| Predictor | Pooled grouped-CV R² |
|---|---:|
| Subspace susceptibility | 0.513754 |
| Susceptibility + original Soft Spaces | 0.513087 |
| Susceptibility + magnitude Soft Spaces | 0.510400 |

Neither addition improved the reported pooled score. Synthetic candidates were excluded because none met eligibility in v70_1 and v70_2. These are reported repository results, not an independent replication.

- [Summary JSON](results/v70_3/phase7_v70_3_summary.json)
- [Candidate metrics](results/v70_3/phase7_v70_3_candidate_metrics.csv)
- [Benchmark code](code/v70_3_phase7_theoretical_benchmark.py)
- [Documentation map](../../DOCUMENTATION_MAP.md)
