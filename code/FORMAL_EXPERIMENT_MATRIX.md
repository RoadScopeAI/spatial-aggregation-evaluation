# Formal Experiment Matrix: Resolution Identifiability

This document records the final predeclared experiment matrix used by the AAAI
revision. It supersedes all stage-1, pilot, three-hierarchy/two-seed, endpoint-
only, and capacity-calibration matrices. Historical artifacts may be used to
test launch/resume logic, but they are excluded from the final evidence count
unless they satisfy the exact current schema and registry cell.

## 1. Shared protocol and admission gates

- Speed datasets: provenance-verified METR-LA (207 sensors) and PeMS-Bay
  (325 sensors). Flow sensitivity: provenance-gated PeMS04 (307 detectors).
- Missing policy: zeros are treated as missing for the speed benchmarks;
  inputs are causally imputed from training-reference information and target
  losses/metrics use recorded observation masks.
- Chronological split: 70% train, 10% validation, 20% test.
- Sampling/lookback/horizon: 5-minute observations, 12 input steps, and a
  3-step (15-minute) prediction horizon.
- Aggregation is applied in raw physical units before support-specific
  statistics are estimated from the training split. Test labels never define
  a recommended normalization scale.
- Hidden dimension is 64 and batch size is 256. Early stopping uses validation
  loss. Dataset/backbone-specific epoch and patience budgets are declared in
  the launchers and recorded in every history sidecar.
- Every admitted cell requires matching result, history, and resource-audit
  JSON sidecars, exact dataset/partition/target/seed metadata, explicit seed
  control, finite metrics, and the expected protocol schema. File existence is
  not evidence of completion.
- All final matrices are exact Cartesian products. Missing, malformed,
  duplicate, or unexpected cells fail the result-family gate.

## 2. B1: Primary support-changing speed curves (500 cells)

| Factor | Values |
|---|---|
| Dataset | METR-LA, PeMS-Bay |
| Backbone | DCRNN, Graph WaveNet |
| Hierarchy seed | 0, 101, 202, 303, 404 |
| Training seed | 0, 1, 2, 3, 4 |
| METR-LA supports | 20, 40, 80, 160, 207 |
| PeMS-Bay supports | 20, 40, 80, 160, 325 |
| Graph | observed |
| Speed target operator | equal-sensor mean |

Hierarchy 0 uses the observed graph weights; the four additional nested,
component-preserving agglomerative hierarchies use declared 3% symmetric
edge-weight jitter. Each dataset-backbone family therefore contains
`5 hierarchies x 5 training seeds x 5 supports = 125` cells, for
`2 x 2 x 125 = 500` primary cells.

The elementary inferential replicate is one complete hierarchy-training-seed
curve over all five supports, not one support point. The analysis reports all
25 curve slopes per family, crossed hierarchy/seed bootstrap intervals with at
least 5,000 resamples, slope dispersion, and leave-one-hierarchy,
leave-one-seed, and leave-one-support stability. Raw equal-cell and
cluster-size-weighted MAE are separate estimands.

## 3. B2: Scale, baseline, weighting, capacity, and resource diagnostics

These diagnostics are derived from or paired to the admitted B1 cells and do
not replace a fixed-task graph ablation.

- Training-only target scales: pooled standard deviation, IQR, MAD, 5--95%
  quantile range, and node-wise standard deviation.
- Temporal baselines: persistence, historical mean, and seasonal naive.
- Reporting weights: equal coarse-cell MAE and cluster-size-weighted MAE are
  computed from the same predictions.
- Functional-form diagnostics: power, linear, and logarithmic fits, AIC
  differences, residual checks, and leave-one-support stability.
- Resource/optimization audit: total and node-dependent parameters, graph
  density/degree/diameter, forward FLOPs, peak memory, wall time, best/stopped
  epoch, and train-validation gap.
- Capacity and full-resolution sanity checks are configuration sensitivities,
  not leaderboard reproductions and not substitutes for the formal matrices.

Persistence-relative error identifies advantage over a last-value temporal
baseline only. It is not a graph-specific effect estimate.

## 4. B3: Fixed-target same-architecture graph controls (3,200 cells)

For each dataset, eight target sets (`stratified_00` through
`stratified_07`) are selected before training. Every set contains ten distinct
fine sensors and is stratified by graph degree, spatial sector/community, and
training-signal variability. Target IDs, raw speed units, chronological
windows, horizon, masks, and target weights remain fixed while only available
context and graph variant change.

| Factor | Values |
|---|---|
| Dataset | METR-LA, PeMS-Bay |
| Backbone | DCRNN, Graph WaveNet |
| Target set | 8 pre-registered ten-sensor sets |
| Training seed | 0, 1, 2, 3, 4 |
| METR-LA contexts | 20, 40, 80, 160, 207 |
| PeMS-Bay contexts | 20, 40, 80, 160, 325 |
| Graph variant | observed, graph-off, identity, shuffled |

The exact count is
`2 datasets x 2 backbones x 8 target sets x 5 seeds x 5 contexts x 4 variants
= 3,200` cells. Graph-off uses an all-zero adjacency and removes cross-node
messages while preserving the backbone and trainable-parameter schedule;
identity retains self messages only; shuffled jointly permutes the observed
adjacency rows and columns; observed uses the measured topology. Adaptive
adjacency is disabled in Graph WaveNet topology controls so that an unobserved
learned graph cannot bypass the intervention.

The primary graph estimand at each context is the paired fixed-target
difference between graph-off and observed variants. Identity and shuffled
contrasts diagnose topology dependence. Every target-set/seed/context group
must contain all four variants with machine-verified trainable-parameter and
profiling-batch equality within context. Context-dependent parameter counts
remain reported rather than assumed constant.

Inference treats target set and training seed as crossed factors, reports all
target-set/context points, uses at least 5,000 bootstrap resamples, and includes
leave-one-target-set, leave-one-seed, and leave-one-context estimates. A
monotone trend is reported only when its crossed interval excludes zero and
all leave-one-factor estimates retain the same direction. Positive, negative,
mixed, and unresolved outcomes are materialized symmetrically. These effects
are evaluated-setting estimates, not universal graph-value bounds.

## 5. B4: Matched PeMS04 flow-operator sensitivity (250 cells)

| Factor | Values |
|---|---|
| Dataset/backbone | PeMS04 detector flow / DCRNN |
| Operator | detector-total sum, mean detector-flow intensity |
| Hierarchy seed | 0, 101, 202, 303, 404 |
| Training seed | 0, 1, 2, 3, 4 |
| Supports | 20, 40, 80, 160, 307 |

Hierarchy seed 0 uses the unperturbed observed graph; seeds 101, 202, 303,
404 use the declared 3% edge-weight jitter, matching the hierarchy semantics of
the primary protocol.

The two operators use identical hierarchy/seed/support cells, giving
`2 x 5 x 5 x 5 = 250` cells. Detector-total sum and mean detector-flow
intensity are explicitly different prediction quantities. Neither is claimed
to be a deduplicated, conservation-aware regional inflow.

Operator dependence is promoted only if the paired slope-difference interval
excludes zero, at least 80% of the 25 paired curves share its direction, and
all leave-one-hierarchy, leave-one-seed, and leave-one-support estimates retain
that direction. Sign reversal additionally requires opposite sum/mean slope
signs with both intervals excluding zero and the same leave-one stability.
Otherwise the result is narrowed or demoted by the frozen claim gate.

## 6. B5: Common-reporting-support comparison (120 cells)

For METR-LA and PeMS-Bay with DCRNN, a fine-support model and direct coarse
models are trained under three hierarchies (0, 101, 202) and five training
seeds. Fine forecasts are projected to the same mean-speed reporting support
used by the direct coarse model. Test windows, target operator, masks, and
reporting weights are identical within each pair.

| Factor | Values |
|---|---|
| Dataset | METR-LA, PeMS-Bay |
| Hierarchy seed | 0, 101, 202 |
| Training seed | 0, 1, 2, 3, 4 |
| Coarse reporting support | 20, 40, 80, 160 |

The verifier expects `2 x 3 x 5 x 4 = 120` paired reporting-support records
and rejects any group whose independently constructed coarse labels disagree
with projected fine labels by more than `1e-4` in raw units. Analysis reports
paired differences and crossed/leave-one uncertainty at each support.

This experiment estimates a representation contrast. It does not causally
identify why direct-coarse and fine-then-project differ because training scale,
compute, capacity, and optimization are not matched. A directional main-text
result requires at least three of four point estimates in one direction, at
least two intervals excluding zero in that direction, and at least two mean
ratios differing from one by 1% or more; otherwise it is supplementary.

## 7. Identification and claim boundaries

| Experiment | Identifies | Does not identify |
|---|---|---|
| B1 support curve | Descriptive risk change as support, target, graph, and training problem change jointly | Graph-specific scaling law |
| B2 temporal baseline | Relative temporal difficulty | Spatial ablation or graph value |
| B2 weighting | Sensitivity to evaluation population weights | A uniquely correct weighting |
| B3 fixed target | Same-architecture observed-graph contrast under fixed targets | Universal causal graph contribution |
| B4 flow operator | Sensitivity to declared detector-flow quantity | Conservation-aware regional traffic flow |
| B5 common support | Direct-coarse versus fine-then-project representation contrast | Cause of the difference without matched compute/capacity |

No pooled OLS over datasets, support-changing and fixed-target tasks, or
different target operators is permitted. A support point is never treated as
an independent replication unit. Raw MAE remains reported, but raw MAE alone
is insufficient for attribution when support changes the target, evaluation
weights, graph, capacity, compute, and optimization jointly.

## 8. Final admission totals

The final strict verifier and acceptance audit require exactly:

- 500 primary B1 speed cells;
- 3,200 B3 fixed-target cells;
- 250 B4 matched flow-operator cells;
- 120 B5 common-support records;
- complete crossed analyses with at least 5,000 recorded resamples;
- exact claim-decision recomputation, source hashes, privacy scan, clean-room
  archive verification, paper tests, compilation, and PDF readiness.

Partial cubes may be inspected for execution health but cannot support a final
paper claim or satisfy the submission-candidate gate.
