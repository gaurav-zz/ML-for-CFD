# Validation And Selective Reliability

## Purpose And Status

The practical objective is useful aerodynamic screening with fewer expensive reference
evaluations, not universal replacement of physics solvers. A model that identifies
where it is useful can be valuable despite failures on the full geometry population.
That claim requires validation of the routing decision as well as the coefficient errors.

Current code provides predictions, numerical diagnostics, and an **offline descriptive
referral analysis**. It does not yet provide calibrated confidence percentages,
guaranteed error bounds, or an operationally qualified automatic acceptance gate.
The existing full-domain model decisions are not retroactively changed by this goal.

## Keep Evaluation Cohorts Separate

| Evidence | Scope | What it establishes |
|---|---|---|
| Early baselines and v1/v2 changes | Different representations; originally selected on validation | Useful development history, not an isolated attribution of every gain |
| Controlled loss/regularization and Cdp confirmation | Original 123-airfoil test, 116,484 rows; already inspected | Historical paired evidence, not a new blind test |
| Geometry-fold study | Three folds of the original 572 training IDs, with three seeds | Geometry-held-out development behavior and initialization variability |
| Broad and selective input-scaling studies | Same 538,380 OOF rows and fold identities; Cdp fixed | Controlled conditioning comparisons |
| Referral analysis | The same inspected OOF predictions | Exploratory error/coverage and FP/FN accounting, not calibrated deployment performance |

Each geometry-fold model fits 343 or 344 geometries and stops on 38 different
geometries. The evaluation folds contain 191, 191, and 190 IDs. All rows remain in
the full-population reports. Fold training sets overlap; fold/seed variability is
descriptive, not a collection of independent confidence trials.

The repeated standard-Cdp control in the broad and selective runs has exactly
equivalent saved numeric arrays and configurations. It is counted once, not as
additional independent replication.

## Current Full-Population Evidence

| Configuration | Cl R² | Cd R² | Cm R² | Cd RMSE |
|---|---:|---:|---:|---:|
| Standard Cdp ensemble | 0.942780 | -10.862452 | 0.703586 | 0.102742 |
| Broad RMS floor | 0.987426 | 0.881793 | 0.925699 | 0.010256 |
| Selective 1%-RMS floor | 0.987309 | 0.898320 | 0.924527 | 0.009512 |

R² is computed directly over aligned OOF observations, not averaged across folds.
Negative R² is not negative Cd: it means worse squared error than predicting the
reference population mean. The selective candidate passes 16/17 frozen relative
checks and all 12 minimum numerical-safety checks, but is not promoted. Its fold-0
worst-geometry Cd RMSE worsens 55.1%, against a 10% allowance.

| Geometry | Control Cd RMSE | Broad floor | Selective floor | Interpretation |
|---|---:|---:|---:|---|
| AH 93-W-480B | 2.10926 | 0.05571 | 0.05852 | Clipping removed; extreme thickness remains poorly predicted |
| AH 81-K-144 W-F KLAPPE | 0.05548 | 0.07989 | 0.08606 | Flapped case remains a tail regression |
| LIEBECK L1003 | 0.05031 | 0.08556 | 0.05417 | Selective scaling recovers much, not all, of the regression |
| 18%-camber, 5%-thickness plate | 0.03142 | 0.04348 | 0.02094 | Selective scaling improves this case |

These names are regression-test cases, not a deployable blacklist. Future inputs do
not arrive with their true prediction error attached.

## Common Success And Failure Patterns

The new analyzer compares all 572 geometries across the three compatible configurations.
It also retains full-row results, including the 1,268 hard-referral rows in the
standard control. Selective scaling improves geometry-level Cd RMSE on 305 geometries
and worsens it on 267; relative to the broad floor it improves 397 and worsens 175.

A diagnostic persistence comparison defines low absolute-error geometries as being
in the lowest Cd-RMSE quartile of **every** configuration, and high absolute-error
geometries as being in the highest decile of **every** configuration:

| Descriptive group | Geometries | Median thickness | Median absolute camber | Median support distance | Outside any fit-feature range |
|---|---:|---:|---:|---:|---:|
| Persistently low absolute error | 116 | 11.99% | 1.88% | 0.142 | 0.86% |
| Persistently high absolute error | 47 | 14.05% | 5.61% | 0.270 | 19.15% |

These are post-hoc associations, not safe shape limits. Absolute-error ranks do not
guarantee small relative errors. Roughly 81% of the persistently high-error group
still lies inside all individual fit-feature ranges, so marginal bounds alone are
not sufficient. Similarity must consider the joint profile, descriptors, and flow
conditions; the fixed support distance itself is not a probability of accuracy.

The recurring signals across compatible evidence are:

- Very thick/extrapolating geometries: FX 79-W-660A dominates drag squared error in
  five of six cached Cdp-confirmation test reports; AH 93-W-480B is the analogous
  training-fold extreme. These are different cohorts and are not pooled together.
- Strong camber and unusual/flapped profiles appear repeatedly among difficult cases.
  L1003 and AH 81 are not outside individual fit-feature ranges, so a range check
  must not automatically approve them.
- Low Reynolds number is recurrent: 90.66% and 96.45% of the broad-floor drag squared
  errors on L1003 and AH 81 occur at Re <= 100,000. This is a diagnostic concentration,
  not a claim that every low-Re case is unsafe.
- Numerical amplification and clipping were established failure mechanisms. Clipping
  can make distinct predictions agree at a common limit. Preserve raw fitting-space
  values and raw disagreement rather than treating clipped agreement as confidence.
- Geometry/reference conventions and source-label quality still need targeted checks.
  A shared geometry transform is implemented, but Alpha/chord/Cm reference alignment
  for unusual source cases has not been fully established. This is not a proven bug.

No model-capacity or irreducible-noise ceiling has been established. Existing input
variation, source precision, physics mismatch, and learning-objective effects must
not be conflated.

## What A Referral Rule Must Use

Only information available at prediction time may determine a referral:

- Geometry validity and reference/units completeness.
- Profile/descriptor support relative to fit geometries, including joint similarity.
- Operating-condition support: angle, Re, Ncrit and applicable physics assumptions.
- Raw numerical saturation/nonfinite outputs and prediction consistency.
- Ensemble disagreement and, later, validated error estimates or intervals.

Do not use the true error, airfoil-name lookup, or a post-hoc list of failures as a
generalization rule. Do not equate a percentile rank with a probability. Low spread
does not detect all shared model bias.

Routing should normally be **geometry plus operating condition**, not a permanent
whole-airfoil label. A geometry can be useful in one region of its polar and unreliable
in another. Report fully retained geometries, partially retained polars, and referred
conditions separately; row coverage is not the fraction of airfoils needing no mesh.

## Risk And Coverage Diagnostics

The current tool ranks saved predictions by raw log-Cd spread, clipped spread,
fixed input-only geometry distance, or the maximum of their empirical percentile
ranks. Cutoffs use predictions/inputs only, with ties retained and raw-member clipping
referred. The percentiles are computed on this inspected OOF population; no selector
is trained and no method is selected for deployment.

| Selective candidate ranking | Actual row coverage | Retained Cd RMSE | Median relative error | P95 absolute error | Fully / partially retained geometries |
|---|---:|---:|---:|---:|---:|
| No referrals | 100% | 0.009512 | 6.1097% | See full report | 572 / 0 |
| Raw spread | 95.00% | 0.007460 | 5.8767% | 0.014371 | 268 / 303 |
| Geometry distance | 95.05% | 0.007791 | 5.9340% | 0.015003 | 545 / 0 |
| Combined maximum percentile | 95.00% | 0.007234 | 5.8944% | 0.014351 | 373 / 180 |
| Raw spread | 50.00% | 0.005167 | 4.7736% | 0.009736 | 0 / 568 |

Subset distributions change when cases are referred. These rows are not new
full-population improvements, and no subset R² gain is claimed. The combined score's
lower RMSE also does not imply the lowest rate of budget exceedances.

## False Accepts And False Referrals

For the **referral** problem, define positive as: the prediction exceeds the agreed
error budget and needs reference evaluation. This is approximation error, not an
airworthiness or physical-safety certification.

| Reference outcome | Referred | Retained |
|---|---|---|
| Over budget | True positive | **False negative: missed referral / false acceptance** |
| Within budget | **False positive: unnecessary referral** | True negative |

Use separate measures: missed-referral rate among over-budget cases, over-budget
fraction among retained cases, unnecessary-referral rate, actual coverage, and
coefficient/decision errors. These denominators answer different questions.

As an illustration only, with a 10% Cd relative-error budget and 95% raw-spread
coverage: TP=17,646; FN=154,267; FP=9,273; TN=357,194. Thus 89.74% of over-budget
rows are retained, and **30.16% of retained rows exceed that budget**. At 50%
coverage, 22.11% of retained rows still exceed it. The combined ranking at 95%
coverage has a 30.25% retained exceedance rate despite its lower RMSE.

The 5%, 10%, and 20% budgets in the tool are **illustrative sensitivity settings**,
not approved engineering requirements. An operational multi-target rule should
support budgets such as `abs(error_y) <= a_y + r_y * abs(reference_y)`, avoiding
unstable relative-only criteria near zero Cl/Cm. Appropriate tolerances, reference
uncertainty, and any L/D or design constraints must be agreed before calibration.

For **design screening**, positive may instead mean "meets the design criterion."
Its false positives are bad candidates retained as promising; false negatives are
good candidates wrongly discarded. That is a different confusion matrix. Validate
top-candidate recall, ranking/regret, and constraints explicitly. An uncertain
negative prediction should be deferred, not automatically discard a potentially
useful design.

## Qualification Plan

1. Define the intended geometry/flow domain, engineering error budgets, and screening
   decision. Keep the full existing benchmark intact and report domain coverage.
2. Freeze prediction-time scores and candidate referral rules. Geometry similarity
   and low spread are evidence features, not already calibrated confidence.
3. Use distinct geometry groups for model fitting, stopping, selector calibration,
   and audit. Early-stopping data are not independent calibration data. Current folds
   have already been inspected; any reuse is development-only evidence.
4. Validate retained error, false accepts/referrals, full/partial geometry coverage,
   and decision quality. Use geometry-level uncertainty assessment rather than
   pretending correlated polar rows are independent trials.
5. Confirm the qualified workflow on genuinely new geometries/families. Any project
   simulation must obey the [online-data-first novelty policy](solver-validation.md).
6. Measure end-to-end utility on matched tasks: cold/warm inference, batch throughput,
   reference lookup, geometry/mesh preparation, solver time, retries and caching.

For a simple equal-cost example, total work is approximately
`N * prediction_cost + (1 - coverage) * N * reference_cost + overhead`.
If inference/overhead were negligible, 90% coverage would suggest an idealized 10x
speedup. This is **not measured project performance**: referred cases can cost more,
meshes are shared per geometry, and fully/partially retained polars change the cost.
Track wall time and CPU/GPU resource consumption, not just the number of predictions.

## Exploratory Calibration Protocol

The exploratory study fixes the selective-floor Cdp ensemble and calibrates referral
thresholds, not surrogate weights. It is explicitly developmental: the source
evaluation folds have already informed model choices, so a new split of these rows
does not become a fresh blind benchmark or establish calibrated confidence.

- Split each original evaluation fold's sorted geometry IDs once, using RNG seed
  `20261105 + fold_id`: the first half is calibration, the remainder audit. This gives
  95 calibration geometries per fold and 96/96/95 audit geometries. Preserve the
  original surrogate fit/stopping partitions and keep both new groups outside them.
- Calibrate independently for each fixed fold ensemble. Do not pool calibration
  examples across folds: other fold models were trained on some audit geometries.
- Compare raw log-Cd spread, the fixed geometry-support distance, and their maximum
  calibration-percentile score. Fit empirical score distributions on eligible
  calibration inputs only; do not rerank audit inputs. For the combined rule, both
  native score components must lie inside their closed calibration min/max intervals
  before percentile transformation; values outside require referral. This conservative
  support guard is additional to the native methods' fixed cutoff and numerical rules.
- Use the approved exploratory Cd relative-error bands 5%, 10%, and 20%. Separately
  examine empirical retained over-budget fractions capped at 5% and 10% during
  calibration. These two quantities are not interchangeable, and neither is an
  approved operational limit or a confidence level.
- Evaluate all 21 row-weighted calibration quantiles `0, .05, ..., 1`, using the
  `lower` interpolation rule on nonclipped calibration rows. Fit CDFs on those same
  eligible rows, without filtering by true error. Retain ties and always refer
  numerical clipping. Choose the largest calibration coverage meeting the
  empirical risk cap and retaining at least 20 distinct calibration geometries.
  This minimum support is an experimental safeguard, not a statistical guarantee.
  Break equal-coverage ties with the lower threshold. Evaluate every candidate:
  conditional retained risk need not be monotone in the threshold. If no threshold
  qualifies, refer all audit requests; do not invent a fallback.
- Freeze each threshold before reading audit errors. Report all three score methods,
  three error bands, and two risk caps for every fold, including empty/no-policy
  outcomes. Do not choose a winning method or threshold from the audit results.
- Compare retained audit errors against the no-referral baseline on those same audit
  rows, not against a different full-population denominator. Also retain full-row
  metrics, FP/FN counts, row- and geometry-level coverage, and Cl/Cm error diagnostics.
  Report `FP / (FP + TN)` separately from the unnecessary-referral share
  `FP / (TP + FP)`; report per-geometry risk concentration without changing the
  row-weighted selection objective. Undefined denominators remain undefined.

This is point-level approximation-error research. It does not qualify complete
polars, design-ranking decisions, multi-target budgets, or formal conditional-risk
guarantees. No primary model fitting, original validation/test scoring, solver runs,
or production/default changes are part of it. Computational tests and the calibration
study run on cloud CPU first, with source, input, and partition provenance retained.

### Findings And Limits

The frozen cloud-CPU experiment completed with 110 passing tests, no surrogate
retraining, and no solver runs. It retained all 54 fold/method/error-band/risk-cap
outcomes, including policies that referred every audit request.

| Cd error band | Policies with a supported calibration threshold | Separate audit outcome |
|---|---:|---|
| 5% | 0 of 18 | No threshold met the calibration cap/support requirements |
| 10% | 0 of 18 | No threshold met the calibration cap/support requirements |
| 20% | 13 of 18 | 12 of the 13 selected policies exceeded their calibration risk cap |

For the 20% error band and 10% empirical calibration-risk cap, the selected rules
retained approximately 89-96% of audit rows, but the retained over-budget fraction
was 10.26-13.14%. The lone selected policy with an audit risk below its cap is not
chosen as a winner after inspecting the audit. Empty retention has undefined risk,
not a successful zero-risk result. Per-geometry and full/partial polar diagnostics
remain important even when a point-level average looks acceptable.

These findings do not prove that selective screening is ineffective. They show that
the tested global thresholds on disagreement and geometry distance are insufficient
to support the requested exploratory error/risk combinations consistently. A later
study should investigate richer prediction-time error signals, including operating
conditions and geometry/flow interactions, rather than relaxing caps to label this
run successful. It must again reserve calibration and audit groups and evaluate the
specific fixed surrogate that will be used; thresholds cannot be assumed transferable
to different weights or a final refitted ensemble. No production policy is qualified.

Evidence is stored under `results/kaggle/referral-calibration-dev-v1/`, from the private
[`airfoil-exploratory-referral-calibration`](https://www.kaggle.com/code/purplray/airfoil-exploratory-referral-calibration)
kernel. Its source SHA256 is
`795c18af7ea300def7c6e8167357bde67e346638287a5e5102d9bc1631660003`.
The archived frozen plan, partitions, calibration-only CDFs, candidates, selected
policies, full audit rows, and metric tables preserve the complete development result.

To reproduce the same fixed study in a prepared cloud CPU environment:

```bash
python -m src.training.referral_calibration \
  --selective-run <completed-selective-run-directory> \
  --polars <airfoil_polars.csv> --split configs/frozen_split.json \
  --geometry-coverage <geometry_coverage.csv> \
  --output-dir <fresh-output-directory>
```

## Conditional-Risk Follow-Up Protocol

This experiment tests one fixed learned error score, not a new surrogate or an
approved confidence model. The hypothesis is that disagreement and geometry distance
alone miss systematic bias tied to operating conditions and geometry/flow interactions.
Previously inspected audit data remain developmental evidence; this follow-up does
not restore a blind benchmark or authorize deployment.

- Preserve the previous audit geometry IDs exactly. In each fixed surrogate fold,
  take the same seed-`20261105 + fold_id` permutation: first 48 geometries fit the
  risk estimator, next 47 calibrate thresholds, and the remaining 96/96/95 are audit.
  Do not reshuffle the original calibration subset. Compare the audit IDs and row
  hashes with the previous protocol. All three groups remain outside that surrogate's
  original fit/stopping partitions.
- Use one fixed `HistGradientBoostingClassifier` per fold and Cd-error band, at most
  nine small cloud-CPU fits. The target is whether the frozen surrogate's Cd relative
  error exceeds 5%, 10%, or 20%, using risk-fit labels only. Use `max_iter=100`,
  `max_leaf_nodes=15`, `learning_rate=0.05`, `l2_regularization=1`,
  `min_samples_leaf=200`, `early_stopping=False`, and `random_state=20261105 + fold_id`.
  No tuning, audit-derived early stopping, or surrogate refitting is permitted.
- Freeze prediction-time features: Alpha, sin(Alpha), abs(Alpha), log(Re), Ncrit;
  the eight existing scalar geometry descriptors; predicted Cl/log(Cd)/Cm; raw
  log-Cd disagreement; geometry-support distance and outside-feature count. Do not
  use geometry IDs, true coefficients, prior errors, or an error blacklist as inputs.
  Tree interactions can model geometry/flow dependence without manually selecting
  favorable regions after audit. A predicted probability is a risk score, not a
  calibrated confidence percentage.
- Read descriptors from the fingerprinted processed geometry table, not an incomplete
  coverage table. Freeze float64 feature order, degree-based angle transformation,
  natural logs, and the existing physical ensemble convention. The support distance
  remains the fixed broad-floor/reflected-fit proxy, not a newly measured selective
  model confidence distance; verify its existing checksum and record that limitation.
- Exclude hard-clipped rows from risk fitting and threshold calibration, and always
  refer them. If the risk-fit target has only one class, record a constant-score
  fallback explicitly rather than claiming a classifier was trained. Preserve raw
  class counts and software/model provenance. Empty eligible risk-fit data produce
  no learned policy and all referrals, not automatic acceptance of a constant score.
- Recalibrate all three previous heuristic methods on the same 47 threshold-calibration
  geometries for a fair control. Fit heuristic CDFs on those eligible calibration
  inputs only. Freeze learned-score thresholds with the same 21 lower quantiles,
  5%/10% empirical risk caps, minimum 20 calibration geometries, and no-policy behavior.
  Never pool fitting or threshold-calibration examples across fixed surrogate folds.
- Persist partitions and the plan before risk fitting, then risk models and every
  threshold before audit evaluation. Report all 72 fold/method/band/cap outcomes,
  including all-referral outcomes; no winning model or method is selected from audit.
  Compare full and retained audit errors, false accepts/referrals, complete/partial
  polar coverage, per-geometry risk concentration, and risk-score discrimination.
  Report per-phase prevalence and positive-bearing geometries; audit ROC/PR scores,
  Brier/log loss, and ten fixed probability-bin observed versus predicted exceedance
  rates. Any endpoint clipping for log loss is purely numerical and does not change
  risk scores, thresholds, or coefficient predictions.

Only the risk estimator is fitted, on cloud. Its scores and thresholds are specific
to the frozen surrogate ensemble. Limited geometry diversity, correlated operating
points, class imbalance, model extrapolation, and small calibration support constrain
interpretation. A failed audit is reported rather than hidden or repaired by changing
budgets. Solver runs, original canonical validation/test scoring, surrogate/default
changes, and operational confidence qualification are outside this experiment.

### Conditional-Risk Findings

The private cloud-CPU run completed with 176 passing tests and nine fitted risk
estimators. It verified the unchanged audit geometry/row identities and evaluated
all 72 policies. The source SHA256 was
`a48d0ffbf845fd044d1b05884a439e12e4e5b5c0394acd27ad5812cc3886fb7c`.
No aerodynamic surrogate was retrained and no solver ran. The study itself took
about 66 seconds on a four-CPU cloud worker configured for two threads; this is
experiment runtime, not a measured surrogate-versus-CFD speedup.

The learned score found seven supported calibration thresholds; five remained
within their empirical cap on the separate audit geometries and two exceeded it.
The three matched heuristic controls found thirteen thresholds, with one within
the audit cap and twelve exceeding it. These are descriptive counts of related
policies, not independent trials, a statistical superiority claim, or a selection
of a winning production method.

The clearest useful region was the exploratory **20% Cd-error band**, targeting
no more than **5% retained exceedances** empirically during calibration:

| Fold | Audit point coverage | Retained fraction exceeding 20% Cd error | Retained Cd RMSE | Audit cap outcome |
|---|---:|---:|---:|---|
| 0 | 36.28% | 3.43% | 0.003033 | Within 5% |
| 1 | 44.75% | 4.78% | 0.002719 | Within 5% |
| 2 | 47.24% | 5.32% | 0.003226 | Exceeds 5% |

No policy met the calibration requirements for the 5% Cd-error band. For the
10% Cd-error band, only fold 2's learned rule under the 10% risk cap met the
calibration requirements:
it retained **4.49%** of audit points, with **9.89%** exceeding that error band.
This very limited coverage is not a dependable broadly useful solution to tighter
accuracy requirements. Empty/no-policy outcomes remain in the tables.

For the 20% band and 10% risk cap, learned audit coverage was 81.51%, 95.37%, and
86.92%, with retained exceedance fractions 9.06%, 12.72%, and 9.82%. The fold-1
failure is preserved rather than hidden by averaging or selecting a different cap.

Important limitations remain:

- The 20%-band/5%-cap learned rules retain points from many geometries, but **zero
  complete sampled airfoil polars** in all three audit folds. Point coverage is not the
  number of airfoils needing no reference evaluation or meshing.
- Geometry-level risk can be much worse than the row-weighted result. Fold 1 has
  an individual geometry with all its retained points over budget, despite the
  aggregate retained exceedance fraction being 4.78%.
- Scores are not calibrated probabilities. For example, fold 2's 20%-error model
  assigns mean risk 3.80% in the lowest score bin, but the observed exceedance rate
  there is 8.05%. Threshold calibration does not turn the score itself into confidence.
- Between 10,778 and 20,861 audit rows per fold are outside at least one risk-fit
  feature range. This flag is recorded, not silently certified by a low score or
  automatically excluded after observing errors.
- All audit geometries were previously inspected during development. Further
  geometry/family-held-out qualification, multi-target/design-decision budgets, and
  end-to-end cost measurement remain necessary.

The result supports continuing the selective-screening approach, but not deployment
of a trusted automatic router. The next research question is how to obtain useful
coverage while controlling errors at the geometry/operating-region level, with a
fresh qualification set and reference uncertainty accounted for. Do not loosen the
completed experiment's caps or choose favorable folds to claim success.

Evidence is under `results/kaggle/conditional-risk-dev-v1/`, from
[`airfoil-conditional-risk-dev`](https://www.kaggle.com/code/purplray/airfoil-conditional-risk-dev).
The saved risk-model bundles, score NPZs, frozen partitions/CDFs/thresholds,
calibration candidates, all audit rows, probability-bin diagnostics, and artifact
hashes are retained. Runtime tests include one small real cloud-only classifier
roundtrip test; the nine study fits are separate. No local computational validation
or fitting was used.

Reproduce the fixed exploratory study on cloud CPU using:

```bash
python -m src.training.conditional_risk \
  --selective-run <completed-selective-run-directory> \
  --polars <airfoil_polars.csv> --geometry <airfoil_geometry.csv> \
  --split configs/frozen_split.json --geometry-coverage <geometry_coverage.csv> \
  --output-dir <fresh-output-directory>
```

## Request-Region Diagnostic Protocol

The next diagnostic reuses the saved conditional-risk audit predictions and policies.
It does not refit risk models, recalibrate thresholds, or create a favorable airfoil
blacklist. Its purpose is to distinguish point-level improvements from complete
analysis requests that still need reference evaluation.

- Define a sampled request region as geometry ID, exact Re, exact Ncrit, and one
  fixed angle band: `Alpha <= -10`, `-10 < Alpha <= 0`, `0 < Alpha <= 10`, or
  `Alpha > 10`, in degrees. These bands are not measured stall boundaries.
- Also inspect complete sampled polars grouped by geometry/Re/Ncrit, and complete
  geometries across all their available operating conditions. Retain all audit
  points, including fully referred and partially retained groups.
- Report every one of the 72 frozen policies: point errors/referral confusion,
  full/partial/no retained regions, over-budget fractions and worst errors within
  retained groups, operating-condition concentration, and risk-fit extrapolation.
  Compare with the no-referral baseline on those same audit rows.
- Count request groups still requiring reference evaluation as a cost proxy, not a
  measured CFD speedup. Mesh/setup sharing and expensive referred cases can prevent
  point coverage from translating directly into computational savings.
- Authenticate the saved inputs against their recorded hashes. No original canonical
  validation/test scoring, numerical clipping removal, new solver work, or production
  policy qualification is involved.

Any subsequent complete-region safeguard requires a separate frozen design and
calibration-only selection before its audit evaluation. The diagnostic's errors
must not be used to pick which audit regions to retain.

### Diagnostic Findings

The cloud review passed 148 tests and reused all 72 frozen policies on 271,421
audit points across 287 geometries. No fitting or threshold changes occurred.
For the learned 20%-Cd-error/5%-risk-cap rules:

| Fold | Fully retained sampled angle regions | Regions containing any over-budget point | Fully retained sampled polars | Polars still requiring reference requests |
|---|---:|---:|---:|---:|
| 0 | 445 | 54 | 33 of 957 | 924 |
| 1 | 422 | 62 | 0 of 950 | 950 |
| 2 | 408 | 55 | 20 of 951 | 931 |

The 36-47% point coverage therefore does not mean a comparable reduction in complete
analysis requests. Partially retained regions remain in the diagnostic, including
errors at both retained and referred points. The reference-request counts are cost
proxies, not measured CFD runtime or successful complete-region qualification.

### Frozen Complete-Region Safeguard

One follow-up changes the unit of the research routing decision from a point to a
complete sampled request region. It reuses the fixed learned scores and the same
47 threshold-calibration geometries; no aerodynamic or risk model is retrained.

- Keep the existing region keys and angle bands exactly. The region score is the
  **maximum frozen learned risk score over every requested sampled point**. Any
  numerical hard-referral point forces referral of the whole region. Do not add an
  audit-selected exception, blacklist, or new extrapolation cutoff.
- Define an over-budget region as one containing **any** point beyond its 5%, 10%,
  or 20% Cd-error band. This is a stricter, explicitly different target from average
  row risk; the 5%/10% caps now describe fractions of retained complete regions.
- Generate the same 21 fixed lower score quantiles, weighted equally by eligible
  calibration region rather than row. Choose the maximum number of retained
  calibration regions meeting the empirical group-risk cap and retaining at least
  20 distinct calibration geometries; break ties with the lower threshold. Evaluate
  all candidates, preserve ties, and refer all regions if no threshold qualifies.
- Freeze thresholds before audit scoring. Report every one of the 18
  fold/error-band/cap outcomes and compare with the already frozen learned point
  policies on identical audit points. Do not select a winner from audit results.
- Report complete, partial, and referred regions under the point control, and
  complete-or-referred regions under the safeguard. Retain full-row baselines,
  point and group confusion metrics, retained point errors, geometry/polar coverage,
  and reference-request counts. Undefined risk at empty retention is not a pass.

The max-score rule is input/prediction-only at application time, but it is not a
guarantee of worst-case error over unobserved conditions. Region membership means
all available samples, not continuous Alpha coverage. Region/polar correlations
and previously inspected development audits constrain interpretation. A failed
group audit will be reported without relaxing budgets or the support requirement.

### Complete-Region Results And Decision Boundary

The cloud run passed **203 tests** and evaluated all **18** frozen policies without
model fitting or solver runs. Sixteen configurations had no supported calibration
threshold. Only the 20%-Cd-error band with a 10% empirical region-risk cap selected
thresholds in folds 0 and 1; fold 2 referred every request.

| Fold | Complete sampled regions retained | Regions containing any over-budget point | Retained-region exceedance fraction | Point coverage | Retained-point exceedance fraction |
|---|---:|---:|---:|---:|---:|
| 0 | 340 of 3,333 | 31 | 9.12% | 11.17% | 1.48% |
| 1 | 356 of 3,240 | 48 | 13.48%, above the 10% cap | 14.30% | 3.10% |
| 2 | 0 of 3,212 | 0 | Undefined | 0% | Undefined |

The guard eliminates partially retained **regions**, not partially retained polars
or geometries. Fold 0 retains 21 complete sampled polars of 957, with two containing
an over-budget point; fold 1 retains none of 950. No complete geometry is retained
under any of the 18 configurations. These outcomes do not justify a general trusted
whole-polar replacement workflow. Unsupported fixed-grid thresholds also do not
prove that every possible selector is impossible.

The point control retains far more rows but more contaminated complete regions.
Comparisons must use the matched 20%-band/10%-cap point controls, not the earlier
5%-cap rows. Group-level any-point risk and row-average risk are different targets;
passing one is not passing the other. All no-policy and failing audit outcomes are
retained under `results/kaggle/complete-region-guard-v1/region-referral/`, with frozen
input copies, threshold candidates, selected policies, and artifact hashes.

The evidence currently supports further **pointwise shortlist-screening research**,
with explicit reference confirmation of finalists, rather than claiming confidence
for complete operating-range analyses. Operational qualification now needs user
requirements: the request type, intended Alpha/Re/Mach and geometry domain, priority
outputs or design objective, and acceptable absolute/relative errors and referral
risks. The exploratory bands are not substitutes for those decisions.

The calibration itself took about 64 seconds on cloud CPU. Reference-request counts
are only cost proxies; there is no matched solver runtime or measured end-to-end
speedup. No further model capacity, source-coordinate correction, budget relaxation,
or production promotion was selected from these audit results.

## Screening And Shortlist Demonstration

The first screening demo uses existing reference-backed development predictions;
it does not qualify new airfoils or run simulations. Its task is to retain promising
airfoils for reference checking, not replace a complete aerodynamic analysis.

- Primary query: **Re200000, Ncrit9, Alpha5 degrees**. Also report the prespecified
  Alpha4 and Alpha6 cases; no case is chosen afterward because it looks better.
  Require exact input-condition matches and at least 20 available airfoil IDs per
  fold/query. Preserve missing-reference IDs and unsupported query cells. Do not
  interpolate, round conditions, substitute Ncrit1 data, or choose by label values.
- Keep the same 96/96/95 audit-geometry pools and rank **within each fold/query**.
  Do not combine predictions from different fold ensembles into one leaderboard.
  This is repeated-development evidence, not a fresh independent benchmark.
- Rank by the saved physical ensemble's signed `predicted_Cl / predicted_Cd`, with
  positive finite Cd. Keep negative lift as a signed score rather than dropping
  potential false negatives. Invalid numerical evidence stops that cell; it is not
  silently clipped. Exact selection ties use geometry ID, and boundary ties are reported.
- Freeze **k=5**, reference-review budget **B=10**, and contender window **M=20**.
  Compare surrogate top five (`S5`), surrogate top ten (`S10`), and a risk-prioritized
  review set (`R10`). `R10` contains `S5` plus five candidates from predicted ranks
  6-20, prioritized by hard-referral flag, risk-fit extrapolation flag, descending
  saved 20%-Cd-exceedance score, descending raw log-Cd spread, then geometry ID.
  The score is not calibrated confidence or L/D uncertainty. No error-band cutoff
  is adopted as an operational acceptance threshold.
- Every unselected or flagged candidate remains in the ledger as unresolved, not
  an unsuitable design. A limited contender window can miss severely underestimated
  winners; that failure must be measured, not hidden. Uncertain candidates outside
  the budget remain deferred for possible reference evaluation.
- Load only input/prediction/diagnostic columns before freezing pool and shortlist
  IDs, rules and hashes. Reveal reference coefficients only afterward, joined by
  exact row identities and canonical positions. Reference top five is the explicit
  positive class for this demo, not a statement of general design suitability.
- Report recall/precision/FP/FN for reference top five, reference-best capture,
  full-pool rank correlation and score ties, and regret of the best five reference
  candidates recovered by each frozen set. `S10` is the budget-matched control:
  increasing review count alone must not be credited to uncertainty awareness.
- Count the initial reference reviews and unreviewed requests as workload proxies,
  not permanent simulation savings: deferred candidates may still need evaluation.
  Saved predictions are reused, so loading/ranking/reference-evaluation times are
  not inference or CFD speedups. Produce complete candidate, shortlist,
  deferred-review, and evaluation tables for every supported cell, including poor
  outcomes.

Cl and Cm remain visible as diagnostics, but no structural, moment, stall, or
application-specific constraints are silently invented. The reference data are the
existing dataset labels, not newly certified CFD truth. No model retraining, risk
recalibration, original canonical holdout scoring, source-data edits, or automatic
solver authorization is part of this cloud-first demonstration.

### Screening Results And Named Shortlists

The cloud CPU demonstration passed 123 tests and evaluated all nine predeclared
queries, with 779 matched query rows spanning 277 of the 287 audit geometries.
Unavailable exact-query records remain explicitly listed, not relabeled as poor
airfoils. The source snapshot is
`0a8792e1ee66665b818a59c780bff99c05f672597de50e1857232ec5f389cea3`.
All candidate pools and memberships were saved and hashed before reference values
were joined. No inference, training, risk recalibration, or simulation was performed.

Reference top-five retrieval across all queries:

| Fold / Alpha | Matched airfoils | S5: five predicted leaders | S10: ten predicted leaders | R10: risk-prioritized ten |
|---|---:|---:|---:|---:|
| 0 / 4 degrees | 90 | 5/5 | 5/5 | 5/5 |
| 0 / **5 degrees** | 85 | 5/5 | 5/5 | 5/5 |
| 0 / 6 degrees | 84 | 4/5 | 4/5 | 4/5 |
| 1 / 4 degrees | 91 | 3/5 | 4/5 | 4/5 |
| 1 / **5 degrees** | 85 | 2/5 | 3/5 | 2/5 |
| 1 / 6 degrees | 84 | 2/5 | 3/5 | 2/5 |
| 2 / 4 degrees | 88 | 4/5 | 5/5 | 4/5 |
| 2 / **5 degrees** | 88 | 4/5 | 5/5 | 4/5 |
| 2 / 6 degrees | 84 | 4/5 | 5/5 | 4/5 |

At the matched ten-review budget, R10 ties S10 in four queries and has lower top-five
recall in five; it is never better here. Cd-exceedance risk is not L/D or ranking
uncertainty. The result supports a transparent screening-and-reference-check process,
but not automatic adoption of this risk-priority heuristic. No winning fold, query,
or method is selected for deployment from these observations.

The primary-case **S5 lists below are in predicted order**. Values are signed Cl/Cd
at **Re200000, Ncrit9, Alpha5 degrees**, within each separate fold's matched pool.
Reference values were revealed after selection. These are not a cross-fold leaderboard
or generally optimal airfoils.

| Pool / predicted rank | Airfoil | Predicted L/D | Cached reference L/D | Risk-fit range flag |
|---|---|---:|---:|---|
| 0 / 1 | MH 116 | 88.52 | 87.30 | No |
| 0 / 2 | GOE 803 (Hacklinger) | 87.80 | 86.85 | Yes |
| 0 / 3 | Eppler 67 | 86.85 | 85.65 | No |
| 0 / 4 | MH 114 | 86.08 | 89.21 | No |
| 0 / 5 | S4062-095-87 | 85.70 | 85.23 | No |
| 1 / 1 | HAM-STD HS1-712 | 93.87 | 77.45 | No |
| 1 / 2 | Eppler 66 | 89.12 | 91.72 | No |
| 1 / 3 | Eppler 393 | 87.33 | 77.91 | No |
| 1 / 4 | FX60-100, smoothed | 85.35 | 84.14 | Yes |
| 1 / 5 | GOE 439 | 84.61 | 78.24 | No |
| 2 / 1 | Eppler 58 | 88.87 | 90.96 | No |
| 2 / 2 | GOE 500 | 88.68 | 91.55 | No |
| 2 / 3 | GOE 610 B | 85.71 | 83.11 | No |
| 2 / 4 | S1210 | 84.24 | 85.60 | No |
| 2 / 5 | GOE 123 | 83.36 | 89.04 | No |

A range flag denotes an input outside the risk estimator's fit-feature ranges;
absence of the flag does not certify accuracy. All estimates remain subject to
appropriate reference review. For example, the primary fold-1 lists miss Eppler 62
and GM15 (smoothed), including the pool's reference-best score. The fixed contender
window cannot recover a severely underestimated winner outside it. Do not widen the
window after seeing these labels and report that as the original experiment.

The primary cases require 5 initial reviews for S5 or 10 for S10/R10, rather than
85, 85, or 88 exhaustive matched-pool lookups. Unrequested/deferred cases are not
permanently eliminated. Observed saved-data ranking/freezing took approximately
0.43 seconds; total authenticated loading and reference evaluation took about
10 seconds. Neither number is surrogate inference time or a measured solver speedup.

Artifacts are in `results/kaggle/screening-shortlist-demo-v1/screening-shortlist/`:
`candidates.csv` retains every matched candidate, `shortlists.json` preserves all
S5/S10/R10 lists, `deferred_review.csv` keeps unresolved reviews, and
`reference_confirmed_shortlist.csv` lists the best five cached-label candidates
within each frozen review set. Such a recovered list can still miss the pool's true
top five. `evaluation.csv`, the pre-reference freeze receipt, and artifact hashes
retain all 27 outcomes.

Run the fixed demo in a prepared cloud CPU environment:

```bash
python -m src.training.screening_shortlist \
  --conditional-run <completed-conditional-risk-directory> \
  --output-dir <fresh-output-directory>
```

## Live Screening Timing Protocol

The follow-up executes the saved selective-floor models rather than ranking cached
predictions. It keeps the same nine exact queries, audit pools, signed L/D ranking,
and S5/S10 review budgets. Risk-prioritized R10 is not adopted or recalibrated: its
cached Cd-risk score did not improve same-budget retrieval in the demonstration.

- Authenticate the selective manifest, processed geometry table, and all nine model
  files against the completed study and its independent verification receipt before
  deserialization. Pin the model receipt itself to a trusted, out-of-band SHA256;
  its self-declared hashes are not a trust anchor. Preserve fitted scalers; use
  portable NumPy inference without PyTorch, model fitting, solver runs, or scoring
  the original canonical holdouts.
- Reassemble the 113 geometry/flow features for each matched query. Check every raw
  member before inverse transformation; saturation or invalid values abort the
  report rather than clipping predictions or dropping candidates. Persist live
  candidates, all deferred candidates, and both shortlists before reading labels.
- Measure the first call for each query, five warm batched screening repetitions,
  and three one-at-a-time inference repetitions. Report individual timing samples,
  medians, throughput, thread settings, and batch/pointwise agreement. The warm
  screening path includes feature assembly, all three members, decoding, and ranking.
  Both inference-only timers exclude request-frame construction; later queries in
  the same fold reuse already-warm models, not a cold runtime.
- After selection is frozen, measure exhaustive and top-ten exact in-memory reference
  lookups on the same queries. Report CSV loading/indexing separately. Keep all
  S5/S10 retrieval outcomes and require live rankings to match the earlier demo;
  numerical equivalence is checked using the established replay tolerances.
- Report screening-plus-lookup cost, not just neural-network time. A hypothetical
  equal-cost reference break-even is `screening_seconds / (pool_size - 10)` per
  avoided initial reference request. It is not a solver measurement and assumes
  that deferred candidates do not require later work.

Execution is cloud CPU first. Raw-coordinate normalization/descriptor generation,
meshing, simulations, network latency, and cold filesystem/process startup remain
outside this bounded benchmark. Cached references can be faster than surrogate
screening; any such result must be reported. No measured CFD speedup, new-airfoil
qualification, calibrated confidence, or production promotion follows from it.

### Live Screening Timing Results

The completed cloud CPU benchmark passed **450 scoped tests**, with 34 fitting tests
deselected. All nine live rankings and S5/S10 memberships matched the cached-data
demonstration across **779 exact-query requests**. The nine saved models were loaded
without warnings or PyTorch; no model optimization, simulation, or original canonical
holdout evaluation occurred. This is execution and portability evidence, not a new
accuracy improvement or qualification of the experimental weights for production.

Primary-query timings at Re200000, Ncrit9, Alpha5 degrees are medians of five warm
repetitions, except pointwise inference, which uses three:

| Separate pool | Airfoils | Batch inference | Pointwise inference | Screening including feature assembly/ranking | Screening plus ten cached lookups | Exhaustive cached lookup |
|---|---:|---:|---:|---:|---:|---:|
| Fold 0 | 85 | 11.39 ms | 190.54 ms | 29.87 ms | 34.39 ms | 4.72 ms |
| Fold 1 | 85 | 11.32 ms | 187.20 ms | 29.63 ms | 34.17 ms | 4.74 ms |
| Fold 2 | 88 | 12.23 ms | 190.93 ms | 30.53 ms | 35.10 ms | 4.99 ms |

All three ensemble members and coefficient decoding are included in inference;
neither inference-only timer includes construction of the request DataFrames. Across
all nine queries, batching was **15.5-16.7 times faster** than individual model calls,
with approximately **7,200-7,500 operating-point predictions per second**. The largest
point/batch coefficient difference was about `6.36e-7`, within the existing replay
tolerances, and all ranks were unchanged. This is one four-CPU worker with two
OpenBLAS/OpenMP threads, NumPy 2.1.3, pandas 2.3.3, and Python 3.13.18; the repetitions
are not independent hardware or workload replications.

**Matching cached reference data were faster than surrogate-plus-lookup screening
in every query.** They should be reused directly when appropriate. This does not
contradict fast surrogate inference: inference is useful when suitable references
are absent or reference evaluation is expensive, but that advantage has not been
timed against XFOIL, CFD, experimental work, or a new-airfoil validation task here.

The primary S10 lists still recover 5/5, 3/5, and 5/5 of the respective reference
top-five sets. Faster execution did not correct the ranking misses. Unselected
candidates remain deferred, and final reference confirmation remains mandatory.

Startup and audit overhead are reported separately: authenticating/loading the
development source took **7.64 s**, hashing/loading all nine model files **0.85 s**,
and loading/indexing the cached reference CSV **1.57 s**. The approximately **19.1 s**
benchmark runtime also includes repetitions and artifact evaluation; it is not the
latency of a warm screening request. Neither process startup nor raw geometry
normalization, descriptor calculation, network transfers, meshing, or solver work
is measured by the warm table.

The hypothetical equal-cost initial-reference break-even is approximately
**0.38-0.41 ms per avoided candidate** across these queries. It assumes the same
fixed review budget, identical per-candidate reference costs, and no later deferred
reviews. It is not an achieved speedup or a recommendation to omit required checks.

Artifacts are under `results/kaggle/screening-live-benchmark-v3/`, from version 3 of
[`airfoil-live-screening-timing-benchmark`](https://www.kaggle.com/code/purplray/airfoil-live-screening-timing-benchmark).
The execution source SHA256 is
`9cbd555fe92f7850ed3570a64e7338751dfd64bd1a01c5e9b9f00b08579818c8`.
The first full-suite attempt timed out before model work; the second exposed four
test-fixture create-only-file mistakes. Both failed-run logs remain preserved.
The scoped pass does not claim that the entire repository suite completed.

Reproduce the fixed benchmark in a prepared cloud environment using trusted model
verification evidence, not an arbitrary receipt accompanying an untrusted pickle:

```bash
python -m src.training.screening_benchmark \
  --conditional-run <completed-conditional-risk-directory> \
  --selective-run <verified-selective-run-directory> \
  --geometry <airfoil_geometry.csv> \
  --model-receipt <verified-models.json> \
  --model-receipt-sha256 <independently-trusted-receipt-sha256> \
  --output-dir <fresh-output-directory>
```

## Computational cost of published solvers and the pinned model

| Implementation and timed work | Hardware in the source | Reported time | Reported energy |
|---|---|---:|---|
| PEC frozen CPU Huber model, Cl/Cd/Cm together for 116,484 prepared test rows | CPU-only Kaggle worker, CPU model and thread count unrecorded | 4.72646 s total, 40.58 µs/row amortized | Unmetered |
| XFOIL, one operating point and a separate 100,000-analysis workload | AMD Ryzen 7 5800H laptop CPU | 73 ms for one, 42 min for 100,000 | Unreported |
| AirfRANS, one converged steady viscous 2D RANS field, approximately 250,000–300,000 mesh cells | 16 allocated cores of an AMD Ryzen Threadripper 3960X | About 25 min/case, or 6.7 allocated core-hours | Unreported |
| OP2 Airfoil, 1,000 inviscid Euler time-marching iterations on a 1.5-million-edge mesh | Dual 2.4 GHz Intel Westmere node, MPI | About 45 s | About 4.3 kJ (1.2 Wh) above standby |

The pinned timing covers one call on prepared features, with the same timer repeated for each output in the receipt. It excludes raw geometry preparation, model loading, and the user interface. Offline fitting took 952.1 s on the project CPU worker. The distributed arrays occupy 153,959 bytes on disk. Peak process RAM and electrical power were unrecorded. [Test timing receipt](../configs/accuracy_baseline/test_metrics.csv) · [Training run](../configs/accuracy_baseline/run.json)

The XFOIL measurements come from a published benchmark. The NASA archive provides XFOIL-associated coefficient labels. Its archived polar rows lack comparable runtime, machine, or energy measurements. The generator's 0.35 s sleep precedes its XFOIL call. [Sharpe and Hansman, §4.3, Table 4](https://arxiv.org/html/2503.16323v1#S4.T4) · [NASA generator](https://github.com/nasa/airfoil-learning/blob/f211e62fab6be125657d49c58fdce1bdeb0d12a8/generate_xfoil/Step2_XfoilScrapedData.py#L134-L153)

AirfRANS solves for flow fields around four- and five-digit NACA sections at Re 2–6 million. OP2 measures the integrated electrical cost of its Euler time-marching loop and subtracts the node's 116 W standby draw. The OP2 values above are approximate readings from the first time/energy bar pair in Figure 14(a). Mesh preparation, physical fidelity, outputs, workload size and hardware differ across these studies. A project-specific solver speedup or electrical saving requires a matched workload and a common measurement boundary. [Bonnet et al., §3 and Table 4](https://arxiv.org/pdf/2212.07564#page=9) · [Mudalige et al., §6.4, Figure 14(a)](https://warwick.ac.uk/fac/sci/dcs/people/gihan_mudalige/parco-final-op2.pdf#page=19)

## Reproduce The Offline Analysis

Run computational validation on cloud first. The analyzer uses saved arrays and
does not fit models, run solvers, rescore canonical holdouts, or modify old artifacts:

```bash
python -m src.training.reliability_analysis \
  --broad-run <completed-broad-run-directory> \
  --selective-run <completed-selective-run-directory> \
  --polars <airfoil_polars.csv> --split configs/frozen_split.json \
  --geometry-coverage <geometry_coverage.csv> \
  --output-dir <fresh-output-directory>
```

The completed review is at `results/reliability-review/current-oof-20261105/`:
`analysis.json`, `full_row_summary.csv`, `per_geometry.csv`,
`geometry_comparisons.csv`, `risk_coverage.csv`, and `illustrative_sensitivity.csv`.
It validates row/fold identities, numeric arrays, modes, and repeated-control
equivalence. Geometry support is optional; its fixed table and checksum are recorded.
The persistence table above is derived from per-configuration Cd-RMSE ranks and the
input-only geometry coverage table, not used as a referral feature.

Historical evidence remains at:

- `results/kaggle/controlled-study-v2/experiments/v2/20261019T115249707139Z/`
- `results/kaggle/cdp-study-v3/experiments/v2/20261020T104928953059Z/`
- `results/kaggle/fold-study-v1/experiments/v2/20261026T182641468688Z/`
- `results/kaggle/input-scaling-v1/experiments/v2/20261028T124731457567Z/`
- `results/kaggle/selective-scaling-v1/experiments/v2/20261029T134426839881Z/`

Run logs, failed-run evidence, weights, frozen gates, and verification receipts are
preserved. Detailed chronology is in the [archive](archive/README.md), not README.
