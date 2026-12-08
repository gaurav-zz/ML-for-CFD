# Bounded Screening Validation Report

## Executive Result

The bounded assessment is complete against the existing, repeatedly inspected
geometry-held-out development predictions. **The model is not ready for ungated
prediction acceptance or automatic solver routing.** This report does not establish
unseen-airfoil accuracy, calibrated confidence, engineering safety, or CFD savings.

The selective-floor candidate meets all three research coefficient budgets on
**41.50% of 538,380 OOF rows**. At the primary exact condition, Re200000/Ncrit9/Alpha5,
the joint source-label pass rate is **48.94% over 519 available geometries**.
These are observed agreements with XFOIL-associated source labels, not probabilities
that a new prediction is correct.

This does not require every future surrogate prediction to pass. The intended
selective workflow can refer uncertain cases. Its reliability target applies to
the **accepted subset**, while coverage and remaining reference work must be
reported alongside it. No prediction-time gate has been qualified under these
new joint budgets, so the current assessment cannot identify that reliable subset.

## Frozen Scope

- Profile: [`configs/bounded_screening_v1.json`](../configs/bounded_screening_v1.json).
- Profile SHA256: `2a14e4df2627ddbc06c08b465ef2469525f951935e4b8f30d47035cbc524ae36`.
- Population: all 538,380 OOF rows over 572 canonical-training geometries.
- Comparisons: paired standard-Cdp control and selective-floor candidate; neither
  was refitted or selected from these new pass-rate plots.
- Original canonical validation/test predictions were not scored in this audit.
- Sources: NASA/AirfoilTools XFOIL-associated labels, not automatically experimental truth.
- Execution: [private Kaggle audit](https://www.kaggle.com/code/purplray/airfoil-bounded-validation-report),
  with **643 scoped tests passed** and 34 fitting tests deselected.
- No model inference, model/risk fitting, or solver run occurred.

Figures below are verified cloud-generated artifacts retained under
`results/kaggle/bounded-validation-v1/plots/`. They are not manually reconstructed
validation data.

## Adaptable Error Budgets

For each coefficient, the nominal allowance is
`max(absolute_floor, relative_fraction * abs(reference_coefficient))`.
The two terms are not added. Erroneous predictions cannot enlarge their own budget.

| Quantity | Absolute floor | Relative fraction | Candidate row pass | Geometry-balanced pass |
|---|---:|---:|---:|---:|
| Cl | 0.05 | 5% | 72.99% | 73.27% |
| Cd | 0.0001 | 10% | 68.07% | 67.12% |
| Cm | 0.005 | 5% | 58.83% | 58.96% |
| All three | Joint criterion | All required | 41.50% | 40.95% |

The absolute floors prevent meaningless relative-error tests near zero. The drag
floor is one drag count (`0.0001`), not blanket one-count accuracy: at `Cd=0.01`,
the relative term allows `0.001`, or ten counts. A tightly bounded eight-epsilon
scale allowance handles floating-point cancellation at inclusive boundaries; it
does not materially relax the research budgets. Invalid predictions and raw
numerical saturation count as failures.

### Physical Rationale And Limits

[UIUC LSAT Volume 1](https://m-selig.ae.illinois.edu/uiuc_lsat/Low-Speed-Airfoil-Data-V1.pdf),
section 2.4, estimates overall lift uncertainty at 1.5%. Its drag contributions
are reported separately: instruments below 1%, repeatability below 1.5%, and
spanwise variation around 3% at Re100000 and 1.5% at/above Re200000. These are
setup-specific estimates; the representative E374 spanwise confidence interval
does not describe every airfoil. The
[2011 UIUC methodology](https://m-selig.ae.illinois.edu/pubs/SeligDetersWilliamson-2011-AIAA-2011-875-LRN-AirfoilWindTunnelTesting.pdf)
also reports angle uncertainty of 0.08 degrees and details the measurement process.

The chosen 5% lift/10% drag defaults are deliberately research-screening tolerances,
looser than those setup-specific estimates. That comparison does not validate the
solver labels or the surrogate. The moment budget is a task choice; the cited
passages do not establish a universal numeric moment uncertainty. Near stall,
transition changes, underresolved bubbles, or mismatched conventions require
qualification/referral rather than automatic tolerance widening.

### Size And Optional Load Caps

Larger chord does not inherently imply a smaller coefficient error budget. Load
consequences depend on density, speed and geometry, and Reynolds number changes
with chord. For a 2D section per unit span, with `q = rho * V^2 / 2`:

```text
Delta L' = q * c * Delta Cl
Delta D' = q * c * Delta Cd
Delta M' = q * c^2 * Delta Cm
```

At fixed density/speed, doubling chord doubles section force error and quadruples
section moment error for unchanged coefficient error. The optional `section_2d_per_unit_span`
context in `src/training/screening_budgets.py` converts specified load-error caps
into tighter coefficient allowances using `min(nominal_budget, load_cap/load_scale)`.
No universal dimensional load caps were guessed. Section Cl/Cd/Cm do not establish
finite-wing loads, downwash or induced drag.

Any budget or context change requires a new versioned evaluation and calibration.
The current helper evaluates observed error; it does not authorize acceptance at
prediction time, when the reference error is unknown.

## Results

### Full Source-Label Agreement

![Source-label budget passes](../results/kaggle/bounded-validation-v1/plots/source_label_pass_rates.png)

All rows and hard geometries remain in the population. The selective candidate
reduces important extreme errors, but its joint budget pass rate remains close to
the control's 40.81%. Improvements in squared-error metrics do not imply that most
predictions now meet a chosen practical error budget.

The dashed 95% line illustrates the future reliability target. These unfiltered
bars are not a calibrated accepted subset and must not be displayed as prediction
confidence. Selective routing could improve conditional reliability, but needs
independent validation of both errors and the amount of work referred.

### Whole-Polar Versus Exact-Condition Errors

![Geometry error distribution](../results/kaggle/bounded-validation-v1/plots/geometry_worst_error_cdf.png)

For each geometry, the full-polar curve uses the largest error normalized by its
coefficient budget over all available source conditions. The exact-condition curve
answers a narrower question. A geometry can be useful at one condition and fail
elsewhere; this is not a permanent geometry blacklist. Numerical referrals remain
in the denominator. The legend counts geometries with numerical referrals; the
control has 1,268 affected rows, whereas the selective candidate has none.

| Alpha | Available geometries | Missing exact-query geometries | Joint source-label pass |
|---:|---:|---:|---:|
| 0 | 522 | 50 | 37.74% |
| 5 | 519 | 53 | 48.94% |
| 10 | 433 | 139 | 35.10% |

These queries use Re200000 and Ncrit9. Missing exact rows are recorded, not
interpolated or called unsuitable airfoils.

### Budget Sensitivity

![Budget sensitivity](../results/kaggle/bounded-validation-v1/plots/budget_sensitivity.png)

The default was frozen before this calculation. The curve illustrates the cost
of tightening or loosening the tolerances; it is not used to select a more flattering
default or manufacture confidence.

### Retrieval And Initial Review Work

![Review work and retrieval](../results/kaggle/bounded-validation-v1/plots/shortlist_review_curve.png)

This replays the already-frozen primary development pools at Re200000/Ncrit9/Alpha5.
The difficult pool still finds only three of five reference leaders with ten or
twenty reviews; forty reviews recover all five in this replay. The other two pools
perform better. Extra budgets are diagnostic only, not a new deployed policy.

Passing coefficient budgets does not guarantee reliable L/D ordering, especially
for close candidates or small drag denominators. Important finalists still need
reference confirmation. Fewer initial cached lookups do not demonstrate CFD savings;
the earlier timing benchmark found exhaustive matching cached lookup faster than
surrogate-plus-lookup screening.

## Confidence And The External Pilot

![Pilot confidence limits](../results/kaggle/bounded-validation-v1/plots/pilot_confidence_bound.png)

This is a theoretical **zero-failure** binomial scenario, not measured model
confidence. Twenty independent representative all-pass geometries give an 86.1%
one-sided 95% lower population pass-rate bound. At least 59 all-pass geometries
are needed for 95/95 under those assumptions; failures require a different bound
and potentially more evidence. Correlated polar rows and related shapes do not
provide independent repetitions.

The future target is at least 95% joint budget reliability on the accepted subset,
with 95% statistical confidence and explicit coverage/reference-work reporting.
No calibrated prediction-time confidence is available under this profile yet.

A 20-candidate external pilot with seed `20261122` is frozen as a future plan,
not silently collected or called unseen. Selection must use geometry/reference
eligibility before examining surrogate errors, preserve failures, and verify
absence against all 825 source cases. It has not been triggered: qualified reference
bindings, full-source identity, and satisfactory routing evidence remain open.

## S9104 And Kaggle Synchronization

S9104 is **excluded from the new primary independent-reference cohort**. The pinned
825-case inventory has no S9104 name/alias match; geometric absence remains
unqualified because identity coverage is incomplete. No confirmed training record
was available to delete, and no source record, polar, fitted scaler or training
table was removed. Historical evidence and the earlier frozen protocol remain intact.

The requested [foil.tools API](https://foil.tools/api/v1) works and supplies numeric
polars. Its catalog identifies them as **NeuralFoil large-model estimates**, not
the author's XFOIL 6.96 analysis or experiment. This audit verified the documented
Re/Ncrit/Alpha filters and the catalog's Mach0 scope; it did not send an ignored
Mach query, consume paid calls, or use provider values to calibrate confidence.

![Secondary API estimates](../results/kaggle/bounded-validation-v1/plots/s9104_secondary_api_polars.png)

The bounded probe obtained 21 rows and a parsed 159-point supplied contour. Point
counts alone do not bind it to the author's 81-point input and 160-point analysis.
The geometry/polar/version/convention relationship remains unqualified. These
provider estimates were not inserted into training or the primary reference cache,
and were not used to score the surrogate.

The private Kaggle audit exports the same frozen profile, active disposition,
report and plots. `dataset_sync_receipt.json` confirms the unchanged source-table
hashes. There was no training-table change to synchronize or reason to rebuild the
historical dataset:

```text
polars:   aa855f90104b053ac0c922208eda4e272b85c242ee56541089225db9fa1dfff6
geometry: fc647e877a8b8ea33ca473c2b81168532f48b1a3be3536bc472e282e4fff617f
```

Identity normalization preserves shape under allowed coordinate transforms; it
does not justify smoothing rough CAD geometry, closing a gap, or calling a nearby
shape identical. Identity-frame normalization is separate from Alpha/force/moment
alignment. The numerical shadow proposal has not been adopted as a novelty gate.

## Joint-Risk Diagnostic Protocol

The follow-up is frozen in
[`configs/joint_risk_audit_v1.json`](../configs/joint_risk_audit_v1.json).
It keeps the budget profile unchanged and reuses the same per-fold **48 risk-fit,
47 threshold-calibration, and 96/96/95 audit geometries**. Every one is outside its
upstream surrogate's fitting/stopping geometries. No folds are pooled and no
current-audit method winner is selected.

The study may fit at most three small diagnostic joint-failure classifiers; it
does not refit the aerodynamic models. Inputs are flow, geometry descriptors,
frozen predictions, input-support proxies, and three-member disagreement,
including Cl/Cm spreads. Reference coefficients, observed errors, geometry names
and row IDs are not risk features. Geometry-balanced training weights do not turn
the 48 fitting geometries into thousands of independent examples.

The research selector checks 21 fixed calibration score quantiles, requiring at
least 20 retained geometries, at most 5% unsafe retained rows, and at most 5%
retained geometries containing any unsafe retained row. Numerical problems and
risk-fit feature-range extrapolation are common input-only referrals for both the
learned gate and the raw-Cd-disagreement baseline. Missing reference labels are
excluded from risk fitting and counted conservatively as failures in evaluation;
they are never a label-dependent runtime mask.

Models, preprocessing, eligibility and thresholds are frozen before computing the
current audit scores/errors. Only afterward are coefficient-failure combinations,
Alpha/Re regions and geometry moment-bias diagnostics computed. Bias patterns
prioritize investigation, not automatic label, shape or Alpha corrections.

The strict policy remains **refer all/unqualified**: 47 calibration geometries
cannot satisfy the 59-all-pass fixed-policy 95/95 minimum, and searching thresholds
prevents a selected pointwise calibration interval from being a certificate.
Fixed-policy audit bounds are descriptive, pointwise summaries under hypothetical
independent representative geometries, not simultaneous or physical confidence.
The study's uncalibrated risk score must not be displayed as a confidence
percentage. Budget/context changes invalidate its interpretation.

### Joint-Gate Audit Result

The frozen source-label study completed three diagnostic risk fits and passed
**479 scoped tests**, with one fitting test deselected. **Neither the learned
joint-risk method nor the raw-Cd-spread baseline found an eligible calibration
threshold in any fold.** Both therefore retained zero of the 271,421 audit rows
over 287 geometries. Zero unsafe retained rows is not high accuracy: with zero
retention, conditional error rates and accepted-geometry bounds are undefined.

| Fold | Audit rows | Audit geometries | Common input/numerical referrals before thresholding | Research-retained rows, either method |
|---|---:|---:|---:|---:|
| 0 | 93,534 | 96 | 20,861 | 0 |
| 1 | 88,974 | 96 | 10,778 | 0 |
| 2 | 88,913 | 95 | 20,165 | 0 |

![Joint-gate audit coverage and errors](../results/kaggle/joint-risk-audit-v1/plots/audit_coverage_failure.png)

This result is not solely due to the stronger geometry constraint. Among the
predeclared calibration candidates with at least 20 retained geometries, the
smallest retained-row joint failure rates were:

| Fold | Learned joint risk | Raw Cd spread |
|---|---:|---:|
| 0 | 25.38% | 36.10% |
| 1 | 19.29% | 41.49% |
| 2 | 23.26% | 37.73% |

These minima are diagnostic summaries, not newly selected policies. Even the best
tested learned candidates at that support level failed the empirical 5% row cap.
The geometry-any-failure cap is also stronger than a per-row target: one bad
retained point makes its geometry unsuccessful for this protocol. A separately
specified pointwise/condition-bounded study could ask a different question, but
must not inherit a validation claim or quietly relax this experiment's criteria.

![Geometry support and descriptive bounds](../results/kaggle/joint-risk-audit-v1/plots/geometry_support_bounds.png)

No accepted-geometry reliability bound can be computed for these selected
reject-all policies. The strict policy also remains refer-all/unqualified. The
47-geometry calibration sample and adaptive threshold search remain separate
limitations even if future features improve empirical separation.

### Coefficient Failure Diagnosis

![Coefficient failure combinations](../results/kaggle/joint-risk-audit-v1/plots/failure_combinations.png)

The categories are mutually exclusive, and all 538,380 source rows remain included.
Moment-only failure is the largest single-coefficient category: **76,976 rows,
14.30% of the population**. Drag-only failures contribute 10.51%, lift-only 2.87%,
and failures of all three 10.79%. Moment also appears in multiple coupled-failure
categories. This supports prioritizing moment behavior and its conventions rather
than assuming a drag-only confidence score can control joint error.

![Operating-region failure map](../results/kaggle/joint-risk-audit-v1/plots/operating_region_failures.png)

Errors depend strongly on the sampled operating region. For Ncrit9 and
`0 < Alpha <= 10`, joint failures are **72.47% at Re <= 100000**, compared with
57.04% in the 100000-300000 band and 53.37% in the 300000-1000000 band. At
`Alpha <= -10`, the low-Re Ncrit9 failure fraction is 86.48%. These are associations
with source labels, not demonstrated physical causes.

The main sampled Ncrit conditions are **5 and 9**, not an assumed 1/9-only domain.
Ncrit0/1 and Re > 1000000 cells have sparse geometry support and need provenance
and regime review; their percentages must not be interpreted as equally supported
comparisons or automatic grounds for deleting source records.

![Geometry moment residual diagnostic](../results/kaggle/joint-risk-audit-v1/plots/geometry_moment_bias.png)

Signed moment residuals and their within-geometry variation distinguish candidate
systematic offsets from strongly condition-dependent mistakes. This plot prioritizes
checks of moment reference, chord/Alpha conventions, geometry processing, and model
behavior. It does not prove which cause is responsible and authorizes no automatic
offset subtraction, coordinate repair, source-case removal, or label correction.

![Uncalibrated risk-score bins](../results/kaggle/joint-risk-audit-v1/plots/risk_score_bins.png)

The score-bin plot is a discrimination diagnostic for eligible audit inputs, not
a calibrated probability curve or a confidence percentage. Low scores alone did
not establish an acceptable useful-coverage gate under the frozen criteria.

### Guard And Replay Verification

The reusable APIs now require an explicit range-referral mask at calibration and
application boundaries. Hard numerical rows use reference-independent feature
placeholders and are excluded from fitting; nonfinite scores/features are referred,
not silently accepted. These protections do not change the finite-source experiment.

A separate cloud compatibility check passed **34 tests** and replayed all six
calibration/audit score arrays with **zero maximum difference**, identical common
eligibility masks and unchanged zero retention, without refitting any risk or
aerodynamic model. Original experiment artifacts remain under
`results/kaggle/joint-risk-audit-v1/`, with guard verification and calibration
constraint summaries under `results/kaggle/joint-risk-compatibility-v1/`.
Protocol SHA256:
`6dc2d309180c12bd7226247830ae36aae5cb892df63df9b10f4b01b010a37c2f`.
The coefficient budget profile, audit identities, original model weights, source
tables and production settings remain unchanged. No API or solver call occurred.

## Moment-Convention Findings And Primary-Condition Follow-Up

The follow-up is frozen in
[`configs/primary_condition_gate_v1.json`](../configs/primary_condition_gate_v1.json).
It reuses the existing classifier scores and input-eligibility masks at the original
primary source query, Re200000/Ncrit9/Alpha5. No classifier or aerodynamic model
is refitted. Exact available rows supply one row per geometry, so the retained-row
and retained-geometry failure fractions coincide for this particular query.
Missing source-query rows remain reported separately, and condition-bound thresholds
must not be applied to another Alpha/Re/Ncrit query. This is still inspected
development evidence, not a new independent or physical-confidence audit.

### What The Convention Review Establishes

The [official XFOIL primer](https://web.mit.edu/drela/Public/web/xfoil/xfoil_doc.txt)
distinguishes pressure-integrated lift/moment from total viscous drag estimated
through wake extrapolation. Pressure-only moment still includes indirect viscous
effects on Cp; it does not add wall-shear torque. An exact reference-point shift
needs the resultant of those same pressure tractions. Exported viscous `CDp` is
`CD-CDf`, not the directly integrated pressure-force drag. Neither total `CD` nor
exported `CDp` alone therefore gives an exact pressure-moment translation.

The documented default moment reference is Cartesian `(0.25,0)`, not automatically
the physical quarter-chord of every supplied contour. XFOIL's implied unit-chord
coefficient conventions and optional normalization do not establish equivalence
to this repository's shared Euclidean-chord rotation. The inspected 6.97 source
mirror corroborates these conventions but is not proved byte-equivalent to the
official distribution or the version used for each dataset case.

Static review of the
[pinned NASA generator](https://github.com/nasa/airfoil-learning/blob/f211e62fab6be125657d49c58fdce1bdeb0d12a8/generate_xfoil/Step2_XfoilScrapedData.py)
shows copied scalar polars and additional regenerated pressure data. The scalar
reader skips original headers and derives Re/Ncrit from filenames; final records
do not retain the scalar-generating geometry, solver/session, moment point, Mach,
trips or normalization state. Regenerated/interpolated Cp must not be presented as
reconstruction of the original scraped scalar moment. The inspected code revision
is not bound by this evidence to the archived dataset bytes.

The repository normalizes geometry but does not convert the copied Alpha/Re/Cl/Cd/Cm
scalars to that feature frame. This is a **material contract/provenance gap**, not
proof that source values are wrong. Machine-readable screening output now identifies
model targets as unreconciled source-label estimates; requested normalized-chord
conventions do not certify those training labels. No numerical predictions, labels,
coordinates or angles are changed by that clarification.

### Permitted Non-Corrective Frame Audit

The original raw archive is about 1.57 GB and has no separately authenticated raw
coordinate-array cache in the inspected outputs. The follow-up instead reuses
verified endpoint-QA metadata to study the **assumed NASA/PCHIP representation frame**.
Those endpoints are after loader orientation and are not certified physical LE/TE
or the original scalar-generating solver contour.

The audit can compare existing moment residuals with recorded endpoint-chord angles
and a clearly labeled Cartesian-default-reference hypothesis expressed in the
feature frame. These are geometric metadata associations only. It computes no
moment-coefficient shift, does not substitute drag components, and applies no source
offset subtraction, geometry repair or Alpha correction. Original-array and actual
solver-frame confirmation remain unresolved until bound inputs are obtained.

### Primary-Condition Recalibration Result

The source-condition follow-up passed **70 scoped tests** and performed **no new
risk fits, aerodynamic fits/inference, solver calls, or raw-archive downloads**.
It reused the frozen scores and eligibility at Re200000/Ncrit9/Alpha5, kept all
available query geometries, and selected thresholds only on the existing
calibration partitions.

| Fold | Available calibration query geometries | Available audit query geometries | Input-eligible audit query rows | Research retained, either method |
|---|---:|---:|---:|---:|
| 0 | 46 of 47 | 85 of 96 | 70 | 0 |
| 1 | 41 of 47 | 85 of 96 | 75 | 0 |
| 2 | 44 of 47 | 88 of 95 | 69 | 0 |

![Primary-condition gate coverage and errors](../results/kaggle/primary-condition-audit-v1/plots/condition_gate_coverage_failure.png)

**Neither method found an eligible calibration threshold.** All 258 available
audit query rows were referred. At one row per geometry the row and geometry
failure fractions coincide, so this negative result is not merely a consequence
of the earlier whole-trajectory geometry constraint. Undefined retained error and
confidence denominators remain N/A, not zero-error success. Missing query rows
are recorded separately and were not interpolated or called bad airfoils.

The exact-condition API also rejects other Alpha/Re/Ncrit values and nullable
missing conditions. Thresholds are bound to the frozen coefficient budget and
source condition; they must not be reused as a wider-domain or physical-confidence
policy. The source labels and sample-selection history remain development-only.

### Assumed-Frame Metadata Result

![Assumed geometry frame and moment residuals](../results/kaggle/primary-condition-audit-v1/plots/assumed_frame_moment_association.png)

Authenticated endpoint metadata joined all 572 source-training geometries to their
already-observed moment residual summaries. The median absolute assumed chord
rotation and hypothesized reference displacement were effectively zero. The largest
absolute assumed rotation was **3.673 degrees**, and the largest default-reference
displacement was **0.04815 in the supplied representation's coordinate units**.
These are not physical meters or certified physical-chord measurements.

The descriptive Spearman associations with median absolute Cm residual were
**0.157 for absolute assumed angle** and **0.159 for hypothesized reference
displacement**. They are weak associations, not proof of causality or proof that
frame conventions cannot matter for individual cases. The findings do not support
an ad hoc global offset/angle correction. No moment-coefficient shift was computed;
consistent original pressure forces and solver-session binding remain unavailable.

Artifacts are retained under `results/kaggle/primary-condition-audit-v1/` from the
[private primary-condition audit](https://www.kaggle.com/code/purplray/airfoil-primary-condition-audit).
Protocol SHA256:
`0744092c42fe5bdf15c76d1442c42c1e66d9517dd941928616f03e78d4db5946`.
Source snapshot SHA256:
`3273c845ac57e506ca89cd37ee45e88008f34456b67496c4f8c6429d5d9ce780`.
Source score manifests, prediction arrays, endpoint evidence, and frozen selections
were checksum-bound. Numerical estimates and old budgets remain unchanged; the
new runtime qualifier exposes unreconciled target conventions rather than silently
claiming normalized-chord physical labels.

## Primary Experimental Reference Recovery

The bounded acquisition in
[`configs/reference_recovery_v1.json`](../configs/reference_recovery_v1.json)
completed on **2026-11-25** using private Kaggle CPU. It recovered real published
UIUC LSAT Volume 4 experimental reductions for **E387 (E), builder Y. Tinel,
clean configuration**, not another neural model's estimates. This is recovered
experimental evidence, **not a matched model reference** or a new model validation.

The [UIUC lift/moment export](https://m-selig.ae.illinois.edu/pd/pub/lsat/vol4/e387_c_lft.txt)
contains seven run blocks; the
[drag export](https://m-selig.ae.illinois.edu/pd/pub/lsat/vol4/e387_c_drg.txt)
contains six. The filename's `_c_` denotes the clean export here; the explicit
header identifies model E, so it must not be confused with the earlier E387 (C).
Every block remains separate with its original run ID, reduction version, numeric
token precision and sweep order. The selected runs were frozen before acquisition:

| Export | Source run | Run-average Re | Rows | Reduction program |
|---|---|---:|---:|---|
| Lift/moment | `bm04978.dat` | 200083 | 61 | `C10.20` |
| Drag | `bm04979.dat` | 199879 | 19 | `C10.20` |

![E387 experimental coefficients from separate runs](../results/kaggle/reference-recovery-v1/plots/e387_primary_separate_runs.png)

Lines connect published points in acquisition order, including the lift/moment
upsweep and downsweep; they are visual guides, not interpolated reference rows.
The drag run does not provide Cm. These two runs are **not stitched into joint
Cl/Cd/Cm rows**, and their corrected Alphas and run-average Reynolds numbers are
not substituted for the exact Re200000/Alpha5 source query. For example, the
published lift/moment row at Alpha5.12 has Cl0.882/Cm-0.0817; the separate drag
row at Alpha5.02 has Cl0.902/Cd0.0138. Neither is an exact Alpha5 joint observation.

### Unmeasured Moment And Spanwise Drag

The [primary Selig/McGranahan report](../results/kaggle/reference-recovery-v1/originals/primary_report.pdf),
Appendix B, printed page **120** (PDF page 141), lists all **21** Cm entries of
`BM05121`, average Re349714, as **N/A**. Sections 2.3.3 and 4 explain the more-rigid
lift-only carriage without moment-measuring capability. The downloaded text
export nevertheless contains numeric Cm entries for this run. All those values
and tokens remain retained as published, but `Cm_measured_usable=false` and
`Cm_usable=null`; they must not be used as measured moment truth. This source
quality issue does not justify deleting the lift rows or claiming a correction
to the original archive or model targets.

![Published averaged drag and eight spanwise measurements](../results/kaggle/reference-recovery-v1/plots/e387_spanwise_drag.png)

All eight spanwise Cd values accompany each drag row. The primary report describes
eight wake surveys and their averaging in section 2.3.2. Their spread is physical
and measurement evidence, **not a universal confidence interval**, a surrogate
uncertainty estimate, or a reason to widen the frozen error budgets.

### Qualification And Evidence

The nominal UIUC `e387.dat` is retained separately. The primary report contains
actual as-built coordinates in Appendix A, printed page 110, and describes CMM
measurement in section 2.2; this job did **not** transcribe or qualify that table
as a machine contour. The nominal DAT is not silently substituted for the measured
model. Geometry/Alpha/chord/moment/force-sign compatibility with the unreconciled
source labels, transition/roughness interpretation, and complete source identity
remain open. Mach and Ncrit stay unknown, not assumed Mach0/Ncrit9 from a
low-turbulence tunnel description. No unseen-airfoil, calibrated-confidence,
accuracy-improvement, or solver-speedup claim follows from this acquisition.

The job passed **21 scoped parser tests**, downloaded **3,333,184 bytes** in exactly
**seven public requests**, and rejected redirects rather than exceeding the frozen
request limit. It performed **zero model inference calls, fits, or solver runs**,
and did not modify training tables or the primary screening reference cache.
Original downloads, URL/time/byte/hash receipts, parsed derivatives, plots,
`tests.log`, and `data_attribution.json` are under
`results/kaggle/reference-recovery-v1/`. The original GPL version-2 data notice,
UIUC attribution material, and derivative-change dates are retained; this is not
a blanket licensing claim for the report or nominal geometry.

Protocol SHA256:
`007b181ef1ccfa04ba4ba2007a38c4b1d320137f3a54f2cb8efaf45c2f280d43`.
Producer source SHA256:
`119a1d086e6cb1bd40df38d5edac4345309f6b8369c7a88114104492d311cbdf`.
The separate offline cloud verification output is
`results/kaggle/reference-recovery-verification-v1/verification.json`; its checks
compare all original coefficient tokens and run order against the saved
derivatives, authenticate artifact hashes, and check the two PNGs and report
snapshot. Those checks verify recovery integrity, not experimental/model matching.

That acquisition verification authenticates its **historical** report snapshot.
The subsequent table/frame work below has separate artifact and document receipts;
the earlier document hashes are not claimed to authenticate this expanded report.

## As-Built Table And Frame Recovery

The follow-up
[`reference_geometry_v1` protocol](../configs/reference_geometry_v1.json)
recovered the **92 published E387 (E) actual/as-built coordinate rows** from
Appendix A, printed page 110 (PDF page 131), on **2026-11-25**. This is the measured
midspan contour associated with the E387 (E), Y. Tinel model, not the adjacent
"true" design table or the separately downloaded nominal DAT. Appendix A explicitly
distinguishes actual/as-built from true/as-designed coordinates; section 2.2 describes
Brown & Sharpe CMM measurements in the middle of each model. The approximate
"80 points" description is not a reason to truncate the actual 92-row table.

![Published as-built E387 contour with sampled-nose and open-tail details](../results/kaggle/reference-geometry-audit-v2/plots/e387_as_built_contour.png)

The table spans **57 rows** in one printed column and **35 rows** in the next,
beside unrelated airfoil data. Source-heading and positional windows were frozen
after source-only layout inspection, not selected by model error. Numeric PDF
text was transcribed without OCR, graph digitization, or manual retyping. The
six-decimal strings, row order, original word indices and character positions are
retained alongside an untransformed DAT, CSV and JSON. Published decimal precision
is not a certificate of CMM measurement accuracy. Lines in the plot only connect
published neighbors; there is no fitted contour, gap closure, smoothing or raw
coordinate repaneling. The printed jump from x/c0.359760 to x/c0.284936 is retained.

| Published Evidence | Value |
|---|---|
| First, upper trailing endpoint | `(1.000000, 0.000706)` |
| Row 46, unique sampled minimum x | `(0.000002, 0.000164)` |
| Row 57, first-column end | `(0.065671, -0.014411)` |
| Row 58, continuation-column start | `(0.089604, -0.014936)` |
| Last, lower trailing endpoint | `(0.999959, -0.000562)` |

### Diagnostic Frame Is Not Source Physics

A separate explicit index view reverses rows 46 through 1 for one branch and uses
rows 46 through 92 for the other; the sampled minimum-x index is reused **only in
that view**. No raw point is dropped or inserted. Its shared endpoint forces a
zero leading gap, so that number does not independently certify a physical nose
location or source Alpha-zero definition. Existing endpoint diagnostics give:

| Assumed Indexed-View Quantity | Value |
|---|---:|
| Endpoint-midpoint chord length, in published coordinate units | 0.9999775042 |
| Assumed chord rotation relative to the published axes | -0.00527133 degrees |
| Trailing endpoint gap divided by that view chord | 0.00126869 |
| Crossings in the separate, unclipped 201-station registry QA view | 0 |

The registry QA view resolves without changing its identity thresholds, but it is
**not full-source identity or canonical-split qualification**. Its normalization
and interpolation are diagnostic views, not modifications to the 92 stored rows,
a solver mesh, a fitted nose radius, or proof of compatibility with model features.
The small assumed rotation is **not an approved Alpha correction**. Open trailing
endpoints remain open; no force/moment translation or numerical label correction
is applied.

### Source Conventions And Remaining Gates

The authenticated report supplies additional facts, recorded with page/quote/hash
evidence in `geometry-manifest.json`:

- The symbols section (PDF page 20, front matter) identifies Cm as pitching moment
  about the **quarter-chord point** and defines Re using airfoil chord.
- Printed page 4 describes nominal 12-in. (0.305-m) chord models and potentiometer
  Alpha measurement. It does not establish the zero-angle relationship between
  the published CMM table and the model-source feature/label frame.
- Printed pages 39-40 identify E387 (E) as the fifth UIUC model and associate it
  with Y. Tinel/smooth finish. Inverting the displayed moment axis does not change
  the published coefficient signs.
- Printed page 26 explains that lift-run wake-blockage correction used assumed
  **Cd0.04**, because drag was not measured in those runs; the report acknowledges
  overcorrection in the low-drag range. This assumption is retained, not reversed,
  and the separate lift/moment and drag runs are not stitched into joint rows.

The primary experiment's quarter-chord reference is now documented, but its
equivalence to the unreconciled model-source chord/Alpha/moment/force-sign convention
is not established. Mach and Ncrit remain unknown; smooth/clean and low turbulence
do not justify assigning an XFOIL transition parameter. Exact query/run conditions,
full-source geometry identity and canonical splitting also remain open. The result
is recovered published geometry and frame evidence, **not a matched model reference**,
an unseen-airfoil certificate, a calibrated confidence claim or an accuracy result.

### Verification Evidence

The corrected private CPU audit passed **41 scoped tests** and reused the already
authenticated PDF with **zero new reference downloads**, model inference calls,
fits or solver runs. The initial layout job installed a pinned PDF-text dependency
on cloud once; its package receipt and the ten inspected page records are retained.
Training tables, the primary reference cache and identity thresholds are unchanged.
Original report/layout/context evidence and the contour derivatives are under
`results/kaggle/reference-geometry-audit-v2/`; `reference-geometry-audit-v1/` is
retained as earlier evidence with a front-matter pagination field corrected in v2.
Attribution and derivative-change notices are recorded; public PDF availability
is **not** treated as a license certificate for external distribution of the
coordinate derivative, nor is the earlier numeric-export GPL notice applied blindly.

The separate offline verification receipt is
`results/kaggle/reference-geometry-verification-v1/verification.json`. It reconstructs
every coordinate from saved source characters independently of the producer parser,
compares word tokens/DAT/CSV/JSON, checks endpoint and index-view arithmetic, source
quotes/front-matter metadata, artifact hashes, the PNG and this document snapshot.
It verifies recovery integrity without resolving the remaining model-match gates.

Frozen table/frame protocol SHA256:
`1b6d8eb4421328632d053ddb2dc94dfc8768727ceb8918fbb7c923156de0c055`.
Producer source SHA256:
`cbabd5be9292d54a31fdbbdaa5476f6427adaa3ab74d0a507ab10ed7c68e39f7`.

The as-built verification receipt authenticates its historical document snapshot;
the full-source investigation below supplies a new receipt for the expanded report.

## Full-Source Identity Investigation

The user selected this track and explicitly approved a private cloud copy of the
already-acquired **1,569,105,133-byte** source ZIP. The input is
`purplray/airfoil-raw-identity-input`; its `.bin` transport filename prevents
automatic unpacking and does not change the ZIP bytes. The existing processed-data
upload path was not broadened. A local staging hash, cloud archive hash, complete
825-member inventory and each original member hash bind this investigation to
the same source corpus. No new public archive download, raw-data filesystem
extraction, source correction, training change or model/solver execution occurred.

[`full_source_identity_v1`](../configs/full_source_identity_v1.json) freezes the
corpus, original identity limits, composite replay and measured-table candidate.
The prior shadow-method review covered synthetic cases; this is its first recorded
**all-825 native-source scan**, not a relabeling of that earlier synthetic evidence.
All seven cases without usable scalar polars remain source members and were audited.

![Full-source numerical coverage and unchanged endpoint exclusions](../results/kaggle/full-source-identity-verification-v2/plots/full_source_identity_coverage.png)

| Audited Quantity | Result |
|---|---:|
| Original source members retained and hash-checked | 825 |
| Original strict comparable profiles | 744 |
| Strict profiles reproducing their cached byte hashes | 744 |
| Original strict unresolved records, unchanged | 81 |
| Leading-gap-only exclusions | 78 |
| Trailing-gap-only exclusions | 2 |
| Both endpoint-gap exclusions | 1 |
| Composite clone replays with finite distances | 825 |
| Numerically supported shadow records for this replay | 825 |
| Unsupported/inconclusive shadow records in this run | 0 |
| Measured E387 (E) candidate distances recorded | 825 |
| Maximum composite clone distance | 2.4432e-15 |

### What Numerical Coverage Means

The existing, hash-pinned `branch_arclength_intrinsic_frame_v0` method preserves
separate branches and does not need to close their endpoints. It uses shared exact
line-segment centroid/covariance, combined vertex-set **diameter**, and covariance
axes. The score is the maximum paired arc-parameter point distance at the union
of knots, maximized over branches and minimized over the 32 permitted sign,
branch-assignment and traversal representations. Diameter is not physical chord,
and this metric is not a general physical-boundary or aerodynamic equivalence proof.
Exact consecutive duplicates may be omitted **only in a diagnostic line view**;
the native arrays, their order, duplicate nodes and original numeric values remain
saved unchanged and bound to original members.

Each source received one frozen composite replay: rotation 37 degrees, positive
uniform scale3.25, translation `(0.73, -0.64)`, common reflection, branch swap and
one traversal reversal. All 825 distances were below the numerical replay target
`1e-10`. That target is **not an identity acceptance threshold**. One composite
per source is not universal transform validation, measurement-precision validation
or a proven numerical error bound; the conditioning indicator remains a heuristic.
Shadow exact/near thresholds remain **null**. The strict 201-station limits and all
744/81 statuses/errors are unchanged, with no automatic identity promotion.

### Measured-Contour Ranking

![Unthresholded full-source distances for the measured E387 contour](../results/kaggle/full-source-identity-verification-v2/plots/e387_full_source_unthresholded_distances.png)

The measured 92-row contour was selected before these distances were observed.
Its sampled-minimum index45 still defines an **index view**, not a certified
physical LE or Alpha-zero origin. All 825 native stored-branch comparisons are
finite in this run. The following are numeric leads only:

| Native Source Record | Shadow Rank | Diameter-Normalized Distance |
|---|---:|---:|
| `eiffel428-il - Eiffel 428 (Bleriot)` | 1 | 0.0052401320 |
| `hq359-il - HQ 3.5_9 AIRFOIL` | 2 | 0.0052590130 |
| `goe602m-il - GOE 602 MOD. AIRFOIL` | 3 | 0.0057385827 |
| `e387-il - E387` | 290 | 0.0233136427 |

The NASA E387 source-ID lead is not the nearest measured-contour curve under this
metric. Neither the rank nor its distance certifies that the measured model is
unseen, that it is physically another design, or that NASA labels are incorrect.
Stored branch endpoints, source interpolation/serialization and unbound frames
can affect correspondence. The E387 source ID is already present in the training
split, but source-ID membership alone does not equate it to the measured E387 (E).

![Native NASA and measured coordinates with unreconciled axes](../results/kaggle/full-source-identity-verification-v2/plots/e387_native_source_vs_measured.png)

This display retains the native NASA `xss/yss` and `xps/yps` arrays beside the
published measured contour. Each source branch is drawn independently; no missing
nose or endpoint gap is bridged into a corrected source contour. Common display
axes are not source-frame certification, and the plot is not a model/reference
error assessment.

### Verification And Remaining Gates

The private, internet-disabled CPU audit passed **138 scoped tests** and completed
its bounded script in about **164 seconds**. The wall guard includes bootstrap;
input/workspace limits are not claimed as a hard process-memory certificate.
Original geometry rows and per-case replay/quality/distance records are in
`results/kaggle/full-source-identity-v1/`. That output contains native-coordinate
derivatives and a **code-only** snapshot ZIP, not the raw corpus archive or real
polars. Private storage is not a public-redistribution license certificate.

The separate offline verifier is recorded at
`results/kaggle/full-source-identity-verification-v2/verification.json`. It re-reads
all 825 original members from the approved raw input, compares native coordinate
values/order/duplicates and hashes, and independently assembles segment moments,
eigenframes and paired arc-parameter distances for the numerical checks. Its
predeclared arithmetic tolerance `1e-11` is a verification tolerance only, not a
near/exact identity criterion. Original audit plots stay immutable; the report
uses display-only exports with clearer labels and the same verified coordinates.
The current document snapshot and graph hashes are recorded separately from prior
historical verification receipts.
The successful v1 numerical receipt is retained; v2 changes display layout and
refreshes document/graph bindings without changing source coordinates or criteria.

This investigation closes the **missing native-coordinate numerical-comparison
coverage** for this shadow run. It does **not** clear the production registry's 81
exclusions, validate an identity tolerance, certify full-source absence/physical
novelty, modify canonical splitting, reconcile NASA scalar-label geometry/frames,
or authorize measured/model scoring. Mach/Ncrit, transition assumptions, exact
query/run alignment and source-label Alpha/chord/moment/force-sign compatibility
remain open. Confidence, ranking accuracy and solver-speedup claims remain unqualified.

Frozen corpus protocol SHA256:
`0c526f6778c5461a70aaa0de07a7ecc9ae60c36a41e6c4012a8be1cededcc116`.
Native-source archive SHA256:
`6c052006c8002c6852c4e118c85dcc8a1676d1645f47153efbcda5a761b11e39`.
Inherited shadow implementation SHA256:
`934c661449e722445fb07652d059bd81d0f096303e16fecf5bc7ad5b9e7a412b`.

## External Case Triage

**E387 is parked, not rejected or scored.** The short 2026-12-01 check targeted
the original [Re200000/Ncrit9 AirfoilTools polar export](https://airfoiltools.com/polar/text?polar=xf-e387-il-200000-n9),
but the request failed. The pinned [NASA source-generation directory](https://github.com/nasa/airfoil-learning/tree/f211e62fab6be125657d49c58fdce1bdeb0d12a8/generate_xfoil)
did not supply an original E387 header or bind the archived scalar coefficients
to the measured E387 (E) contour, operating conditions and coefficient frame.
This is not evidence that the header no longer exists. Preserve the verified
contour and separate runs; reopen only when new primary provenance can close the
missing binding. Do not retry the same endpoint or run another E387 corpus scan.

| Candidate | Evidence And Disposition |
|---|---|
| CAL2263m, CAL1215j and CAL4014l | Advance together to experimental reference preparation based on the Volume 5 evidence below. Use the measured tables, not the separately published design DATs. |
| Dawn One / HALE_03mod | Backup computational lead, not wind-tunnel evidence. Advance only with the exact Kulfan input and machine-readable, converged XFOIL rows for the intended coefficients. |
| S9104 | Historical only. Keep excluded from the primary cohort; do not substitute NeuralFoil estimates for the author's missing machine polar. |

**Unseen status: zero qualified external cases.** The existing three screened
leads (CAL2263m, Dawn One and S9104) had no alias or near/exact hit in the 744
strictly comparable source profiles; the other 81 still block an absence claim.
The verified all-825 numerical ranking was for E387 (E) only and has no identity
acceptance threshold. Within-corpus geometry-held-out results are development
evidence, not external validation. The 20-candidate pilot has not started.

### CAL Reference Preparation

On 2026-12-01, one shared inspection of [UIUC Volume 5](https://m-selig.ae.illinois.edu/uiuc_lsat/Low-Speed-Airfoil-Data-V5.pdf)
and its [six CAL text exports](https://m-selig.ae.illinois.edu/pd/pub/lsat/vol5/)
found machine-readable coefficients and measured-model coordinate tables for all
three builders. Volume 5 PDF page 26 describes CMM measurement and distinguishes
actual from design coordinates. PDF page 44 lists the clean model/builder and
run IDs; PDF page 18 defines moment about the quarter chord. The nominal 200,000
entries in the report correspond to the following run averages in the exports:

| Clean Model / Builder | Transcribed `Actual` Table | Lift/Moment Run (57 Rows) | Separate Drag Export Run (19 Rows) |
|---|---:|---|---|
| CAL2263m / C. Greaves | 93 rows, PDF page 329 | [`bb05421.dat`](https://m-selig.ae.illinois.edu/pd/pub/lsat/vol5/cal2263m_lift.dat), Re 200000.1 | [`bb05422_edit.dat`](https://m-selig.ae.illinois.edu/pd/pub/lsat/vol5/cal2263m_drag.dat), Re 200162.8 |
| CAL1215j / T. Lampe | 99 rows, PDF page 328 | [`bm05558.dat`](https://m-selig.ae.illinois.edu/pd/pub/lsat/vol5/cal1215j_lift.dat), Re 199880.0 | [`bm05562_edit.dat`](https://m-selig.ae.illinois.edu/pd/pub/lsat/vol5/cal1215j_drag.dat), Re 199938.5 |
| CAL4014l / J. Thomas | 98 rows, PDF pages 330-331 | [`bb05546.dat`](https://m-selig.ae.illinois.edu/pd/pub/lsat/vol5/cal4014l_lift.dat), Re 200015.9 | [`bm05547_full.dat`](https://m-selig.ae.illinois.edu/pd/pub/lsat/vol5/cal4014l_drag.dat), Re 200284.9 |

The three lift/moment runs are selected for reference preparation, not scoring.
Drag sources remain separate; the CAL4014l report also lists `BM05548` at nominal
Re 200,000, so the one drag export above is not a substitute for both runs. No
Re value is rounded to an exact query and no Alpha grids are joined. `Clean` is
the tested configuration, not an assignment of Mach or Ncrit. The
[corrected batch receipt](../results/kaggle/screening-review-prototype-v1/cal-reference-batch-v2/cal-reference-batch.json)
records all three as prepared, with measured-vs-design identity, published
numeric tokens, contour order, and separate run provenance retained. Cloud tests
checked the coordinate crops and lift/moment rows against the original sources.
The first batch is retained as acquisition history; its contour indices failed
verification. The corrected batch replayed the four hash-checked originals with
zero new reference downloads.

Exact model-input conditions and model-label frame equivalence remain unresolved.
The measured tables have not been cleared by the strict source registry, and
the previous 81 exclusions remain unchanged. No CAL case is approved for scoring
or qualified as unseen. This work did not run a model, solver, or corpus scan
and postdates the full-source verifier's historical document snapshot. Volume 5
PDF SHA256:
`0cea30d67ef2e735d15abc0e0b429a896aebc32bc4c68f24bdda600aebf1fa35`.

### CAL Qualification Preflight

One [private CPU preflight](../results/kaggle/cal-qualification-preflight-v1/cal-preflight.json)
checked each measured contour against the same 744 hash-pinned strict profiles
and searched aliases across all 825 source names. Each contour used its unique
sampled minimum-x row to form a branch index view, not to certify a physical
leading edge. The source coordinates and existing strict thresholds were not
changed. No case had an alias, exact, or near hit in this screen.

| Measured Case | Closest Strict Profile | Distance (Chord) | Published Run-Average Re | Published Rows At Alpha 5 Degrees |
|---|---|---:|---:|---:|
| CAL2263m | Clark-Y 11.7% smoothed | 0.005396 | 200000.1 | 0 |
| CAL1215j | DF102 | 0.004967 | 199880.0 | 0 |
| CAL4014l | Hughes Helicopters HH-02 | 0.006948 | 200015.9 | 0 |

All three distances exceed the existing strict near-hit cutoff of 0.001 chord.
These are nearest geometric profiles under the registry metric, not candidate
substitutes. The 81 unresolved source geometries still prevent an archive-absence
claim. None of the selected lift/moment runs has an average Re of exactly 200000
or a published Alpha row of exactly 5 degrees. An average is not per-row Re;
Mach, transition/Ncrit, and model-label frame equivalence remain unbound despite
quarter-chord moment reporting on the experiment side. No rounding, interpolation,
drag stitching, or numerical correction was used.

**Disposition: all three are referred for the frozen query, with zero qualified
unseen cases.** The [preflight tests](../results/kaggle/cal-qualification-preflight-v1/tests.log)
passed all 145 checks. No raw archive was read, no new reference was downloaded,
and no model or solver ran. Keep these as prepared experimental references, but
do not spend another pass on nearby CAL rows for this query. For the next lead,
require a machine-readable run tied to the analyzed contour and explicit settings
and conventions before acquiring or screening the rest of the case. Keep a
computational reference distinct from wind-tunnel evidence and require strict
identity clearance before any unseen claim.

### Verified Review Prototype

```bash
python -m src.screening_review --demo \
  --cached-candidates results/kaggle/screening-shortlist-demo-v1/screening-shortlist/candidates.csv \
  --cal-reference-batch results/kaggle/screening-review-prototype-v1/cal-reference-batch-v2/cal-reference-batch.json
```

The CLI reuses the hash-pinned development shortlist without fitting, inference,
or new ranking. The [five-request demo](../results/kaggle/screening-review-prototype-v1/review-demo.json)
returned one historical within-corpus estimate, one exact-key miss, and three
CAL reference referrals with evidence pointers and missing qualification gates.
The [six-request failure smoke](../results/kaggle/screening-review-prototype-v1/review-failure-smoke.json)
injected a preparation failure and a malformed request without dropping cases
or changing the healthy dispositions. **96 focused tests passed** on private
cloud CPU; the [verification receipt](../results/kaggle/screening-review-prototype-v1/cloud-validation.json)
records the input and output hashes. The CLI reports supplied receipt pointers;
it does not independently verify arbitrary caller-provided artifact files.
Verified unseen cases, new inference calls, fits and solver runs are all **0**.

## Decision And Next Work

The report milestone is delivered, but current predictions are **not satisfactory
for automatic trust/fallback decisions** under these new budgets. The experimental
candidate remains unpromoted under its existing worst-geometry check. No automatic
new solver execution was enabled.

1. Investigate the identified moment and low-Re/high-incidence failures, prioritizing
   source conventions, data quality and physics mismatch before broad retraining.
2. Improve verified data/model error discrimination rather than retuning the same
   scores or weakening budgets; the fixed primary-condition recalibration also failed.
3. Qualify a small external reference-backed cohort and full-source identity before
   claiming unseen accuracy or expanding to the proposed 20-candidate pilot.

## Reproducibility And Sources

Verified cloud artifacts are under `results/kaggle/bounded-validation-v1/`. The
execution snapshot SHA256 is
`2f76e6b60a5a1bf6e0037d38ce86014a58c55af2bf9c31fc798725428fab9b78`.
The report does not claim that the complete repository test suite was run.

- [UIUC LSAT Volume 1](https://m-selig.ae.illinois.edu/uiuc_lsat/Low-Speed-Airfoil-Data-V1.pdf).
- [UIUC low-Re testing methodology](https://m-selig.ae.illinois.edu/pubs/SeligDetersWilliamson-2011-AIAA-2011-875-LRN-AirfoilWindTunnelTesting.pdf).
- [NASA lift equation](https://www1.grc.nasa.gov/beginners-guide-to-aeronautics/lift-equation/).
- [NASA drag equation](https://www1.grc.nasa.gov/beginners-guide-to-aeronautics/drag-equation/).
- [NIST exact binomial interval construction](https://www.itl.nist.gov/div898/handbook/prc/section2/prc241.htm).
- [Foil.tools API documentation](https://foil.tools/api-docs).
- [Foil.tools validation and limitations](https://foil.tools/validation).
