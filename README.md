# Airfoil ML Surrogate

**Rapid aerodynamic screening, with reference-data and physics-solver support where the surrogate is insufficient.**

## Screen your own airfoils

On this Mac, double-click **Airfoil Workbench.command** in Finder. It opens a
local browser tab with a computed NACA 0012 example. From a terminal in the
repository, the equivalent command in the project environment is:

```bash
python -m src.workbench
```

For a fresh checkout, create a Python 3.10+ environment and install
`requirements.txt`. The workbench includes the frozen inference arrays and runs
offline. Keep the launcher terminal open while using it. Press Ctrl+C to stop.

1. **Supply a shape or batch.** Drop one or more `.dat`, `.txt`, `.csv`, `.png`,
   or `.jpg` files together. The first custom input replaces the starter example.
   **NACA** accepts designations such as `2412, 23012, 63-212, 64A410`. **Paste**
   takes coordinate text. **Draw** accepts points or strokes on the upper and
   lower surfaces. Use **Add to batch** to mix input types, or predict the
   current input directly.
2. **Set the operating point.** Supply Re directly or choose **Chord and speed**
   to calculate `Re = Vc/ν` from metres, metres/second and kinematic viscosity
   in m²/s. Check the viscosity for your fluid. Enter an angle in degrees, a
   comma-separated list, or the two endpoints and point count of an angle sweep.
   The same conditions apply to every shape. The workbench assumes steady 2D,
   incompressible, free-transition flow and accepts positive `Ncrit`.
3. **Click Predict coefficients.** Inspect the sampled section and the table of
   `Cl`, `Cd`, `Cm`, and signed `Cl/Cd`. **Download CSV** includes full-precision
   values, conditions, input format, model source, and any review reason for
   every requested row. A geometry or numerical referral has blank coefficients.
   **Run angle sweep** draws `Cl` and `Cd` versus α for the selected section.
   Every dot is a model evaluation, including the endpoints. The highlighted
   extrema apply to the sampled angles. Missing estimates leave breaks in the curves.

Four-digit sections use the analytic thickness and camber laws. Five-digit
sections use the normal or reflexed mean line, e.g. `23012` and `23112`.
The classic 63–67 and modified 63A–65A families use the published PDAS mapping
tables and mean-line equations. `63(2)-215` and compact `632215` are accepted.
The single-digit design-bucket annotation describes the nominal designation and
does not establish an achieved drag bucket. Standard 6-series loading defaults
to `a=1`; supply another value as `63-212 a=0.5`. A-series uses its modified
`a=0.8` line. For an ambiguous five-digit string such as `63012`, write `63-012`
to select the 6-series. For a modified or as-built specimen, upload its actual
coordinates. Local mapping constants are the 201-station EPS1–8 and PSI1–8
arrays in `epspsi.f90`. [PDAS NACA456 program and examples](https://www.pdas.com/naca456download.html)

Coordinate input accepts a Selig tail–nose–tail contour, native Lednicer branch
counts and coordinates, or three columns `x, y_upper, y_lower` on common stations.
Use consistent length units for x and y. For a raster sketch, supply one dark,
closed outline or filled silhouette on a light or transparent background, nose
left, with a horizontal chord and a margin. Crop away text, axes, and other
objects. Digitization follows the visible edges or stroke centres and approximates
the leading edge to a pixel. Inspect the **Section profile** for the shape the
model actually received. Small pixel changes near the nose or tail can affect
the coefficients. Original coordinates give the more reproducible input.

The workbench uses the validation-selected **CPU Huber** checkpoint from run
`20261018T115938507650Z`. Its data-only bundle contains the original weights,
biases, reflection signs, and fitted scale/offset arrays. It uses the repository's
NumPy forward pass. The historical 116,484-row held-out-ID test reported `Cl`,
`Cd`, `Cm` R² of **0.9871, 0.8766, 0.9369**. The test was subsequently inspected.
New uploads receive unqualified screening estimates. Use a matched reference
to confirm finalists. The separate reference-first CLI can reuse an exact cache
hit and select the same model on a miss with `--pinned-model`.

The workbench flags features outside the marginal training ranges and lists
their names in the CSV. The 108 geometry ranges come from the 572 fitted
geometry IDs in the pinned run and their model reflections, at model float32
precision. No coefficient target is used for this diagnostic. Falling within
the ranges provides no calibrated confidence level. Nominal NACA 0012, 23015
and 63-212 occur in the training split, covering all three families.

### Worked comparison with an archived contour

The following replay uses the actual upper and lower branches from the NASA
archive member `json/naca6412-il - NACA 6412.json`, a historical test ID, at
Re 200,000 and Ncrit 9. Each pair gives the XFOIL-associated source label and
the pinned model estimate. These are three selected points on one contour.

| α | Cl source / ML | Cd source / ML | Cm source / ML |
|---:|---:|---:|---:|
| 0° | 0.6441 / 0.6901 | 0.01267 / 0.01262 | −0.1398 / −0.1512 |
| 5° | 1.1890 / 1.2176 | 0.01511 / 0.01415 | −0.1370 / −0.1404 |
| 10° | 1.5754 / 1.5232 | 0.02114 / 0.02426 | −0.1076 / −0.1007 |

At 10° the drag estimate was about 14.8% high. Entering the nominal designation
`6412` generates a different contour representation. At 5° that input gave
`Cd = 0.06016`, versus `0.01415` for the archived coordinates. Their sampled
maximum thicknesses agree to about 0.001 percentage point of chord, while
their nose-radius descriptors and trailing-edge samples differ. A designation
alone cannot reproduce a particular reference specimen or its error.

## Goal

The project synopsis defines the aim as reducing the time and computational cost of
airfoil analysis through machine-learning predictions of aerodynamic characteristics.
The objective is not to replace every simulation or maximize one aggregate R² value.

The intended workflow is to batch-screen many geometries and operating points,
identify where predictions are sufficiently useful for the task, and refer uncertain
or unsupported cases to existing reference data or, when eligible, a physics solver.
Useful acceleration must be measured together with prediction error, referral quality,
and the computational cost of the remaining reference work.

This follows the local `synopsis minor project (1).pdf`: geometry-based modelling,
comparative regression models, computational efficiency, unseen-geometry validation,
and pressure prediction/visualization where feasible.

## Current Status

| Available | Not yet qualified or automated |
|---|---|
| Geometry-derived features and Cl/Cd/Cm regression models | A calibrated prediction-time acceptance/referral policy |
| Portable NumPy inference from saved neural models | Guaranteed error bounds or confidence percentages |
| Geometry-disjoint development folds and paired experiments | An end-to-end surrogate-plus-CFD service or measured solver speedup |
| Raw clipping, ensemble disagreement, geometry-support, and offline risk/coverage diagnostics | A validated surrogate pressure-distribution output |
| Matched-condition screening and reference-backed shortlist evaluation | A universally reliable ranking or automatic design-selection policy |
| Reproducible source snapshots, saved predictions, and audit receipts | Automatic production promotion of the latest experimental models |

The models can provide research screening estimates. Low disagreement or proximity
to training shapes is not, by itself, evidence that a prediction is accurate.
Historical model decisions and the pinned reference remain unchanged.

## Approach

1. **Validate the request.** Check geometry, units, coefficient conventions, and
   operating-condition scope. Invalid geometry is not made valid by low uncertainty.
2. **Reuse references or batch predictions.** Prefer suitable exact-condition cached
   references when available. Otherwise reuse geometry features across operating points
   for fast surrogate screening. Model inputs are shape and flow features, not airfoil IDs.
3. **Assess applicability.** Combine whole-profile similarity, camber/thickness and
   other descriptors, operating conditions, raw numerical diagnostics, and ensemble
   information. The acceptance rule must be calibrated and independently evaluated.
4. **Retain or refer.** Qualified estimates support fast screening. Uncertain cases
   are deferred for reference evaluation, not silently dropped or declared bad designs.
5. **Use existing data first.** Seek suitable published polars, measurements, or CFD
   for the exact geometry and required conditions before considering a new simulation.
6. **Validate decisions.** Important finalists need appropriate reference confirmation;
   an optimizer or ranking procedure can exploit surrogate errors.

The automatic routing part is a target workflow, not an already validated capability.
Known difficult airfoils remain in evaluation. We do not improve reported accuracy by
removing them, nor assume a name-based blacklist will generalize to new geometries.

## Current Results

The latest selective-floor Cdp ensemble was evaluated on **538,380 out-of-fold rows
covering 572 canonical-training geometries**. Every row was evaluated once per ensemble;
the original canonical validation/test partitions were not scored by this study.

| Target | Pooled OOF R² | RMSE | Median relative error |
|---|---:|---:|---:|
| Cl | 0.9873 | 0.08479 | 4.32% |
| Cd | 0.8983 | 0.009512 | 6.11% |
| Cm | 0.9245 | 0.01375 | 9.73% |

These are full-population development scores, not accuracy guarantees or percentages
of trustworthy predictions. The candidate has no observed inverse-limit clipping,
but fails a frozen worst-geometry drag regression check. It was not promoted.

The offline referral analysis illustrates both opportunity and limitations: retaining
95% of rows by a combined input-support/disagreement ranking reduces retained Cd RMSE
to **0.00723**. However, about **30.3% of those retained rows exceed an illustrative
10% Cd-error budget**. Retained coverage is not confidence, and these inspected data
do not validate an operational gate. See [validation and reliability](docs/validation.md).

A cached-data screening demo at Re200000, Ncrit9, and Alpha5 degrees reduced each
initial review pool from 85/85/88 airfoils to ten, recovering 5/5, 3/5, and 5/5 of
the respective reference top-five sets. Risk-prioritized review did not improve
retrieval over the same-budget score-only control. Named lists and all nine query
outcomes are in the [screening demonstration](docs/validation.md#screening-and-shortlist-demonstration).
These are development results and reference-work counts, not measured CFD savings.

Live cloud CPU inference reproduced all nine query rankings from the saved models.
At the primary query, three-member batched inference took **11.3-12.2 ms** for
85-88 airfoils; feature assembly and ranking brought screening to **29.6-30.5 ms**.
Batch inference was about **16 times faster** than one-at-a-time model calls. However,
exhaustive cached-reference lookup took only **4.7-5.0 ms**, versus **34.2-35.1 ms**
for screening plus ten lookups. Use matching cached data directly when available;
this benchmark does **not** measure acceleration over a physics solver. Timing scope,
startup costs, and limitations are in the [live benchmark](docs/validation.md#live-screening-timing-results).

The project also records the pinned model's 4.726 s for 116,484 prepared operating
points alongside published XFOIL, viscous RANS, and metered Euler CFD workloads.
The comparison identifies each machine, output, timing boundary, and available
energy measurement. [Solver and ML cost comparison](docs/validation.md#computational-cost-of-published-solvers-and-the-pinned-model)

Primary UIUC E387 (E) experimental reductions have also been recovered with
run identities, published precision, and unavailable-moment flags preserved.
The lift/moment and drag runs remain separate and are not qualified for matched
model scoring. See the [experimental recovery report and graphs](docs/bounded-validation-report.md#primary-experimental-reference-recovery).
The follow-up [as-built contour and frame audit](docs/bounded-validation-report.md#as-built-table-and-frame-recovery)
recovers 92 published measured-coordinate rows without repairing or transforming
the raw contour; model-source frame and full-source identity gates remain open.
The [full-source identity investigation](docs/bounded-validation-report.md#full-source-identity-investigation)
now records native-coordinate shadow comparisons across all 825 source members,
without promoting the 81 strict exclusions or claiming physical novelty.

The final report also compares frozen Fold-0 ensemble predictions with the E387
(E), CAL2263m, CAL1215j, and CAL4014l wind-tunnel runs at their mean Reynolds
numbers, assuming `Ncrit=9` with a sensitivity check at `5`. These comparisons
are exploratory. The selected CAL runs contain lift and moment only, and E387
drag comes from a separate run. The pressure plots use archived `Cp` for NACA
6412 at 0°, 5°, and 10°.

## Data And Scope

- Source: the NASA `airfoil-learning` archive, with XFOIL-associated AirfoilTools polars.
  These labels are not automatically experimental or CFD ground truth.
- **825 source cases**, of which **818** contribute the **768,542** processed rows.
  Seven source cases without usable polars still count as belonging to the dataset.
- Geometry uses a shared chord transformation and sampled thickness/camber profiles,
  plus scalar descriptors. The current input has **113 features**, including angle
  features, log Reynolds number, and Ncrit. The neural wrapper appends two angle
  features, giving its first layer **115 inputs**.
- Geometry is nondimensionalized by chord. Dimensional chord is reference metadata
  and contributes through Reynolds number; it is not an independent learned feature.
  The model has no independent Mach input and does not establish compressible,
  three-dimensional, or unsteady-flow validity.
- Cdp is experimental auxiliary supervision, not an input or a pressure-field output.
  The public primary quantities are Cl, Cd, and Cm.
- Geometry-ID separation is not a guarantee that every related shape family or near
  duplicate is withheld. Current development folds have also been repeatedly inspected.

## Cloud-First Execution

Training, experiments, computational analysis/validation, and simulations should be
attempted on cloud resources first. Local compute is a fallback only after cloud
execution is found infeasible or unsuitable and the reason is documented. Repository
editing, inspection, orchestration, and cleanup remain local work.

Kaggle is the established ML execution path; cloud CPU is sufficient for fit-free
tests and offline analysis. Physics jobs may need a more suitable persistent cloud
runtime. OpenFOAM locally is a fallback, not the default next step.

Portable dependencies are in `requirements.txt`; cloud fitting additionally uses
`requirements-kaggle.txt`. Python 3.10+ is supported; 3.12 is used in the validated
workflow. In a prepared cloud runner:

```bash
python -m pip install -r requirements.txt
PYTHONDONTWRITEBYTECODE=1 python -m pytest -q -p no:cacheprovider -m 'not gpu and not cloud_fit'
python -m src.training.reliability_analysis --help
```

Real fitting tests have separate Kaggle opt-in guards. These guards do not make local
execution the preferred policy. Do not install or import local PyTorch merely to
inspect portable model outputs.

The local driver can inspect and retrieve an existing cloud job:

```bash
python -m src.utils.kaggle_sync status <owner>/<kernel-slug>
python -m src.utils.kaggle_sync pull <owner>/<kernel-slug>
```

Kernel push starts another run; it is not a status check. Source staging is private
by default and allowlisted, excluding credentials, personal reports, and raw archives.
Retain source/data hashes and check that scheduled monitoring remains active after
an interrupted session; a requested accelerator is not proof of utilization.

## Independent Solver Validation

No new simulation is approved by a low-confidence prediction alone. For this project:

1. The airfoil must be absent from the **entire source dataset**, including the seven
   unusable cases, aliases, transformed copies, and relevant near-duplicates. Being
   absent from a training fold is insufficient.
2. Search for suitable matching online data first and record its coverage/provenance.
3. Only if the required suitable data are unavailable may an eligible new geometry
   proceed to a separately planned, bounded physics run.

Known dataset airfoils should use their available references for error diagnosis;
they are not eligible for new project simulations under this policy. PyFR on cloud
and OpenFOAM on cloud or, if necessary, a local fallback are future options, not
automatic ground truth. See [the solver-validation plan](docs/solver-validation.md).

## Batch Screening

### Review-Only Prototype

Use the standard-library CLI to review the existing frozen shortlist estimates
alongside the CAL reference preparation results. This path does not load a model
or reinterpret the experimental data as a matched reference:

```bash
python -m src.screening_review --demo \
  --cached-candidates results/kaggle/screening-shortlist-demo-v1/screening-shortlist/candidates.csv \
  --cal-reference-batch results/kaggle/screening-review-prototype-v1/cal-reference-batch-v2/cal-reference-batch.json
```

The demo includes one exact cached development hit, one cache miss, and the
three CAL cases. The input CSV must match the frozen shortlist hash. The cache
hit is a historical within-corpus estimate, not validation; misses and external
cases get explicit reasons with no new scores. Omit either evidence option to
see the corresponding referrals without that input. JSON goes to stdout unless
`--output` names a new file.

For custom batches pass `--requests requests.json` instead of `--demo`. The keys
are exact identifiers, not approximate geometry or operating-condition matches:

```json
{
  "schema_version": 1,
  "requests": [
    {"request_id": "cached", "kind": "cached_development", "cell_id": "fold_0_alpha_4", "geometry_id": "mh116-il - MH 116  9.84%"},
    {"request_id": "cal", "kind": "external_reference", "case_id": "cal2263m_clean"}
  ]
}
```

An external receipt documents preparation only; it cannot clear identity,
physical matching, or unseen status. **96 focused cloud tests passed.** The
[recorded demo](results/kaggle/screening-review-prototype-v1/review-demo.json)
returned one cached estimate, one cache miss, and three reference referrals.
The [failure smoke](results/kaggle/screening-review-prototype-v1/review-failure-smoke.json)
retained all requests after an injected preparation failure and a malformed
request. Verified unseen cases: **0**. See the
[CAL evidence and remaining gates](docs/bounded-validation-report.md#cal-reference-preparation).

### Reference-First Interface

`python -m src.screening` provides a reference-first research interface. It accepts
raw inline branches or explicitly declared Selig/Lednicer files, prepares geometry
features once, and groups requests by exact operating conditions. Run computational
work in a prepared cloud workspace, not as a local validation workload.

A minimal request file is:

```json
{
  "schema_version": 1,
  "conventions": {
    "alpha_reference": "normalized_chord",
    "force_axes": "wind",
    "moment_reference": "quarter_chord",
    "flow": "steady_2d",
    "transition": "ncrit"
  },
  "geometries": [
    {"geometry_id": "section-a", "geometry": {"format": "lednicer", "path": "section-a.dat"}}
  ],
  "requests": [
    {"request_id": "a-5deg", "query_id": "re200k-5deg", "geometry_id": "section-a",
     "Alpha": 5, "Re": 200000, "Ncrit": 9, "Mach": 0}
  ]
}
```

Geometry file paths are relative to the request file and must remain within its
directory. Inline geometry uses `{"format": "inline", "upper": [[x, y], ...],
"lower": [[x, y], ...]}`. Lednicer branch counts and separate native endpoints are
preserved; the interface never guesses the format or closes gaps.

Reference-only screening needs no model:

```bash
python -m src.screening --requests requests.json \
  --references references.json --output-dir results/screening-reference-only
```

Omit `--references` to export input fingerprints and unresolved requests without
inventing coefficients. A reference cache has `schema_version: 1` and a `records`
list. Each record supplies `geometry_sha256` from the same input version, the four
conditions and complete `conventions` above, `Cl/Cd/Cm`, `reference_id`, `source_url`,
and `kind` (`xfoil`, `experiment`, or `cfd`; `synthetic_fixture` is for tests only).
Only exact input-fingerprint/condition/convention matches are reused. Names,
rounded conditions, transformed copies, or nearby geometries are not cache matches.
Supplied provenance is retained, not automatically certified as suitable reference truth.
Additional transition/trip, roughness, or other unsupported physical settings are
not ignored: requests remain physics referrals and incompatible cache schemas are rejected.

For missing references, an experimental model can be selected explicitly by adding
**all** of `--model-run`, `--model-receipt`, `--model-receipt-sha256`, and `--fold`
(`0`, `1`, or `2`). The supported bundle is the previously verified selective-floor
study, not a production default. The receipt digest must come from independently
trusted verification, not from an arbitrary file accompanying executable model data.
No fold is chosen by its results and no fitted scaler is recomputed.

Outputs include every request in `candidates.csv` and `screening.json`, score-only
top-five `shortlist.csv`, top-ten `initial_review.csv`, `deferred_review.csv`, and
artifact hashes. Numerical failures are isolated from healthy requests. Invalid
geometry, unsupported physics, saturation, and missing evidence remain explicit
referrals, never silent row drops or automatic design rejection. Small pools and
mixed reference/model rankings are marked. Disagreement is not calibrated confidence;
all finalists still require appropriate confirmation. Training-source conventions
remain incompletely reconciled, and this interface neither checks full-source novelty
nor authorizes simulations.

Cloud verification passed **623 scoped tests**, plus **173 interface/registry tests
on pandas 3**. A saved-model smoke check retained all 22 synthetic requests, reused
one matching test reference, estimated 18 eligible requests, and preserved three
geometry/physics/numerical referrals. Reference-only execution loaded no models.
These checks establish interface behavior, not fresh-airfoil accuracy or confidence
qualification. The [native-coordinate review](docs/solver-validation.md#native-coordinate-reconciliation)
retains the 81 unresolved source-identity cases.

An [identity-only shadow proposal](docs/solver-validation.md#identity-only-shadow-proposal)
is frozen separately from the production registry. Cloud checks passed 28 synthetic
clone replays, with maximum normalized distance `4.66e-16`, plus perturbation and
conditioning checks. These are numerical-method tests, not novelty qualification.
The [S9104 reference audit](docs/solver-validation.md#s9104-qualification-gates)
still lacks the analyzed 160-point contour and full numeric polar; its author-linked
`.txt` is coordinates, not coefficient data. No model/reference comparison was run.

## Next Milestones

The [bounded validation report](docs/bounded-validation-report.md) now records
adaptable research budgets and six cloud-generated graphs. The selective candidate
passes all three budgets on **41.50%** of the full OOF rows and **48.94%** at the
primary exact query. These are source-label pass rates, not prediction confidence.
S9104 is excluded from the new independent-reference cohort; foil.tools supplies
secondary NeuralFoil estimates, and no confirmed S9104 training record was deleted.
The Kaggle audit synchronizes the profile, disposition, report and unchanged-table
receipt. Automatic trust/solver routing and the proposed 20-candidate unseen pilot
remain unqualified and are not enabled.

The follow-up [joint-risk audit](docs/bounded-validation-report.md#joint-gate-audit-result)
found no useful threshold under its fixed row/geometry error constraints: both
methods referred all audit rows. Moment-only failures were the largest single-target
category, and low-Re Ncrit9 regions were particularly difficult. Three diagnostic
risk models were fitted without refitting the aerodynamic models; the numerical
guard check preserved all source scores and decisions exactly. No confidence or
automatic solver policy was promoted.

The [fixed primary-condition follow-up](docs/bounded-validation-report.md#primary-condition-recalibration-result)
also found no usable threshold with unchanged budgets and no refitting. A moment
review exposed unresolved scalar/geometry/session convention binding; model outputs
now identify their targets as unreconciled source-label estimates. Assumed endpoint
frame offsets had only weak associations with the existing moment residuals, so
no automatic moment, geometry or angle correction was applied.

- Specify application-specific load-error caps and independently validate the frozen
  research screening criteria.
- Validate a referral rule on geometry-separated calibration/audit data, reporting
  false accepts, unnecessary referrals, coverage, and performance on new families.
- Complete reference provenance and full-source identity coverage before any CFD job.
- Extend the live inference/lookup benchmark to raw-geometry preparation and eligible
  reference-evaluation costs; measure decision quality together with total workload.
- Extend pressure visualization from qualified reference/solver fields first; add
  surrogate pressure prediction only after separate data-quality and accuracy checks.

## Repository Guide

- `src/data`, `src/geometry`: ingestion, validation, and geometry/flow representation.
- `src/models`, `src/training`: models, experiments, evaluation, and reliability analysis.
- `src/screening.py`: reusable, reference-first research batch interface.
- `notebooks/v2_experiment_kaggle.ipynb`: cloud experiment entry point.
- `configs/`: frozen partitions and pinned reference evidence.
- `docs/validation.md`: current evidence, referral metrics, and calibration plan.
- `docs/solver-validation.md`: cloud-first, online-data-first independent validation.
- `docs/archive/`: historical notes, not current project instructions.
- `data/`, `results/`: preserve inputs, weights, predictions, and provenance; not clutter.

Detailed run narratives are preserved in the [documentation archive](docs/archive/README.md)
rather than appended to this project guide. The local synopsis and personal reports
are retained unchanged.
