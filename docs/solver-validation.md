# Independent Reference And Solver Validation

## Policy

This is a future validation/fallback plan, not an instruction to start simulations.
No airfoil has been approved for a new solver run by this document.

The surrogate supports rapid analysis; a referral means that another source of
evidence is needed, not that CFD is automatically required or automatically correct.
All computational work is cloud-first. Local execution is considered only after
cloud feasibility has been checked and a limitation is documented.

Two conditions are mandatory before any new project simulation:

1. **The geometry is absent from the entire source dataset.** Include all 825 source
   cases, not just 818 processed cases or the current training fold. The seven cases
   lacking usable polars are not eligible merely because their labels are missing.
2. **Suitable required reference data are unavailable after a documented online
   search.** Existing suitable data take precedence over a new simulation.

Known difficult dataset airfoils, including AH81, AH93, and L1003, may be diagnosed
using their existing/source records. They must not be simulated under this project
policy. Missing operating points on an already known geometry do not make it a new
airfoil; record the unsupported request rather than bypassing the restriction.

## Novelty And Data Search

Maintain a proposed validation registry before launching jobs. Each entry needs:

- Candidate identity, aliases, source URL/license, retrieval date, and original coordinates.
- Complete-source membership check, including skipped/raw cases.
- Geometry checks after consistent normalization: ordering, reversed surface traversal,
  translation, rotation, scale, reflected copies, and near-duplicates. A renamed or
  rescaled known airfoil is not independent validation.
- Versioned comparison tolerances and any ambiguous match. Unresolved identity is
  **not** verified novelty; no candidate should be declared unseen from its name alone.
- Requested Alpha/Re/Mach/transition/reference conventions and their data coverage.
- Public search results and why any available data are unsuitable for the intended test.
- Final status: use existing reference, ineligible, unresolved, or eligible for a
  separately approved bounded simulation.

Candidate sources include the [UIUC coordinate database](https://m-selig.ae.illinois.edu/ads/coord_database.html),
[UIUC low-speed tests](https://m-selig.ae.illinois.edu/uiuc_lsat.html), and primary
experimental/CFD publications with accessible geometry and conditions. Many familiar
UIUC/NACA airfoils are already in the source corpus. None is presumed novel here.

"No suitable data found" should describe the search performed, not claim exhaustive
proof that no online data exist. Data for a similar airfoil can inform screening,
but must not be presented as reference truth for a different geometry.

## Registry Implementation Plan

The registry's first qualification step is a cloud-CPU identity audit, not a solver
run. Read every geometry document in the public source archive, including cases
without usable polars. The currently used archive fingerprint is
`6c052006c8002c6852c4e118c85dcc8a1676d1645f47153efbcda5a761b11e39`;
it must contain all 825 source cases. Do not silently discard unresolved geometries
and then call an unmatched candidate unseen.

Use the existing shared chord transformation, then compare raw upper/lower ordinates
on 201 fixed cosine stations without clipping away negative-thickness artifacts.
Record direct and reflected comparisons, aliases, original member/profile hashes,
geometry-quality flags, and the nearest source cases. Initial identity screens use
maximum ordinate differences of `1e-6` chord for numerical equivalence and `1e-3`
chord for near-duplicate referral. These are fixed engineering identity screens,
not calibrated physical-error limits or proof of mathematical uniqueness.

An exact/alias match is in-dataset; a near match requires review. An unmatched valid
candidate with a complete, resolvable corpus can at most pass a **provisional geometry
novelty screen**. Missing candidate coordinates, ambiguous source geometry, incomplete
corpus coverage, unresolved format, or unknown alias/identity evidence keep novelty
unverified. Suitable online references retain priority even when provisional novelty
passes. Recorded unsuccessful searches do not approve simulation budgets, numerical
fidelity, licensing, or reference conventions; those remain separate checks.

Public source data should be retrieved directly in the cloud and fingerprinted,
not bundled with personal files or uploaded through the normal source-code staging
allowlist. Registry outputs and cached coordinates are research evidence, with source
URLs and license status preserved; do not infer redistribution permission from public
access. No simulation is automatically authorized by the registry.

### Current Registry Evidence

The cloud audit matched the pinned archive SHA256 and inventoried **all 825 source
cases**, including **seven without usable polars**. The initial strict raw-ordinate
normalization screen resolved 744 geometries and flagged 81 as unresolved, including
leading/trailing endpoint ambiguities. These cases were not removed from the corpus.
Unmatched candidates therefore remain unverified; no candidate passed the full-source
novelty requirement and no simulation was approved.

Three public leads are retained, with downloaded-coordinate hashes and nearest-source
evidence in `results/kaggle/region-reference-review-v1/reference-registry/`:

| Candidate | Existing reference evidence | Qualification gap |
|---|---|---|
| [S9104](https://m-selig.ae.illinois.edu/uiuc_lsat/s9104/s9104.html) | Author-published XFOIL predictions, Re200000/Mach0/Ncrit9, plots and annotations | Full machine polar and exact reference/repaneling conventions need reconciliation |
| [Dawn One / HALE_03mod](https://arxiv.org/html/2503.16323v1#S4.SS1) | Published XFOIL/NeuralFoil curves and benchmark source | Raw DAT was converted to Kulfan before analysis; exact analyzed geometry and Alpha-linked labels are not established |
| [CAL2263m](https://m-selig.ae.illinois.edu/uiuc_lsat/Low-Speed-Airfoil-Data-V5.pdf) | Tabulated UIUC experimental lift/moment and wake-drag runs | Actual Re/Alpha grids and sweep branches differ; geometry, Mach/transition and Cm conventions need reconciliation |

The available references are **found but unqualified**, not declared absent. Download
dates or recent uploads do not establish dataset novelty. Neither unresolved geometry
nor inconvenient data formats are permission to launch CFD or claim independent
validation. The current registry is a fail-closed preparation tool, not a certified
novelty oracle or an aerodynamic benchmark.

The inspected upstream generator at NASA commit `f211e62fab6be125657d49c58fdce1bdeb0d12a8`
resamples each surface with PCHIP and then onto `x=0..1`; it does not establish that
these stored samples are the physical leading/trailing endpoints, and endpoint
coincidence is not enforced. Original coordinates and force-polar reference headers
are not retained in the final JSON. This identifies a representation/provenance gap,
not proof that the original airfoil or its coefficients are invalid. The inspected
code revision is not necessarily the exact execution that produced the archive.

The next cloud source-QA check measures supplied branch endpoints and the assumed
JSON chord transformation for every case, and plots the flagged cases without
closing gaps, changing identity tolerances, or altering model inputs. Original
coordinate and reference-convention reconciliation remains necessary before resolving
an ambiguity or correcting geometry/Alpha/Re/Cm relationships.

The cloud endpoint review completed measurements for all 825 source records and
produced 81 diagnostic figures for the previously flagged cases. Within that flagged
set, supplied leading-point gaps range from zero to **2.17% chord**, trailing-point
gaps from effectively zero to **23.39% chord**, and the assumed JSON chord rotation
from **-0.95 to +1.87 degrees**. These are representation measurements, not proof of
physical invalidity, source-label error, or a required Alpha correction.

For example, AH 93-W-480B has a large stored trailing gap; the flapped AH 81 case has
coincident stored leading/trailing endpoints and effectively zero assumed rotation.
Endpoint ambiguity therefore does **not** explain every model failure. Sampling,
hinge fidelity, operating-regime coverage, model bias, and reference conventions
remain separate hypotheses until tested with appropriate original evidence.

The source coordinates and registry identity limits were unchanged. None of S9104,
Dawn One, or CAL2263m is newly qualified as absent from the full corpus. Diagnostic
tables and figures are at
`results/kaggle/complete-region-guard-v1/source-endpoint-review/`; no simulation,
physical-geometry qualification, or automatic reference-data approval occurred.

### Native Coordinate Reconciliation

Read-only source inspection separates the 81 first endpoint-gate failures into
**78 leading-only, two trailing-only, and one failing both limits**. These are first
failures: passing the endpoint gate would still require the subsequent fold,
duplicate-abscissa, orientation, and identity checks. The two trailing-only cases
are AH93W480B and FX79W660A; S4096 exceeds both stored endpoint limits.

Original-coordinate leads do not automatically resolve these cases. UIUC's native
[AH93W480B](https://m-selig.ae.illinois.edu/ads/coord/ah93w480b.dat) and
[FX79W660A](https://m-selig.ae.illinois.edu/ads/coord/fx79w660a.dat) contours already
contain large trailing gaps. Downloading them is provenance evidence, not grounds
to close the sections or waive the identity gate. Original
[E387](https://m-selig.ae.illinois.edu/ads/coord/e387.dat) and
[E212](https://m-selig.ae.illinois.edu/ads/coord/e212.dat) contours have off-grid nose
samples, supporting investigation of sampling/extrapolation rather than an assumed
physical endpoint or angle correction. The exact archive ancestry remains unverified.

Format conversion can hide evidence. Native
[KC135B Lednicer coordinates](https://m-selig.ae.illinois.edu/ads/coord/kc135b.dat)
retain distinct first branch points `(0, 0.00536)` and `(0, 0)`. The separately
published standardized Selig contour omits the lower point. Sharing a contour's
remaining minimum-x sample between branches can therefore make its leading gap
apparently disappear without establishing physical or archive equivalence.

The registry now accepts **explicit** Lednicer input through `parse_lednicer`, with
exact integral branch counts, finite two-column rows, and preserved point membership,
order, and endpoints. It does not guess Selig, merge branches, close gaps, or repair
geometry. Unresolved source records retain structured endpoint diagnostics/failure
stages, and candidate reports expose the number of comparable versus unresolved
sources. These are evidence improvements; the original identity thresholds and
novelty decisions are unchanged.

The next binding step must connect native bytes, declared format, retained/discarded
points and a documented generation revision to each pinned archive member hash.
Supplementary originals must not replace unresolved stored profiles without that
binding. Persistent native-gap cases may require a separately reviewed comparison
method; none is introduced here. Until full-source comparison is established,
unmatched candidates and found-but-unqualified references remain unresolved.

The cloud native-coordinate check retrieved all six representative originals and
recorded their URLs, retrieval timestamps, formats, raw hashes, and endpoint evidence:

| Native source | Supplied-representation finding | Archive identity status |
|---|---|---|
| E387 and E212 | Profiles pass the current screen after explicit Selig parsing; sampled noses are off-grid | Original-to-archive binding unverified; stored profiles remain unresolved |
| KC135B | Native Lednicer branches retain the 0.536% leading gap; converted Selig omits the lower leading point | Unresolved; conversion is not reconciliation |
| AH93W480B | Native trailing gap approximately 23.39% chord | Unresolved under the unchanged gate |
| FX79W660A | Native trailing gap approximately 8.48% chord | Unresolved under the unchanged gate |
| S4096 | Native trailing gap approximately 6.23% chord | Unresolved under the unchanged gate |

A Selig contour's shared minimum-x sample is not certification of the physical
leading endpoint or chord axis. Neither the two parsable native profiles nor the
close endpoint agreement of other originals proves archive ancestry or compatible
force/moment/angle conventions. All **81 stored identity cases remain unresolved**;
source/model coordinates, thresholds, and novelty decisions were unchanged.

Execution evidence is at `results/kaggle/batch-screening-interface-v1/`, from the
private cloud job
[`airfoil-batch-screening-interface`](https://www.kaggle.com/code/purplray/airfoil-batch-screening-interface).
Source SHA256:
`377d27d59a6eb620ce4981caad1635bd19d5bac30cd955f2d139dcbe6cea684f`.
The run passed **623 scoped tests**, with 34 fitting tests deselected, and **173
interface/registry tests on pandas 3**. Its 22-request saved-model smoke check used
explicit fold 0 and a clearly labeled synthetic cache fixture, not reference-backed
accuracy validation. Healthy requests survived a numerical failure in another query;
reference-only execution loaded no model. No surrogate training, original holdout
scoring, pressure prediction, or solver run was performed. One optional cloud
`bottleneck` dependency warning remained in the pandas 3 check.

### Identity-Only Shadow Proposal

The frozen proposal and conditional reference protocol are in
[`configs/reference_validation_s9104_v0.json`](../configs/reference_validation_s9104_v0.json).
This is **not an adopted registry method**. Production normalization, identity
limits, model features, and all existing novelty decisions remain unchanged.

The proposed `branch_arclength_intrinsic_frame_v0` compares the two supplied raw
polylines without closing their leading/trailing gaps or sorting them by x. For
the comparison view only, consecutive duplicate points may be indexed out while
the original arrays, branch membership, endpoints, and hashes remain preserved.
Each branch must retain positive length and resolvable normalized arc-length knots.

Compute one shared line-measure centroid and covariance over both branches. For
segment vector `v`, length `l`, midpoint `m`, shared centroid `c`, and total line
length `L`, the covariance contribution is
`l * ((m-c)(m-c)^T + vv^T/12) / L`. The segment term matters; vertex averages and
midpoint-only covariance are not equivalent. Use locally anchored, diameter-scaled
arithmetic to reduce avoidable cancellation. Rotate to covariance principal axes
and normalize by the combined vertex-set diameter. This is an **identity frame and
diameter**, not a physical chord, Alpha correction, or moment-reference transform.

For each matched branch, evaluate differences at the union of both normalized
arc-length knot sets, with x/y linearly interpolated. Between adjacent union knots,
the difference is affine, so convexity makes its largest Euclidean norm occur at
an endpoint. This gives the paired-parameter maximum in exact arithmetic without
a uniform-grid blind spot. It is not a Hausdorff distance or globally optimized
rotation/reparameterization distance.

Enumerate four common coordinate sign choices, two branch assignments, and four
independent traversal choices: 32 representations. Reverse knots as `1-K` in
increasing order. Take the maximum across the two branches **before** minimizing
across representations; independently choosing a transform for each branch could
manufacture an invalid match. Scores are dimensionless after diameter normalization.
No old chord-based exact/near threshold is reused, and no new engineering match
threshold is selected in this proposal.

The synthetic numerical-clone replay target is `1e-10`, not an identity acceptance
budget. The relative eigenvalue gap is `(lambda_max-lambda_min)/lambda_max` with
positive `lambda_max`; a gap at or below `1e-8` is unsupported. That cutoff alone
does not guarantee the replay target: principal axes amplify covariance roundoff
near a tie. Ill-conditioned, boundary-uncertain, nonfinite, non-PSD, zero-length,
or collapsed-knot cases remain unsupported or numerically inconclusive, never
evidence of a mismatch or dataset absence. Detail already lost through coordinate
quantization cannot be recovered by normalization.

Cloud shadow tests cover open/closed trailing edges, unequal branch lengths,
rigid transforms, scale/reflection, nonuniform reversal/subdivision, duplicates,
localized perturbations, degenerate knots and eigenframe boundaries. Perturbed
shapes produce unthresholded distances only. Native-coordinate diagnostics remain
supplementary and cannot establish archive ancestry. Even zero shadow distance
does not certify physical orientation, dimensional equality, force conventions,
model support, or dataset novelty. Registry adoption and qualified full-source
coverage require a separate reviewed execution protocol.

The completed cloud shadow check passed **28 numerical-clone replays** covering
open/closed trailing edges, rigid transforms, scale/reflection, branch order, and
nonuniform collinear subdivisions/duplicates. The largest diameter-normalized
clone distance was **`4.66e-16`**, below the frozen `1e-10` replay target. Four
unthresholded perturbation checks were reported. Four degenerate fixtures remained
unsupported; six eigenframe cases checked unsupported and inconclusive boundaries
alongside a supported, well-conditioned control.

| Injected displacement / original diameter | Shadow distance |
|---:|---:|
| `1e-4` | `8.16e-5` |
| `1e-3` | `8.16e-4` |
| `1e-2` | `8.15e-3` |
| Localized `1e-2` peak with support about `3.96e-7` in native fixture units | `1.41e-2` |

These are controlled polygonal fixtures, not calibrated duplicate thresholds or
airfoil decision-quality results. The local peak changes line measure and paired
correspondence; its score is not an isolated physical displacement estimate. The
conditioning indicator is explicitly heuristic, not a validated numerical-error
bound. Near-isotropic, collapsed-knot, and already-quantized inputs remain unresolved.
No source archive was reclassified and the 81 unresolved source cases remain so.

The exact prototype is retained as a cloud artifact, not installed as a production
module, at `results/kaggle/identity-shadow-review-v3/identity-shadow-prototype.py`.
The [private cloud review](https://www.kaggle.com/code/purplray/airfoil-identity-shadow-review)
records protocol SHA256
`360a483c113a7dc16a815185044fadbf81a29fbbec7aaa26d5325f384376163a`
and prototype SHA256
`934c661449e722445fb07652d059bd81d0f096303e16fecf5bc7ad5b9e7a412b`.
Production source hashes and all legacy gates were checked before and after
execution; no model calls, fitting, or solver runs occurred. Earlier fixture/error
evidence remains separate. Numerical replay does not authorize method adoption.

### S9104 Qualification Gates

The [author page](https://m-selig.ae.illinois.edu/uiuc_lsat/s9104/s9104.html)
identifies XFOIL **6.96**, Re200000 and Ncrit9; the sweep plot also labels Mach0.
The original author DAT contains **81 contour points**, but the author states that
analysis used **160 points** after `ppar | n | 160`. The downloadable original is
therefore not established as the exact analyzed contour. The database DAT and
author DAT have separate headers and byte hashes; their URLs must not be assigned
the same retrieval fingerprint without checking.

The inspected author/archived pages and linked code trees did not supply a complete
machine polar or the 160-node analysis export. An Alpha-linked table embedded in
an image is not a machine-readable polar. Neither that annotation nor the textual
maximum-lift claim is transcribed, digitized, interpolated, or used as an accuracy
row. Search limitations and missing files do not prove that no suitable data exist
anywhere online, and they do not authorize generating a new reference.

The [official XFOIL primer](https://web.mit.edu/drela/Public/web/xfoil/xfoil_doc.txt)
documents general conventions, not this session's confirmed settings. Alpha and
wind-axis forces relate to the Cartesian geometry; implied unit-chord normalization
and the default Cartesian moment point `(0.25, 0)` are not automatically the
physical normalized-chord conventions of the screening interface. Viscous drag
uses Squire-Young wake extrapolation. `Ncrit=9` and plotted transition locations
do not establish prescribed trip inputs. The full PPAR/NORM state, source geometry
version, moment point, trip inputs, sweep history and available convergence/build
provenance remain unconfirmed. XFOIL 6.96 coordinate exports use seven significant
digits, so export precision must be documented rather than assumed bit-exact.

The conditional audit is frozen at Alpha5 degrees, with Alpha0/10 only if exact
qualified rows exist, Re200000/Mach0/Ncrit9, and explicit research fold 0. It reports
coefficient discrepancies, not engineering acceptance or calibrated confidence;
one airfoil cannot supply a top-five recall evaluation. No model/reference run
occurs until the required geometry/polar/configuration bindings, model-convention
compatibility, and full-source identity prerequisites are met. No case is silently
substituted after searching. An existing author analysis bundle is needed to clear
these gates; no solver reference is regenerated by this work.

The bounded cloud retrieval completed all **seven consulted sources**, including
the author page, original/database DATs, plot, official XFOIL documents, and the
author-linked `s9104.txt`. The latter is another **81-point coordinate contour**,
not a machine polar; its `.txt` extension does not establish coefficient data.
The author DAT still matched the previously recorded byte hash. Download headers,
hashes, links, and self-traversal shadow diagnostics are preserved in
`results/kaggle/identity-shadow-review-v3/s9104-qualification.json`.
This check did not locate or qualify a full polar, analyzed 160-node geometry,
session/configuration binding, or full-source novelty. The coefficient comparison
is therefore **deferred**, with no fabricated errors or shortlist-recall figures.

### Current S9104 Disposition

The final API check through [foil.tools](https://foil.tools/api/v1) supplies numeric
polars, but the provider documents them as NeuralFoil large-model estimates. They
are secondary model evidence, not the bound author XFOIL analysis or experimental
truth. The provider's sampled geometry and catalog defaults do not clear the
analyzed-geometry, transition/moment/normalization or novelty prerequisites.

Under [`configs/bounded_screening_v1.json`](../configs/bounded_screening_v1.json),
S9104 is **excluded from the new primary independent-reference cohort**. Earlier
protocols and retrieval evidence remain preserved. The 825-case source inventory
has no matching name/alias record; geometric absence is still unqualified, so no
unrelated source case was deleted. The main Kaggle training tables are unchanged.
The private bounded audit synchronizes the updated reference disposition and
records table hashes. See the [report and graphs](bounded-validation-report.md).

## Recovered E387 Experimental Evidence

The acquisition-only
[`reference_recovery_v1` protocol](../configs/reference_recovery_v1.json)
completed on 2026-11-25 with seven public-source requests on private Kaggle CPU
and 21 scoped parser tests passed. Original experimental reductions for the clean
**E387 (E), Y. Tinel** model, the primary Selig/McGranahan 2004 report, nominal
geometry, and data-license/attribution material are retained under
`results/kaggle/reference-recovery-v1/`. The filename's `_c_` is not evidence that
the export belongs to E387 (C); its header identifies model E.

The frozen near-Re200000 selection is **61 lift/moment rows** from `bm04978.dat`
at average Re200083 and **19 drag rows** from `bm04979.dat` at average Re199879,
both reduced with `C10.20`. These are separate runs, not a simultaneous joint polar.
All seven lift/moment and six drag blocks preserve numeric tokens, run identity,
reduction version and sweep order. There is no sorting, interpolation, nearest-query
substitution, graph digitization, or joint-row assembly.

The primary report's Appendix B, printed page 120 (PDF page 141), marks all **21**
moment entries in `BM05121` as N/A; the text reduction contains numeric entries.
The parser retains the original numbers but marks them unmeasured/unusable, rather
than using them as truth or deleting rows. All eight spanwise drag values are also
retained; their spread is not a universal uncertainty bound.

Appendix A, printed page 110, supplies actual as-built coordinates; that original
acquisition job did not transcribe them. The follow-up
[`reference_geometry_v1` protocol](../configs/reference_geometry_v1.json) now recovers
**92 actual E387 (E) rows** as 57 first-column and 35 continuation-column rows from
the PDF text layer, preserving six-decimal tokens, positions and raw contour order.
The nominal DAT is not substituted for the measured model. The sampled minimum
`(0.000002, 0.000164)` is reused only in an explicit branch index view, not certified
as physical LE/Alpha zero. The raw trailing endpoints remain unequal/open; the view
has an assumed chord rotation of -0.00527133 degrees and normalized tail gap0.00126869.
Neither constitutes a source-angle correction or permission to close/repair geometry.

The primary report documents **quarter-chord Cm**, chord-based Re and potentiometer
Alpha, but source-label frame equivalence is still unqualified. Printed page 26
also documents assumed **Cd0.04** in lift-run wake-blockage correction, rather than
joint measured drag. These reductions are retained, not numerically reversed.
The follow-up passed **41 scoped tests** on offline cloud CPU with no new reference
downloads/model fits/inference/solver runs, and provides a separate character-level
verification receipt in `results/kaggle/reference-geometry-verification-v1/`.
See the [as-built contour and frame report](bounded-validation-report.md#as-built-table-and-frame-recovery).

The subsequent [full-source identity investigation](bounded-validation-report.md#full-source-identity-investigation)
uses the user-approved private raw input and
[`full_source_identity_v1`](../configs/full_source_identity_v1.json). All **825**
original members and native coordinate arrays are retained, including seven
without usable scalar polars. **138 scoped tests** passed. The old **744** comparable
profiles reproduced their cached hashes and all **81** strict exclusions remain
unchanged: 78 leading-gap only, two trailing-gap only, one both. All 825 fixed
composite replays and measured-contour shadow comparisons are finite in this run.
The maximum replay distance2.4432e-15 is below a numerical target1e-10, **not an
identity acceptance threshold** or universal numerical/physical guarantee.

The measured contour's nearest numeric shadow lead is Eiffel428 at distance0.0052401320;
the native NASA E387 record ranks290 at0.0233136427. These diameter-normalized
arc-parameter results do not certify physical identity, archive absence or unseen
status, and do not reconcile source-label frames. Exact/near shadow thresholds
stay null; no coordinate repair, strict-gate promotion, canonical-split change or
model scoring follows. Separate original-member/numerical verification is in
`results/kaggle/full-source-identity-verification-v2/`; display-only plot exports
retain the original coordinates and historical audit plots.

Mach/Ncrit remain unknown, and Alpha/chord/moment/sign
conventions and transition assumptions still require reconciliation with model
source labels. Full-source identity is not cleared by the E387 name or this recovery.
No new solver run, model scoring/fitting, dataset change, confidence certificate,
or independently unseen-airfoil claim is authorized. The
[recovery report and graphs](bounded-validation-report.md#primary-experimental-reference-recovery)
document the evidence and remaining comparison gates.

## Match The Physics

Before comparing surrogate and reference values, establish:

- Geometry version, flap configuration, chord axis, dimensional chord and any transformation.
- Alpha convention, velocity/fluid properties, chord-based Re, Mach and compressibility.
- Transition/trip/roughness and freestream turbulence assumptions. Ncrit is not a
  universally interchangeable turbulence-intensity input.
- Force directions/signs, reference area/span/length, and Cm moment point/sign.
- Steady versus time-averaged quantities, averaging interval, and source uncertainty.

The current model has no independent Mach or dimensional-chord feature. Keep these
as reference metadata and do not infer validation outside compatible assumptions.
Two-dimensional steady fully turbulent RANS, transitional XFOIL-associated polars,
and three-dimensional separated/unsteady flow are not interchangeable ground truths.

For problematic existing records, inspect original geometry/polar headers and source
processing before assuming a label error or applying an angle correction. The inspected
NASA generation workflow can retain scraped scalar coefficients while regenerating
Cp; Cp regeneration alone therefore does not certify the scalar labels' conventions.

## Cloud-First Execution Options

| Workload | First choice | Local fallback |
|---|---|---|
| Model experiments | Existing private cloud ML workflow | Only after documented cloud infeasibility and a bounded alternative plan |
| Fit-free tests and offline reliability analysis | Cloud CPU/CI runner | Consider only if cloud execution cannot reasonably perform the task |
| Small appropriate OpenFOAM cases | Cloud CPU with a pinned distribution and case setup | A bounded local case only after the cloud-first check |
| Justified high-order/unsteady PyFR cases | Suitable cloud accelerator/runtime with checkpoints | Not a default local workload |

No paid provider, machine size, or long-running case is selected here. Establish
dependency/backend support, precision, memory, mesh/partition size, wall-time and
budget limits before provisioning. Ephemeral notebook runtimes may be unsuitable
for long CFD jobs; a persistent cloud runner can be more appropriate if approved.

### PyFR

[PyFR](https://pyfr.readthedocs.io/en/latest/systems/solver.html) supports high-order
flux-reconstruction formulations with Euler/Navier-Stokes and artificial-compressibility
systems. Official [installation guidance](https://pyfr.readthedocs.io/en/latest/installation.html)
documents OpenMP and accelerator backends including CUDA, HIP, OpenCL, and Metal.
Match backend dependencies, numerical precision, memory and MPI partitioning to the
chosen environment; using cloud or a higher order does not itself guarantee fidelity.

Use documented [meshing](https://pyfr.readthedocs.io/en/latest/meshing.html),
[force/moment extraction](https://pyfr.readthedocs.io/en/latest/plugins/soln-plugin-fluid-force.html),
and [time averaging](https://pyfr.readthedocs.io/en/latest/plugins/soln-plugin-tavg.html).
The synthetic-eddy [turbulence plugin](https://pyfr.readthedocs.io/en/latest/plugins/solver-plugin-turbulence.html)
is not a substitute for an Ncrit transition prescription. Extreme cases may require
unsteady and three-dimensional treatment; do not label an arbitrary 2D result accurate.

### OpenFOAM

Pin the OpenFOAM distribution, version, image and architecture. Do not mix Foundation
and OpenCFD solver/module instructions or dictionaries. The OpenCFD
[Docker guidance](https://gitlab.com/openfoam/core/openfoam/-/wikis/precompiled/docker.md)
warns about AMD64 emulation on ARM; match architecture for serious use. The Foundation
documents [macOS through an Ubuntu VM](https://openfoam.org/download/macos/).
These are possible fallback routes, not installations performed by this project.

Where needed, review the selected distribution's
[transition model](https://doc.openfoam.com/2606/tools/processing/models/turbulence/ras/linear-evm/rtm/kOmegaSSTLM)
and [force-coefficient conventions](https://doc.openfoam.com/2606/tools/post-processing/function-objects/forces/forceCoeffs).
An available turbulence/transition model does not establish that its inputs match
the source polars. A few low-cost attached-flow pilot cases may precede harder cases,
but only on verified eligible new geometries without suitable existing data.

## Validate The Reference Run

Before using a solver result to judge the surrogate:

1. Check geometry and mesh quality, curved/boundary representation, domain extent,
   and wall resolution appropriate to the chosen formulation.
2. Document boundary conditions and all physical/reference assumptions.
3. Check mesh/domain refinement and applicable timestep/order sensitivity.
4. Check mass balance, residual behavior, and converged force/moment histories.
5. For unsteady cases, remove startup transients and establish adequate averaging,
   sampling uncertainty, and where relevant spanwise sensitivity.
6. Preserve failures and reference uncertainty. Do not force an unconverged or
   mismatched case into a scalar accuracy table.

Use published verification cases to validate the solver setup without violating
the project's new-simulation policy: inspect available results/setup documentation
first. If a proposed actual benchmark run uses an in-dataset airfoil, it is not
authorized by the current policy even when it is a standard solver tutorial.

## Evidence, Caching, And Utility

Cache references by geometry and complete physics/numerics configuration hashes,
not just an airfoil name or rounded Re. Retain source-search decisions, novelty
evidence, geometry, mesh, solver/image versions, input dictionaries, hardware,
logs, restart files, force histories, pressure fields and failed runs.

Pressure visualization can use qualified reference/CFD fields. The coefficient-only
surrogate does not supply a pressure distribution; any future Cp predictor requires
separate training data and validation.

Measure cold/warm prediction, batching, lookup, geometry/mesh setup, solver and
post-processing costs separately. Include failed runs, retries, caching, and resource
hours. Record actual hardware and resource telemetry; requested GPU allocation is
not a utilization measurement. Compare matched accuracy/physics tasks and report
the resulting error/coverage/speed tradeoff rather than an unmeasured speedup claim.
