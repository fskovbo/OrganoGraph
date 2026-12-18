# Joint crypt–villus morphology: goals, decisions, and execution plan

Last updated: 2026-11-25. Status: authorized implementation and evaluation completed; report and notebooks saved. The user approved this plan and expects implementation, testing,
and iteration through substantial parts of it in a later sustained session.
The current request authorizes all remaining implementation and experiments
through reconstruction/generation evaluation of coupling scenarios 0–4, plus a
short illustrated report. Stop before dedicated biological latent-space exploration;
latent activity/collapse and context-use diagnostics are included. The user explicitly accepts the current Git
state; do not block work on baseline commits.

This is the canonical plan for sibling OrganoGraph and CryptEncoding. Read it
when resuming after a long run or context reset. Update the progress section at
meaningful milestones rather than maintaining competing copies of the plan.

## Goals and scientific priorities

The user's updated project document is `VAE project file-2.pdf`, locally at
`/home/fmoller/Downloads/VAE project file-2.pdf`. The following captures its goals
and the implementation plan approved in conversation; the document is project
context, not a separate authority to perform unrelated actions.

1. Generate plausible organoid shapes given measurable conditions, initially
   cell count, crypt count and lineage composition, with future scope for time and other
   measured quantities. Evaluate generated distributions, not just reconstruction.
2. Construct a morphology space for comparing wild-type and perturbation
   populations through the same frozen encoder/preprocessing. Interpret changes
   using measured morphology. Avoid organization driven by arbitrary origin,
   boundary, alignment, or parameterization choices.
3. Eventually infer developmental trajectories from live imaging.
4. Extend crypt-only learning to villus shape, crypt shape, their attachments,
   and relationships among crypts. Statistical coupling does not by itself
   establish mechanical or causal coupling.

Curvature co-encoding was tested earlier and is shelved. Full lineage fields,
cell graphs, and Helfrich/mechanical decoders are not prerequisites for this
next stage. Do not restart broad unrelated benchmarks. Preserve the distinction
between composition-associated conditional latents and independent evidence of
shape–composition relationships.

## Project responsibilities and coding style

- OrganoGraph owns source geometry, representations, mesh reconstruction,
  attachment/assembly operations, lineage extraction, and export provenance.
- CryptEncoding owns prepared learning datasets, PCA/CVAE models, training,
  inference, and biological/statistical evaluation.
- Write minimal reusable code. Reuse existing crypt radial fits, mesh repair,
  boundary interpolation/smoothing, rigid transforms, metrics, Gaussian KL,
  numerical safeguards, checkpoint selection, and plotting utilities where they
  fit. Extract common logic only when there is an actual second use.
- Prefer functions and ordinary arrays/records; use classes where state is
  intrinsic, such as a learned PyTorch module. Do not create a class, trainer,
  script, or entire architecture hierarchy for each coupling scenario.
- Proposed new geometry package: `src/organograph/organoid_morphology/`, with
  small villus, attachment/assembly, and export modules as needed. Keep plotting
  in the existing `src/organograph/plotting/` package.
- In CryptEncoding, add an organoid dataset adapter and a joint-model module;
  one runner selects coupling configurations and uses shared training/evaluation.
- Notebooks demonstrate and explain results. Numerical implementation belongs
  in `src/`. Preserve existing unrelated changes and trained artifacts.

## Existing environment and data contracts

- Workspace: `/home/fmoller/Projects/LearningOrganoids/OrganoGraph` and sibling
  `/home/fmoller/Projects/LearningOrganoids/CryptEncoding`.
- Python: `/home/fmoller/miniforge3/envs/organoid-gnn/bin/python`; both projects
  are installed in that environment. Use CUDA when available for training.
- Source: `../NicoleData/CryptCaps/degree_16_smoothed_repaired`, including
  `radial_v1/`, `cell_spatial_v1/`, `conditions_depth75_v1/`, and `mesh_repairs/`.
- Use repaired parent connectivity and verify hashes. Original graph/mesh files
  are not overwritten. Current crypt sidecars preserve source references,
  interpolation maps, native poses, and phase-reversible representations.
- Initial datasets: `20250929` and `20251201`, day 3.5 and later. Physical units
  only. Existing HKS cohort has 1–5 crypts per organoid.
- Keep crypts with at least 10 original whole-crypt cells. Crypt composition is
  measured only at s <= 0.75, with s=0 deep and s=1 opening, using the existing
  physical-depth rule. Empty bottom-region populations are explicitly excluded.
- Harmonize lineages using existing OrganoGraph rules: OR cyclin/KI67 markers,
  retain common markers, then apply ordered exclusivity rules sequentially to
  the already-updated cell labels. Include unassigned as a category.
- Component conditionals (user-updated): for crypt i, use
  `c_i = (pi_i, K)`, where `pi_i` is its bottom-75% lineage composition and
  `K` is the total number of crypts in its organoid. For the villus, use
  `c_V = (N_organoid, K)`, where `N_organoid` counts all organoid cells.
  These are the direct conditions for each component's encoder, decoder and
  conditional prior; planned cross-component latent context is additional.
  Neither crypt cell count nor total organoid cell count is a direct crypt
  conditional. Villus lineage composition is not a villus conditional.
  Whole-crypt cell counts remain available for the >=10-cell eligibility rule.
- Keep the existing organoid-grouped train/validation split; no separate test
  set. Fit scales, alignments, reference templates, and statistical projections
  using training data only.
- Baselines only for training. Boundary variants assess representation/latent
  stability in validation; do not silently reintroduce them as training rows.
- Conditions/membership masks are fixed on each baseline across technical cuts.
- Retain the ten selected morphological descriptors in
  `organograph.crypt_morphology.selected_morphometrics`: elongation, global
  flatness, hemisphere compactness, transverse RMS size, opening aspect ratio,
  body/opening radius, widest position, lateral offset, centroid bending,
  elliptical unevenness. Global flatness is sqrt(lambda3/lambda1): smaller
  means flatter. Missing sections remain missing.
- Preserve PCA-4/8 reconstruction references. Always plot training AND validation
  shape SSE and KL. Existing agreed training policy: 4,000 epochs, no early
  stopping, endpoint unless its validation reconstruction is >10% worse than
  the best eligible checkpoint. Revisit weights explicitly when adding latent
  groups; do not silently change beta normalization or checkpoint selection.

## Stage 1 — Audit complete organoids and define the export

Construct records linking one villus to an unordered set of crypts. Each crypt
must correspond to one opening. Reuse HKS memberships and repaired/smoothed
geometry, rather than redefining crypts through primitive fitting.

Initial metadata audit: 1,074 parent organoids in the radial baseline manifest;
existing skeleton metadata matches 1,072 and flags 16 as branched. These are
screening counts, not the final eligible joint cohort. Skeleton detection and
HKS detection need not give identical crypt identities. Verify correspondence.

- Exclude branches/split crypts initially, as requested. Audit overlapping cuts,
  missing components, topology, and unmatched source identities.
- Start joint comparisons on complete valid decompositions. Do not silently
  absorb a <10-cell or failed crypt into the villus, or omit it while claiming
  a complete organoid. Report coverage/exclusion reasons by dataset/timepoint.
- Count all organoid cells directly from the preprocessed graph for the villus
  conditional. It is not the sum of eligible or depth-cropped crypt counts.
- Record the total crypt count K for both crypt and villus conditionals. For
  every complete organoid it must equal the number of linked crypt records;
  excluding a crypt must not silently reduce K and retain the parent as complete.
- Give each crypt its existing bottom-75% lineage composition. Audit unique cell
  membership and composition denominators; freeze across technical variants.
  Villus lineage composition is not required as a model input for this stage.
- Preserve source IDs/hashes, component associations, local-to-organoid frames,
  units, basis definitions, and eligibility/QC separately from learned features.

## Stage 2 — Positive radial villus representation

Candidate: a real spherical-harmonic expansion of log radius on the full sphere,
with a common basis and physical size retained:

    x_V(omega) = o_V + R_V exp(sum_lm a_lm Y_lm(omega)) omega

Use one documented origin/scale convention; avoid free redundancy between a
constant log-radius coefficient and a separate size parameter. Check that each
accepted villus admits a stable single-valued radial representation. Removing
branches does not guarantee this. Do not silently switch failures to an
unconstrained XYZ decoder that can fold over itself.

The observed villus has holes where crypts were removed. Fit observed surface
data with smooth continuation through missing regions. Retain an observation
mask and opening contours; artificial filled regions are not observed targets.
Quantify sensitivity to completion and regularization. Use complementary cuts
on the parent triangles with shared interpolated rim vertices: subtracting
selected vertex sets alone is not a consistent geometric partition.

Pilot tests, followed by a full-cohort audit if suitable:
- Spheres/ellipsoids with known openings, rotations and varied triangulations.
- Representative training organoids across size, shape, opening count and cohort.
- Small basis-degree comparison (e.g. 8, 12, 16), observed surface and rim error,
  radial validity, mesh validity, conditioning, and timing.
- Boundary-offset/tilt, mesh-density, origin, and completion sensitivity.
- Near-spherical alignment ambiguity; preserve joint poses and do not assume
  principal axes always give a unique stable frame. No reflection alignment.

## Stage 3 — Attachments and organoid round-trip assembly

Body coefficients alone do not encode openings or angles between crypts.
Represent opening directions/contours and the relative crypt attachment pose
(including tilt/twist where needed) as an unordered set. Store reversible
transforms; keep the learned pose representation nonredundant where possible.
Crypt phase alignment must not erase relative orientation within the organoid.

Reconstruct an observed complete organoid from exported components before
introducing neural coupling. Use shared rims, test correspondence, and quantify
any deformation from local stitching. Check opening/angle recovery, seam gaps,
neck distortion, watertightness, self/inter-component intersections, and whole
surface errors. A smooth-looking blended rendering is not sufficient validation.

Reordering crypt records must only reorder corresponding outputs. Start with
crypt count specified by the number of supplied crypt-condition records. A
separate model for crypt count can come later. For generation from conditions
alone, attachments/poses must be predicted or sampled; evaluations supplied
with observed attachment geometry are a separately labelled diagnostic.

First major deliverable: executed OrganoGraph representation/round-trip notebook
with coverage, synthetic checks, real examples, failure examples, and timings.
Resolve representation defects before relying on coupled training results.

## Stage 4 — Shared implementation of model comparisons

First compare a refitted independent baseline and Scenario 1 on the SAME complete
organoid cohort, component conditions, training policy, and error conventions.
The old crypt model is a reference, not a matched control for a new cohort/count
conditional. Then implement the other scenarios with shared modules:

All scenarios use the same direct component conditions: crypt
`c_i = (pi_i, K)` and villus `c_V = (N_organoid, K)`. Keep these assignments
fixed when comparing coupling strategies; additional latent context below
does not replace these conditions.

0. Independent component encoders/decoders and conditional priors.
1. Villus-to-crypt context: sample z_V, then z_i from priors conditional on z_V;
   crypt decoders also receive z_V. Villus decoder uses its own latent.
2. Crypt-to-villus context: sample crypt latents, then z_V conditional on a
   permutation-invariant aggregate. Villus decoder receives that context.
3. Both decoders receive cross-component context. Retain an explicit acyclic
   prior factorization; decoder dependencies do not require circular priors.
4. Add shared organoid latent g and position-aware interactions between crypts.
   Encode components into features, pool to infer g, then infer local latents
   using each component's own features and sampled g. Define the matching
   hierarchical generative priors and sampling order explicitly.

With the updated component conditions, the document's local-posterior pattern
for Scenario 4 becomes
q(g|V,C_1:K,c_V,c_1:K) q_V(z_V|V,g,c_V) product_i q_C(z_i|C_i,g,c_i).
It modifies strict independent inference by adding shared context. A small
pooling network and pairwise block should suffice initially for 1–5 crypts;
avoid a large graph framework without evidence it helps. The intended pattern
is consistent with Deep Sets (arXiv:1703.06114) and the Neural Statistician
(arXiv:1606.02185).

Choose explicit responsibilities for body, opening/attachment, and crypt shape
outputs. In condition-only generation do not use true component geometry,
posterior means, observed poses, or other unavailable information as inputs.

## Stage 5 — Evaluate biological usefulness and latent organization

- Report villus, crypt, attachment and KL terms separately. Explicitly normalize
  organoid/component weights so more crypts do not silently dominate training.
- Component PCA-4/8 benchmarks; train/validation curves, epoch/checkpoint audit,
  posterior/prior statistics and activity per latent group.
- At fixed conditions vary local, villus and shared latents separately. Measure
  which components and geometric relationships change; test collapse/context use.
- Remove or shuffle cross-component context among comparable organoids to test
  whether coupling is used rather than merely adding capacity.
- Compare conditional generated distributions with validation organoids: the
  selected crypt descriptors, villus shape/size, crypt/villus size ratios,
  opening arrangements, pairwise angles, and within-organoid diversity/covariance.
- Report invalid samples, collisions, seams and generation without observed
  attachment geometry. Use whole-organoid uncertainty, not independent crypt tests.
- Check held-out boundary variants in both local and global latent spaces and
  assembled meshes, keeping baseline conditions fixed.
- Compare raw latent and prior-relative coordinates with morphology and conditions.
  A conditional latent shift is not automatically a geometry change. Preserve
  independent geometry controls for future perturbation comparisons.
- Keep statistical coupling separate from claims about physical forces. Defer
  Helfrich terms until representation and statistical generation are validated.

## Progress and resumption notes

- [x] Updated PDF read; implementation/testing plan reviewed and approved by user.
- [x] Existing geometry, poses, model code, and initial cohort metadata inspected.
- [x] Canonical goals/plan saved here; per-project AGENTS pointers prepared.
- [x] User set up Git and explicitly accepted the remaining working-tree changes.
- [x] Complete-organoid audit and data contract.
- [x] Villus representation and synthetic/real pilot.
- [x] Attachment/assembly round trip and executed representation notebook.
- [x] Audited joint export and prepared train/validation cohort.
- [x] Independent baseline and Scenario 1 training/evaluation.
- [x] Remaining coupling scenarios, focused tests, interpretation.
- [x] Illustrated report and executed inspection notebooks.
- [ ] Dedicated biological latent-space exploration (outside this session).

Current Git state at preparation: OrganoGraph is on `main` with existing origin
`https://github.com/fskovbo/OrganoGraph.git` and uncommitted work. CryptEncoding
has not yet been initialized as a Git repository. GitHub CLI is not installed
in the inspected shell. No commit, remote creation, or push was performed as
part of preparing this plan.

For future milestones update this section with: completed changes, exact tests
and outcomes, artifact/notebook paths, running process/run IDs if any, decisions
that revise the plan, and the next concrete action. Record matched OrganoGraph
and CryptEncoding commit IDs plus export fingerprints in experiment metadata.
Refresh from the code/results rather than treating old status notes as current.

2026-11-25 implementation started: extracting a generic mesh clipping function
from the existing disk clipper and exposing the smoother's refined cutting field
for exact complementary villus cuts. No neural training in this milestone.

Implementation checkpoint: generic clipping and exact complementary cuts pass
existing regression tests. New positive real-spherical-harmonic log-radius body
fit uses observed surface quadrature, one centroid/nearest-feasible origin rule,
and a smoothness continuation across holes. Coefficient-only assembly regenerates
a spherical mesh around decoded crypt rims via Triangle, with no source mesh in
the decoder. A tangent-matched Hermite collar reduced pilot seam creases while
retaining zero detected intersections. Triangle 20250106 is installed in
organoid-gnn and declared as the optional organoid-morphology dependency.

Completed 2026-11-25:

- Tests: 136 passed, one skipped, 13 subtests passed across crypt_morphology and
  organoid_morphology. All ten code cells in the new notebook executed without
  errors in organoid-gnn. Compile checks and `git diff --check` passed.
- Notebook: `notebooks/organoid_morphology/01_villus_representation_roundtrip.ipynb`.
  Reusable code: `src/organograph/organoid_morphology/`; plots in the existing
  plotting package; runner: `scripts/organoid_morphology/check_villus_roundtrip.py`.
- Artifacts and compact coefficient archives:
  `exports/organoid_morphology/villus_roundtrip_v1/` (Git-ignored). Pilot, audit,
  and controls all have completion receipts. No processes remain running.
  Source/code/configuration fingerprints prevent mixing changed runs.
- The complete-source audit found 855 eligible organoids out of 1,074. The
  39-organoid training pilot completed all six degree/regularization combinations.
  The final degree-16, lambda=1e-5 audit reconstructed 809 (648 train, 161
  validation) in 657 seconds wall time with four workers. Forty-six failed:
  43 radial-origin feasibility checks, two tiny/degenerate cut-triangle checks,
  one complementary-partition topology check. Source examples are in the notebook.
- Median whole-surface RMS distance: 0.239% of source organoid RMS size; p95:
  0.462%. All 809 have closed sphere topology and no detected intersections or
  collapsed faces at the audit resolution (24 crypt rings, 96 sectors, 2,048
  spherical body candidates). These finite checks do not certify every resolution.
- Junction caveat: per-organoid largest rim movement has median 3.75%, p95
  19.4%, maximum 38.7% of the affected crypt RMS size. A small global error can
  conceal local neck changes. Five training stress cases at twice the angular
  resolution had smaller seam normal angles and no detected intersections.
- Boundary controls selected 13 organoids including four validation organoids;
  one validation baseline failed its origin check. Successful perturbations with
  the common origin rule have median unchanged-core drift 0.030%, p95 0.172%
  of villus RMS size. Eight proposed cuts/tilts hit protected neighbouring-crypt
  regions; one fixed-origin diagnostic failed radial validity. These stay visible.
- Smoothness sensitivity is larger under openings: pilot median drift 0.325%
  on observed directions versus 2.347% in unobserved holes. Twelve synthetic
  shape/density/degree checks also measure hidden-region accuracy and verify
  rigid/scale equivariance (maximum relative discrepancy about 1e-11).

Scope and next steps: this completes the requested representation/round-trip
prototype, not all of Stage 1 or the coupled learning plan. There is no new VAE
training or organoid-level cell-condition export. Archives retain native physical
frames and observed crypt attachment poses; future learning needs a training-fit
joint alignment/pose convention. The observed mask is recoverable from the
fingerprinted source cap openings; hidden continuation must not become an
observed reconstruction target. Before coupled training, review coverage, large
origin movements (135/809 origins shifted), and local junction adjustments; then
implement the complete organoid condition/dataset adapter. Existing Git changes
remain accepted by the user; no commit or push was made by this implementation.

2026-11-25 follow-up: added and executed
`notebooks/organoid_morphology/02_failed_organoid_inspection.ipynb`. It browses
all 46 failed organoids with a failure-type filter, previous/next controls, full
failure messages, and rotatable Plotly meshes. It reuses `load_organoid` and
`plot_mesh_by_regions` on repaired parents, colouring original HKS vertex
memberships (not smoothed cut contours). All 46 source loads/colour plots and
the filter/navigation callbacks passed execution-time smoke checks. Direct
Plotly MIME updates to an ipywidgets Output avoid a FigureWidget/anywidget
dependency and a headless output-capture stall. No geometry or audit results
were changed.

Boundary-refinement follow-up started: user inspection identified retained necks
and oblique openings as a consistent cause of radial failures. Authorized bounded
outward shifts and tilts before rejecting these cases. Added reusable search in
`organoid_morphology/refinement.py` and refit/audit runner in
`refinement_study.py`; the original geometry modules and v1 audit remain unchanged.
The candidate family uses shifts up to .25 original crypt RMS size and physical
tilts of 5/10/15 degrees in eight directions, retaining existing smoothing and
neighbour protection. Candidates are ordered by predicted squared rim movement;
multi-opening fallback is greedy and is not claimed globally optimal. Changed
crypts are refitted with the existing radial-export QC, and joined meshes must
pass checks at both 24/96 and 48/192 sampling. Cell conditions remain baseline.

Completed boundary-refinement follow-up:

- All 46 original failures evaluated; 30 rescued (25 train, five validation),
  16 unresolved. Combined eligible coverage is now 839/855. This is a separate
  sidecar; baseline crypt exports, original audit, and cell conditions are intact.
- Twenty-seven recovered organoids changed one crypt, two changed two crypts,
  and one changed three. Selected changes: 24 outward shifts and 10 tilts.
  Median largest per-crypt RMS boundary movement: 5.90% of crypt RMS size.
- Median whole-surface RMS distance: 0.425% of organoid RMS size. All 60 meshes
  tested across the two resolutions had zero detected intersection pairs and
  collapsed triangles. Exact partition area discrepancy <= 2.3e-16.
- Local caveat remains: median largest assembly rim adjustment 19.8%, maximum
  41.8% of crypt RMS size. Median origin adjustment from observed villus centroid
  is 49.4% of villus RMS size. Passing geometry checks alone is not proof of
  anatomical boundary correctness or stable latent encoding.
- Remaining cases include one partition-topology failure. Three cases had
  radially valid villus candidates but failed downstream crypt radial feasibility,
  crypt reconstruction accuracy, or joined-mesh intersection checks. Others did
  not yield an admissible radial body within the bounded search/protections.
  Do not infer that every unresolved case is anatomically unrepresentable.
- Tests: 138 passed, one skipped, 13 subtests passed. Executed all notebook cells
  and verified accepted/unresolved filters, navigation and decoded/source views.
  Notebook: `notebooks/organoid_morphology/03_boundary_refinement.ipynb`.
  Reusable viewer: `plotting.organoid_morphology.plot_boundary_refinement`.
- Artifacts: `exports/organoid_morphology/villus_boundary_refinement_v1/`, with
  settings, selection, metrics and completion receipt; each case has trial/result
  JSON. Accepted cases include coefficient archives, original/refined rims,
  partition/decoded review meshes, crypt-change metrics and resolution checks.
- Session 77542 stopped with exit 143 after 17 durable results. Session 69949
  resumed and completed the remaining cases; no work remains running. Completion
  receipt wall time describes the final invocation, not total resumed runtime.

Next: inspect corrected cuts and residual neck/origin adjustments in notebook 03
before promoting geometry into the joint learning dataset. The finite search
uses pure shift or pure tilt per crypt; a larger/more flexible search is a future
option for unresolved cases, not an anatomical impossibility conclusion. Full
organoid cell-condition export and joint alignment remain later-stage work.


Extended refinement in progress (user-approved): search the 16 unresolved cases
with up to 20% actual crypt length increase relative to the ORIGINAL smoothed
cut. Length means the existing opening-centroid to deepest-vertex projected
depth, using both the candidate opening normal and frozen original normal.
This is not a curved-centerline length. Raw surface travel may exceed 20% of
depth on a flaring neck, but accepted measured growth may not. Larger outward
shifts can be combined with tilts; all previous fidelity/topology/intersection
checks remain unchanged. Cached cuts preserve untouched crypts exactly.
New output: exports/organoid_morphology/villus_boundary_length20_v1/.
Pilot started in session 55137 for C04_87 and B03_43 (600 partition trials).
No original exports, conditions or first-pass results are being overwritten.

Extended-pass checkpoint: the two-case pilot completed successfully. C04_87 was
rescued with shift+5-degree tilt (guarded length increase 8.92%); B03_43 with two
outward shifts (maximum 18.70%). Both passed original radial/assembly QC at two
resolutions. Full 16-case pass is running in session 21464 with four workers,
resuming these two results. Tests: 140 passed, one skipped, 13 subtests passed.
New notebook prepared: notebooks/organoid_morphology/04_extended_boundary_refinement.ipynb.
The existing Plotly widget was moved to a reusable plotting function shared by
notebooks 03/04. Historical notebooks retain strict source hashes but report
current-code differences as historical-run notices so old cached results remain
inspectable; recorded hashes and metrics are not rewritten.

Extended-pass runtime checkpoint: nine of the first 13 completed cases rescued,
four unresolved, with C03_172, B04_31 and B05_95 still running in session 21464.
Final regression suite: 140 passed, one skipped, 13 subtests passed. Historical
notebooks 01 and 03 executed successfully; interactive viewer smoke tests passed.
Independent source/archive replay checks passed for the first seven rescues.
A separate decoded-length audit found two reconstructed crypts at 20.36% and
22.50% growth despite accepted source-cut growth of 18.70% and 19.93%. The source
cut constraint is satisfied, but assembly has additional geometric error; the
new notebook flags these instead of claiming a decoded-length guarantee.
Pending: complete remaining cases, replay all accepted archives, execute notebook
04, report final coverage and remaining limitations.


Completed extended length-bounded refinement (2026-11-25):

- All 16 previously unresolved organoids evaluated; 9 recovered (7 train,
  2 validation), 7 unresolved. Combined coverage: 848/855 eligible organoids
  (680 train, 168 validation). Seventeen crypt cuts changed across nine rescues.
- Source-cut length growth is measured from the ORIGINAL smoothed crypt with
  both current and original opening normals. Largest per-organoid growth has
  median 13.21%, maximum 19.928%. This is projected depth, not a curved centerline.
- All 18 coarse/fine joined meshes have zero detected intersections/collapsed
  faces. Median whole-surface RMS 0.486%, maximum 0.778% of organoid RMS size.
  Exact partition area discrepancy <=2.3e-16. All nine archived cuts were
  independently replayed from source/config/variants and matched exactly;
  replay_checks.csv records this audit.
- Assembly remains a separate limitation: largest rim adjustment median 25.3%,
  maximum 61.0% of crypt RMS size. Two of the 24 decoded crypts exceed 20%
  projected-length growth (B03_43: 20.36%; B05_54: 22.50%), despite source-cut
  compliance. These are explicitly flagged in the notebook and
  decoded_length_checks.csv; do not claim a strict decoded-length guarantee.
- Remaining failures: day4_B02_14 has incompatible partition topology. C03_172
  and B04_31 have radially feasible villus candidates but fail changed-crypt
  radial feasibility/fidelity. C05_80, B06_10, B02_31 and B05_95 have no accepted
  radial villus within this finite search. Failure is not an anatomical
  impossibility result. Maximum search budget is 600 whole-partition trials.
- Reusable code: cached prepare/cut/complement functions in partition.py;
  measured-depth search in length_refinement.py; existing study runner/CLI
  accepts --max-length-increase 0.20 --max-trials 600. Archives retain per-cut
  support configurations and measured lengths. No source exports or conditions
  were overwritten. No neural training or dataset promotion was performed.
- Outputs: exports/organoid_morphology/villus_boundary_length20_v1/.
  Notebook: notebooks/organoid_morphology/04_extended_boundary_refinement.ipynb.
  Both refinement notebooks use the reusable Plotly boundary_refinement_viewer.
- Tests: 140 passed, one skipped, 13 subtests passed, including synthetic rescue,
  length equivariance, original-axis guard and exact complementary partition.
  Historical notebooks 01/03 refreshed and interactive controls verified.
  Session 21464 completed; there are no geometry searches still running.

Next: review accepted cuts and decoded junctions in notebook 04. Address/decide
the assembly movement before promoting refined geometry into the joint learning
dataset; full organoid cell-condition export and joint alignment remain later
work. Keep original and refined provenance separate.

Final verification: notebook 04 executed all six code cells without errors; status
filters, navigation, source/decoded toggles and two-mesh rendering passed smoke
checks. Inline chart rendering was explicitly enabled and the saved length/error
figure was visually inspected. Current geometry-code and source hashes match the
extended-run settings; git diff --check passed. All notebook/replay sessions are
complete; no task processes remain running.

2026-11-25 conditional-input update (user-approved): crypts receive their own
bottom-75% lineage composition plus total organoid crypt count K. The villus
receives total organoid cell count plus K. This supersedes the earlier proposal
for villus lineage composition and a shared cell-count conditional. Keep the
existing cell eligibility, composition-depth policy, frozen technical-variant
memberships and organoid train/validation split. This update changes the plan
only; dataset export and model implementation remain the next milestone.


Autonomous joint-model session started (2026-11-25): user approved the full run,
including experiments/adjustments when needed, with documented decisions.
Proceed through consolidated export, joint preprocessing, scenarios 0–4 and
reconstruction/generation/context diagnostics, then an illustrated report.
No dedicated biological latent-space exploration yet. Preserve current direct
conditionals: crypt=(own bottom-75% composition,K), villus=(total cells,K).
Use matched data/objective/training policy; repeat principal comparisons across
seeds. Assess both conditions-only joint diversity and residual uncertainty with
component context fixed. Context removal/shuffling and condition-only controls
separate useful geometric information from transmission of conditions or mere
extra capacity. Narrow marginals alone are not evidence of improvement; evaluate
realistic joint dependence and held-out coverage, and distinguish observed-context
diagnostics from genuine generation. All deviations and failed attempts remain
recorded. The RTX 5090 is accessible outside the restricted sandbox (CUDA tensor
matmul verified); GPU jobs and writes to sibling CryptEncoding use authorized
escalated commands. No new packages or training runs started at this checkpoint.

Export audit caught an identity-convention mismatch before writing a complete
dataset: cell_depths.csv uses original table cell_index, whereas graph nodes are
renumbered. Corrected the adapter to map graph cell_index explicitly to node
positions, requiring unique IDs, matching projected vertices and lineage labels.
Initial incomplete attempt retained at joint_v1_initial_cellid_failure; the
corrected export still targets joint_v1. Existing source data are unchanged.

Joint-export milestone: 848 organoids (680 train, 168 validation), 1,765 crypts,
consolidated in exports/organoid_morphology/joint_v1. Graph hashes, unique cell
IDs, projected vertices, original whole-crypt counts and cropped lineage counts
all agree. Source rims accompany coefficients so hidden villus completion can be
masked out of the loss. The original/refined memberships remain frozen.
Prepared learning cache: CryptEncoding/artifacts/datasets/joint_organoids_v1.
Physical size is retained. A deterministic parent-surface principal frame removes
rigid pose, with eigenvalue/sign ambiguity flags; the crypt phase reference is
fitted to training crypts only and its phase is applied reversibly to poses.
Harmonic rotation and attachment round-trip tests pass to 1e-10. Attachment
coordinates are direction, log radius relative to the villus, and a proper
6D rotation representation; generated poses require only generated components.

Initial matched-model protocol: 8 local latent coordinates per component,
8 shared coordinates only for hierarchical scenario, hidden width 256,
beta8=.003, 4,000 epochs, 200-epoch warmup, endpoint/10% selection as agreed.
Each organoid contributes villus loss plus the MEAN crypt loss, and similarly
normalized KL; global KL is a separately reported additional term. Villus loss
uses observed angular quadrature only; its l(l+1) smoothness continuation retains
weight 1e-5. Crypt loss retains the existing radial/opening/log-size metric.
Attachment SSE receives weight .02, reported separately. Reconstruction targets
are component fits, never distorted stitched surfaces. PCA4/8 references will
use observed-villus masks as well. Primary scenarios keep the agreed direct
conditions; an explicitly labelled condition-exchange control tests whether
coupling benefits are explained by additional condition information.

First production models completed 4,000 CUDA epochs in about one minute each
using compiled kernels; neither needed an earlier checkpoint. No numerical
retries. This makes three seeds for every scenario feasible, so the comparison
will repeat ALL primary scenarios plus the information-only control rather than
restricting seed repeats to a selected winner. Current runner session: 49210.
PCA4/8 observed-villus/crypt shape SSE references are 0.00989/0.00364. These
shape-only references have separate pose PCs; add a clearly labelled matched
crypt-shape+pose PCA to distinguish representation capacity from shape-only
benchmark performance. A replay of 59 source organoids (including all rescues)
confirms reversible preprocessing at maximum relative error 3e-7.

Joint-learning milestone: all six scenarios/controls finished 4,000 epochs for
seeds 2026/2027/2028, without numerical failures. Bidirectional seeds 2027/2028
selected earlier checkpoints under the agreed >10% endpoint-degradation rule;
training nevertheless completed. Model, input, source and checkpoint hashes are
saved in CryptEncoding/artifacts/joint_coupling_v1. Matched PCA8 including pose
has validation shape SSE .00759 (shape-only PCA8 .00364); the independent neural
model is around .0132, with V->C similar. More complex context models have worse
reconstruction; generation and information controls are still being evaluated.

Observed-descriptor audit: all 848 component fits passed finite-mesh/closure
checks; 32 preselected complete assemblies passed intersection/topology checks.
Elliptical unevenness is missing for 22/1765 source crypts and remains missing.
A held-out regression control finds genuine additional predictive information in
OTHER component morphology: beyond all conditions, observed villus+other crypt
measurements reduce crypt standardized prediction MSE by about 10% (trees) or
14% (ridge); observed crypt measurements reduce villus MSE by about 17–18%.
This is an oracle observed-context diagnostic, not conditions-only generation or
proof of mechanical causation. Paired uncertainty is bootstrapped over organs.

Evaluation: 16 prior samples at each of 168 exact validation condition sets for
each model/seed; no observed shapes/poses enter forecasts. Full assembly checks
use the same 32 predetermined sample positions per run; reconstruction uses 24.
Generation failures remain counted. Early independent-model audits reveal that
individual radial components can be valid while assembled organs have collisions
or incompatible openings. Separate shape, attachment and assembly conclusions.
For finite-ensemble calibration, distinguish 5–95% empirical-quantile coverage
from nominal 90% (16 draws have substantial quantile uncertainty); additionally
report rank/envelope coverage with exact exchangeable reference 15/17=88.24%.
Technical validation families are being exported at +/-0.05 original-crypt RMS
and +/-3-degree tilt-field slope, with frozen conditions and geometric origins
recomputed by the same rule. No boundary variants are used in training.

Spatial-message inspection found an important limitation of the initial scenario
4: with K=2, normalized single-neighbor distance weights cancel exactly, so the
crypt shape decoder receives no distance information through that branch. K=1/2
make up 633/848 organoids. Added an explicitly versioned optional distance input
to each pair message (predicted direction separation, no observed positions),
with regression tests for K=2 sensitivity and permutation equivariance. Original
source is preserved in CryptEncoding/artifacts/joint_coupling_v1/source_snapshot;
original selected-model predictions replay unchanged. Three new 4,000-epoch
runs are isolated in artifacts/joint_spatial_distance_v1. This follow-up tests a
specific information-path defect, not a new regularization sweep. The original
scenario results remain available and are not silently replaced.

Technical-cut export finished: 18 validation organoids, 72 requested variants,
59 accepted geometry fits; failures remain in metrics.csv. Output:
exports/organoid_morphology/joint_boundary_variants_v1. Frozen-model evaluation
uses independently applied training-reference phases and the same origin rule,
with unchanged parent frame/biological conditions. Median within-family latent
distances are about 3–6% of matched between-organoid distances. Initial evaluation
needed a missing output-folder fix; no training or source data were affected.


Completed autonomous joint-study session (2026-11-25)
----------------------------------------------------
All requested stages through reconstruction/generation and coupling diagnostics
are complete. Dedicated biological latent-space exploration remains deferred.
There are no training, generation, geometry-search or notebook jobs left running.
No source meshes, cell memberships, existing Git history or old experiment outputs
were overwritten. Unrelated working-tree changes remain intact.

Deliverables:
- OrganoGraph consolidated export: exports/organoid_morphology/joint_v1/
  (848 complete organoids, 680 train / 168 validation, 1,765 crypts).
- OrganoGraph technical families: joint_boundary_variants_v1/ beside that export
  (18 validation organoids, 72 attempted variants, 59 successful fits).
- OrganoGraph notebook: notebooks/organoid_morphology/05_joint_export.ipynb.
- CryptEncoding prepared cache: artifacts/datasets/joint_organoids_v1/.
- Primary models/results: artifacts/joint_coupling_v1/; all six scenarios/control
  across three seeds, 4,000 epochs each. Two bidirectional runs selected earlier
  checkpoints under the >10% endpoint degradation rule after full training.
- Explicit-distance follow-up: artifacts/joint_spatial_distance_v1/; three seeds,
  4,000 epochs each; seed2028 selected epoch2000 by the same rule. Original source
  snapshot is retained in joint_coupling_v1/source_snapshot/. Original selected
  predictions replay unchanged after adding the optional distance message.
- CryptEncoding executed notebooks: notebooks/joint_organoid/01_dataset.ipynb,
  02_coupling_training.ipynb, 03_generation_and_coupling.ipynb,
  04_spatial_message_followup.ipynb.
- Illustrated report: CryptEncoding/reports/joint_organoid/report.html (standalone
  embedded figures) and report.pdf (six pages), plus figures and selection receipts.
  Notebook03 includes a Plotly viewer; click Render selected organoid to initialize.

Scientific findings (three-seed primary means): independent/V->C validation
shape SSE .01322/.01347; matched PCA8 shape+pose .00759. More complex coupling
usually worsens held-out reconstruction despite lower training error. Codes and
cross-context influence reconstructions, so this is not wholesale posterior
collapse. Observed other-component geometry predicts held-out measurements
beyond all conditions (crypt MSE lower by 10–14%, villus by 17–18%). However,
V->C joint generation energy is indistinguishable from independent: difference
+.007, paired organoid-bootstrap 95% interval [-.021,.035]. The shared model
improves crypt-only descriptor energy but worsens the joint organoid score.
Condition exchange alone improves joint score by .087, interval [.041,.134].
Thus information exchange is useful, but learned geometry coupling has not
established an overall generation advantage or a mechanical interpretation.

Ancestral-code clamps: V->C crypt field variance drops about 5% on average;
C->V villus variance about16%; fixing g drops crypt/villus about29%/51%.
These are observed-code diagnostics, not conditions-only forecasts. Reduced
variation alone is not success. Native crypt/villus elongation residual
correlation (~.20) is partially recovered by coupled models; other dependencies
remain incorrect. The distance follow-up fixes K=2 information cancellation and
is used by the decoder, but joint-energy change +.017 has interval [-.020,.055].

Geometric limitation: individual generated radial components have no collapse/
closure flags, but only 37–52/96 primary generated complete assemblies pass per
model. Opening conflicts and join intersections remain. Native shape+native
pose controls pass32/32; native pose swaps improve generated shapes to18–22/32
but do not solve all compatibility errors. Main generation uses conditions only,
never observed poses. Full audits are a fixed subset, with failures retained.
Technical cuts that fit move latent codes by about3–6% of matched inter-organoid
distance at the median. Thirteen failed cuts and alignment/junction flags remain
explicit. No biological interpretation should treat all assembled samples as valid.

Calibration correction: K=1 has structural ties in within-crypt variance and pair
cosine. Finite-ensemble ranks now randomize ties (common deterministic seed),
with calibrated reference15/17=88.24% for16 draws. Raw empirical5–95% quantile
coverage is separately retained. Paired uncertainty resamples organs, not crypts;
model-seed ranges are shown. There is no independent test-set claim.

Validation: 144 OrganoGraph tests passed, one skipped, 13 subtests passed;
97 CryptEncoding tests passed. All five new notebooks executed successfully.
An unattended Plotly Output-widget initial render stalled notebook capture even
though its kernel was idle; only that test process/kernel was stopped. Deferring
initial rendering to the widget button fixed execution; callbacks and standalone
Plotly rendering are preserved. This affected no training/results. Other corrected
implementation issues were the initial source-cell-index adapter and missing
boundary-evaluation output folder, documented above. Git diff --check passes.

Recommended next work, requiring a new user task: retain independent and V->C
references plus condition-exchange control; address joint attachment/rim/neck
compatibility before biological latent exploration. Improve held-out prediction
and prior calibration while preserving real diversity; do not optimize simply
for narrower generated clouds or stronger context sensitivity.

Final delivery verification: PDF text bounds checked on all six pages after
correcting paragraph wrapping; report figures and meshes visually inspected.
Plotly render button, model selection and draw slider passed callback smoke checks.
Evaluation now revalidates observed-target cache signatures and supports separate
--root/--prepared inputs, preventing silent cross-cohort target reuse. Replaying
the cached preparation and three evaluation tests passed. reports/joint_organoid/
provenance.json records both Git HEADs/dirty states, GPU/environment and dataset,
result and report fingerprints. No commit, push or publication was performed.

2026-12-10 — Bcat volume inspection (separate from joint morphology modelling)
----------------------------------------------------------------------------
The user supplied `../NicoleData/20261209_Bcat` for three organoids and initially
requested alignment, a 10 µm surface-shell projection, and membrane-based cell
areas/adjacency. The latest instruction explicitly narrows the current task to
visualizing the field first; projection and segmentation algorithms are deferred.

- Executed notebook: `notebooks/inspect_bcat_field.ipynb`. It opens all TIFFs
  read-only with memory mapping and provides XY/XZ/YZ slice controls, Bcat/DAPI
  overlay, contrast/gamma controls, optional supplied organoid-label contours,
  and depth montages. Plotting is in `src/organograph/plotting/fluorescence.py`.
  Optional viewer dependencies are declared under `fluorescence` in pyproject.
- Source Bcat shapes (ZYX): organoid 25 = (140, 485, 418), 31 = (153, 848, 741),
  61 = (156, 798, 885). Bcat/DAPI are uint16; labels are uint32. Each sample's
  three files have matching shapes. Clear membrane-like patterns are visible;
  axial detail and intensity vary with depth. Neighboring structures are also
  visible in the fluorescence crops.
- TIFF metadata reports QYX (unspecified page axis), shape only, with no
  physical spacing or crop origin. Pages are explicitly interpreted as Z for
  inspection. Matching meshes exist in the 20250929 day4p5/A06 source tree,
  but physical calibration and mesh registration are NOT established. Views
  use voxel coordinates and explicitly uncalibrated panel aspect. Asked the
  user for XY/Z voxel spacing; no answer received at this checkpoint.
- Saved previews and source-file metadata:
  `exports/bcat_inspection/` (three orthogonal PNGs, three depth montages,
  sample-25 channel overlay, and metadata.json). These are Git-ignored derived
  artifacts. Original TIFFs, meshes, graphs and cell tables are unchanged.
- Validation: all six notebook code cells executed without errors using
  `/home/fmoller/miniforge3/envs/organoid-mesh/bin/python` (this environment
  already has tifffile; organoid-gnn currently does not). Notebook schema,
  compilation and diff-whitespace checks passed. Viewer callback smoke checks
  covered all samples/channels, axis endpoints, switching sample dimensions,
  contrast, gamma, label and crosshair controls. Figures were visually inspected.
  Jupyter needed local-socket sandbox escalation; disabling widget-state capture
  initially triggered an nbclient Output-widget error, resolved by enabling it.
  No processes remain running and no environment packages were installed.
- Next action: inspect the notebook together; obtain physical spacing/crop
  conventions before claiming mesh alignment. Await the user's instruction
  before resuming the 10 µm projection or cell segmentation work.

2026-12-10 dependency follow-up: the user encountered `ModuleNotFoundError:
tifffile` when running the viewer. Installed `tifffile==2026.3.3` (the version
already used in organoid-mesh) into organoid-gnn with `pip --no-deps`; no other
packages were changed. Updated the notebook's instructions and default kernel
to organoid-gnn. Verified read-only access to all three Bcat TIFFs and successfully
re-executed all six notebook code cells in organoid-gnn. No processes remain
running. Scope and calibration limitations remain unchanged.

2026-12-10 active-kernel correction: the user still saw the import error.
Read-only inspection of host notebook processes found both running kernels in
`/home/fmoller/miniforge3/envs/SphericalHarmonics/bin/python` (Python 3.10), where
tifffile was absent. Installed the compatible `tifffile==2025.5.10` into that
environment with `pip --no-deps`. Verified the notebook's complete setup cell,
read-only loading of all three Bcat TIFFs, and Bcat/DAPI/overlay rendering in
SphericalHarmonics. The earlier organoid-gnn installation remains verified.
The notebook now prints its interpreter before importing dependencies and lists
all three supported environments. No source data or other packages changed.

2026-12-10 mesh/label slice comparison: the user requested loading the matching
outer mesh and overlaying its sections on the volume. This authorizes alignment
inspection; membrane projection and cell-area/adjacency algorithms remain deferred.

- Loaded the original 25/31/61 VTP meshes from
  `../NicoleData/20250929/fractal_output/day4p5/r0.zarr/A/06/0_fused_zillum_registered/meshes/nnorg_linked_corrected_smooth_multi_annotated_class_projection/`.
  The dataset `Readme.txt` documents corrected labels, seven smoothing passes,
  and disconnected-component removal during mesh generation.
- Added exact triangle/plane sections through VTK in
  `src/organograph/mesh/slices.py`; plotting remains in the existing plotting
  package. The notebook now compares amber label contours with dashed cyan mesh
  sections at crop midpoints, 25/50/75% of each axis, and eight XY depths, plus
  interactive independent mesh/label toggles with Bcat, DAPI or their overlay.
- No TIFF calibration was found. All three organs use the SAME provisional
  conversion (Z,Y,X)=(0.600,0.218,0.218) mesh units per voxel, origin zero.
  This is inferred from bounds and contour agreement, not independent acquisition
  metadata. No fitted translation, rotation, deformation or extra smoothing was
  applied. Plots remain in voxel coordinates. Original mesh geometry is intact.
- Visual findings: external contours follow each other closely over much of
  all three organs, with local differences more conspicuous in axial/cap views.
  The mesh is smoother and has no lumen-facing contour. Disconnected-looking
  profiles in 2D can belong to protrusions connected elsewhere in 3D. No calibrated
  numerical registration-error claim is made; residual offsets may reflect both
  the provisional conversion and source mesh processing.
- Artifacts: `exports/bcat_inspection/*_mesh_orthogonal.png`,
  `*_mesh_slices_{25,50,75}pct.png`, `*_mesh_depths.png`, and
  `mesh_comparison_metadata.json` (exact paths, mesh SHA256 hashes, conversion and
  its provisional status). Executed notebook remains
  `notebooks/inspect_bcat_field.ipynb`.
- Validation: three anisotropic translated-box section tests passed, including
  axis mapping, perimeter, no intersection outside the mesh and unchanged input
  coordinates. All 11 notebook code cells executed in SphericalHarmonics. Viewer
  smoke checks passed all three samples, all axis endpoints, channels and both
  contour toggles. Notebook schema, Python compilation and diff-whitespace checks
  passed; comparison figures were visually inspected. No jobs remain running.
- Next action: review the overlay together and confirm acquisition spacing/origin
  before interpreting small differences in physical units or projecting a 10 µm
  shell. Restart the notebook kernel after code updates to load the new controls.

2026-12-10 Bcat surface-projection experiment: the user authorized a NEW notebook
projecting the outer 5, 10 and 20 µm of Bcat and displaying rotatable Plotly meshes.
Cell segmentation, cell areas and adjacency remain outside the current task.

- Executed notebook: `notebooks/project_bcat_to_surface.ipynb`. Reusable
  numerical code: `src/organograph/projection/volume.py`. The new
  `plot_surface_projection_layers` in `src/organograph/plotting/fluorescence.py`
  reuses `plot_organoid_mesh` for side-by-side Plotly meshes. A dropdown switches
  maximum, mean and observed-depth fraction with shared scales across depths
  and persistent camera views. Standalone HTML viewers work offline.
- Definition: sample v - t*n along outward-normal negatives, with 0 <= t <= d
  for d=5/10/20 µm, step 0.25 µm, trilinear intensity interpolation and nearest
  label sampling. Validate closed/coherent mesh winding and orient a local copy.
  Samples must be inside the mesh/image and, by default, the supplied organoid
  label. Skip initial mesh/mask gaps, then stop permanently at the first tissue
  gap/exit. Do not jump across the lumen into a second wall. Mean is a trapezoidal
  line integral divided by observed length; missing values remain NaN. This is
  a normal-line projection, not a volume-weighted nearest-surface shell integral.
- Same provisional (Z,Y,X)=(0.600,0.218,0.218) µm/voxel and zero origin as the
  comparison notebook; acquisition calibration remains unconfirmed. One linear
  subdivision increases sampling to 71,994/71,998/71,998 vertices. Verification
  found exactly unchanged original vertices, zero distance of new vertices to
  the original piecewise-linear surface, and zero area change for organoid 25.
  No original mesh is modified or normalized. SUBDIVISIONS=0 uses native vertices.
- All three organs were computed in SphericalHarmonics (~33/35/32 seconds).
  Every vertex has at least one valid sample at every depth. Median observed
  lengths are 4.75 µm for d=5, 9.75 for d=10, and 19/19.5/19.5 for d=20.
  Coverage varies locally; it is available in hover and as a separate field.
  Deeper maximum projections visibly introduce additional bright crypt signal.
  These visual patterns are not yet validated cell boundaries.
- Artifacts: `exports/bcat_surface_projection/`, with coverage.csv, manifest.json,
  NPZ caches, standalone HTML, and preview PNGs. Current cache/viewer stems:
  `day4p5_A06_25_72203dd722de`, `day4p5_A06_31_f27feee45de4`,
  `day4p5_A06_61_1c05ea158e2b`. Cache identities include configuration, source
  TIFF/mesh SHA256 hashes, projection and normal-helper code hashes. Altered
  configurations produce separate cache files. Inputs remain read-only.
- Validation: seven new projection tests cover anisotropic XYZ/ZYX mapping,
  fractional interpolation of integer images, analytic linear-field mean/max,
  irregular depth endpoints, reversed winding, initial mask gaps, no resumption
  across a lumen, mesh exits, missing/out-of-image data and rejection of open
  meshes. Together with three mesh-section tests: 10 passed. Real-data maxima
  are monotonic across depths, means do not exceed maxima and coverage is in
  [0,1]. All four notebook code cells executed successfully in SphericalHarmonics;
  cache replay also passed. Plotly dropdown states were applied and rendered,
  all three organs' previews visually inspected, and the final initial camera
  framing adjusted to contain whole branched organs. Notebook schema, Python
  compilation and diff-whitespace checks passed. No jobs remain running.
- Next action: inspect and rotate these projected fields with the user, confirm
  acquisition calibration, and agree on projection choices before any cell
  boundary/area/adjacency algorithm. No publication or source-data edits occurred.

2026-12-10 selectable Bcat projection band: the user requested minimum/maximum
distance controls and switching the displayed organoid to A06_31.

- Updated and executed `notebooks/project_bcat_to_surface.ipynb` with A06_31
  as the only default organoid. The primary view is now a rotatable Plotly
  FigureWidget with separate minimum/maximum inward-depth sliders (0–20 µm,
  step 0.25 µm, initially 0–10 µm), a maximum/mean/coverage dropdown, and an
  optional auto-contrast checkbox. Updates retain the current camera. Crossing
  either endpoint moves the other to preserve a nonempty interval. Fixed
  contrast uses profile-derived limits shared by bands and intensity statistics.
- Added `reduce_surface_profiles` in `projection/volume.py` and
  `surface_projection_band_widget` in the existing plotting package. Cached
  normal profiles are reduced only within [minimum, maximum]; coverage divides
  by that band's width. Non-grid endpoints interpolate between observed samples,
  without extending into missing intervals. The original permanent stop at the
  first tissue exit still applies, even for a minimum beyond that exit. Missing
  faces remain gray. Source data, geometry and calibration are unchanged.
- Installed `anywidget==0.11.0` and its `psygnal==0.17.0` dependency in the user's
  SphericalHarmonics environment for Plotly 6 FigureWidget; existing packages
  were not upgraded. Added anywidget to the `fluorescence` optional dependency
  group. Live distance controls require a running kernel; the retained standalone
  HTML supports the original cumulative comparison and statistic dropdown.
- Cached A06_31 profiles (71,998 vertices × 81 offsets) in
  `exports/bcat_surface_projection/day4p5_A06_31_798c6aa71908.npz`, computed in
  33.3 seconds. Its matching HTML remains available for reference. Separate
  `band_profiles_manifest.json` and `band_profiles_coverage.csv` preserve the
  prior three-organoid manifests. Previous caches/viewers remain on disk.
  Preview PNGs: `day4p5_A06_31_band_0_10_max_preview.png`,
  `day4p5_A06_31_band_5_10_max_preview.png`, and
  `day4p5_A06_31_band_5_10_mean_preview.png` in the same export directory.
- Validation: 17 projection/section tests passed, including new band exclusion,
  endpoint interpolation, missing intervals and invalid-limit cases. All five
  notebook code cells executed in SphericalHarmonics, with saved widget state.
  Real-data callbacks checked 0–5, 5–10, 10–20, 0.3–1.7 and 19.75–20 µm across
  all three statistics, missing-face assignment, both endpoint-crossing cases,
  contrast toggles and retained camera state. Band callbacks took 0.126–0.358 s
  (kernel-side; frontend latency not measured). Cumulative numeric arrays match
  the previous A06_31 cache. Static renders were inspected; notebook schema,
  Python syntax and diff-whitespace checks passed. No jobs remain running.
- Next action: run the notebook in SphericalHarmonics to use the live controls,
  inspect useful depth bands with the user, and confirm acquisition calibration.
  Cell segmentation, areas and adjacency algorithms remain deferred.

2026-12-10 voxel-to-vertex Bcat comparison: the user requested a NEW notebook
comparing nearest-vertex voxel assignment with normal projection for the 3–5 µm
band, with the two fields unwrapped and plotted side by side. A06_31 remains
the selected organoid; cell segmentation/areas/adjacency remain deferred.

- Created and executed `notebooks/compare_bcat_projection_methods.ipynb` in
  SphericalHarmonics. It displays separate maximum and mean comparisons on the
  SAME 2D atlas, with pooled color limits per pair and gray missing faces.
  Original notebooks, source meshes, TIFFs and graph data are unchanged.
- Added `projection/voxel.py`: stream eligible raw voxel centers, assign each
  exactly once to its closest mesh vertex with a bounded cKDTree query, retain
  distances 3–5 µm, and require the matching organoid label and mesh interior.
  Mesh winding determines inside/outside; no normal directs voxel assignment.
  Band distance is explicitly to the nearest VERTEX, not a triangle. Maximum
  and arithmetic/voxel-volume mean are stored with contribution counts and
  mean vertex/triangle distances. No interpolation, smoothing or hole filling
  is applied to voxel intensities. Exact diagnostic triangle distance is
  measured from the closest point returned by libigl; fast-winding signed
  distance magnitude itself is approximate and is used only for the sign.
- Normal projection reuses the previous profile cache after source/code,
  calibration and geometry checks, with a recomputation fallback. Both methods
  use the identical 71,998 vertices/143,992 faces and provisional calibration.
  The notebook explains their distinct distance rules, sample populations,
  averaging weights, and first-exit versus independent-voxel eligibility.
- Added `mesh/unwrap.py` and `plot_surface_atlas_comparison` in the existing
  plotting package. Installed `xatlas==0.0.11` in SphericalHarmonics and declared
  the optional `surface-unwrapping` dependency. The cut atlas has 15 patches,
  74,407 display vertices (seam duplicates), and exactly all source triangles.
  No flipped/collapsed triangles were detected within patches. Relative area
  ratios at the 5th/50th/95th percentiles are 0.789/1.013/1.223; UV areas and
  distances are not physical measurements. Both panels share the same seams.
- Results: 3,310,261 voxels assigned in 31.0 seconds; 99.506% of vertices and
  99.482% of complete-face physical area observed, versus 99.989%/99.981% for
  normal profiles. Median support is 41 voxels versus 9 normal samples (2 µm
  observed path). On 71,635 jointly observed vertices, Pearson correlations
  are 0.9426 for maximum and 0.9884 for mean. Broad membrane patterns agree;
  voxel maxima tend to be brighter (median difference +178.96 intensity units),
  while mean differences are smaller (median +3.77). This is not a validation
  of improved biological accuracy or proof of normal instability. Per-vertex
  mean vertex-minus-triangle distances have median 0.0183 µm and p95 0.0411 µm.
- Artifacts: `exports/bcat_projection_comparison/`, projection/cache stem
  `day4p5_A06_31_3_5um_a4b65277e385`, atlas cache
  `day4p5_A06_31_atlas_d2d9417717fd.npz`, `_max.png/.pdf`, `_mean.png/.pdf`,
  `_support.csv`, `_comparison.csv` and `_manifest.json`. Cache identities
  include source/configuration/code hashes and xatlas version for the atlas.
- Validation: 24 projection/section tests plus one atlas correspondence test
  passed. New tests cover independent anisotropic box enumeration, raw-value
  aggregation, label filtering, exterior voxels inside the mesh bounding box,
  reversed winding, batch invariance, no image overlap, invalid bands, and
  exact scalar/face preservation through seam duplication. Real-data bounded
  queries reproduce the unrestricted trial's max/mean/count arrays exactly.
  All six notebook code cells executed; both comparison renders were inspected.
  Python syntax, notebook schema and diff-whitespace checks passed. No jobs
  remain running.
- Next action: review the paired 2D fields with the user and decide whether
  nearest-vertex aggregation merits further investigation. Confirm acquisition
  calibration before interpreting distances or considering cell-area inference.

2026-12-10 binary patch overlays: the user requested binarizing the two
projections by their patch medians and overlaying the matching unwrapped patch.

- Added a primary "Binary overlay of one patch" section to
  `notebooks/compare_bcat_projection_methods.ipynb`, with patch 1–15 and mean/max
  selectors. Default: A06_31, 3–5 µm, patch 1, mean. The saved widget includes
  its initial rendered image; changing controls requires a live kernel.
- Added `binarize_surface_patch`, `plot_binary_patch_overlay` and
  `binary_patch_overlay_widget` to the existing plotting module. Each projection
  uses its OWN median over finite, unique original vertices in the chosen
  patch; seam duplicates and vertices outside the patch do not affect it.
  Strictly above the median becomes 1; below/equal becomes 0. Missing values
  stay NaN and are excluded from median/agreement calculations. Original
  intensities and geometry are unchanged.
- Overlay colors: white = both 0, cyan = normal only 1, magenta = voxel only 1,
  black = both 1, gray = missing in either. Vertex categories are drawn as flat
  regions within triangles, without interpolation or smoothing of the masks.
  Binary agreement uses jointly observed unique vertices, not UV patch area.
- Added an export cell for the current widget selection: PNG/PDF plus an NPZ
  containing both masks, source vertex IDs, thresholds and provenance. Initial
  artifacts use stem
  `exports/bcat_projection_comparison/day4p5_A06_31_3_5um_a4b65277e385_patch01_mean_binary`.
  Patch-1 mean medians are 1760.58638 (normal) and 1803.6 (voxel), with 96.1%
  binary agreement on 13,042 jointly observed vertices.
- Validation: analytical checks covered independent medians, patch locality,
  ties, missing/all-missing fields, duplicate seam vertices, discrete categories
  and unchanged inputs. All 15 patches × mean/max passed real-data threshold
  and widget-render checks; all eight notebook code cells executed successfully
  in SphericalHarmonics. Saved selectors reset to patch 1/mean. Preview visually
  inspected; notebook schema, syntax and whitespace checks passed. No jobs remain.
- Next action: inspect binary disagreements with the user. This display
  threshold does not introduce a cell segmentation or adjacency algorithm.

2026-12-10 signal-started mean voxel projection (complete): the user chose MEAN
and voxel projection only for future inspection, and requested all three organs
in a new Plotly notebook. After clarification, the averaging band is first
detected signal through TWO µm farther inward, with three controls: initial
search depth, maximum allowed start depth, and inward extent. This supersedes
the initially considered fixed end at 5 µm. Defaults are 0/20/2 µm; both actual
bounds move together. No signal in the allowed range means an empty projection,
not a fabricated or clamped start. A late start may exceed the old 5 µm endpoint.

- Implemented `project_signal_started_voxel_mean` and per-Z background
  threshold estimation in `projection/voxel.py`. Current detection heuristic:
  background median + 3 × 1.4826 × MAD from label-zero samples, XY clearance
  2 µm; first 0.5 µm depth bin containing at least two above-threshold voxels,
  with onset at its shallowest signal voxel. All settings are exposed; one
  signal voxel gives a literal first threshold crossing. Thresholds locate the
  start only; all raw intensities in the following 2 µm are averaged.
- Created `notebooks/project_bcat_signal_started_voxels.ipynb`, with the three
  main controls, threshold overrides, diagnostics and cache provenance. Added
  `plot_signal_started_voxel_mean` to existing plotting code; its Plotly dropdown
  offers mean intensity, detected start depth and contributing voxel count.
- Validation: 33 projection/section tests passed, including delayed
  starts, moving endpoints, no signal, maximum-start exclusion, configurable
  initial search depth, below-threshold samples retained after onset, per-Z
  thresholds, two-voxel support, batch invariance, anisotropic translated
  coordinates, unchanged inputs and background fallback. A late start's end
  was explicitly tested beyond the maximum allowed start, retaining its full
  requested thickness. All five notebook code cells executed in SphericalHarmonics
  from the completed caches; three embedded Plotly views and standalone HTMLs
  were saved. All mean/start/count dropdown states were checked with retained
  cameras; missing/all-missing rendering passed, and real-data mean/start
  previews were rendered with all three mean fields visually inspected.
- Completed cache/viewer stems in `exports/bcat_signal_voxel_projection/`:
  `day4p5_A06_25_e2f7c115e758`, `day4p5_A06_31_d01868509e3f`, and
  `day4p5_A06_61_42d064b1cb86`. Numerical runs took 168.2/225.4/216.9 seconds.
  Additional artifacts: `manifest.json`, `projection_summary.csv`,
  `background_thresholds.png`, and each organoid's `_mean_preview.png` and
  `_start_preview.png`. The manifest records sources, configuration, per-Z
  thresholds and implementation hashes. Mean color limits are shared across
  organs (812.20–6521.58 raw intensity, display clipping only).
- Results for 25/31/61: detected vertices 97.683%/99.947%/99.268%; median starts
  0.454/0.430/0.510 µm; p95 starts 2.648/1.310/2.025 µm. Starts deeper than the
  old 5 µm endpoint occur at 1.781%/0%/2.600% of vertices and receive a moving
  2 µm averaging band. Median starts in the upper 20% of mesh Z coordinates
  are 1.135/0.935/0.794 µm. No background slices required interpolation.
  Missing values are explicit and detection remains an adjustable heuristic,
  not calibrated biological ground truth. Physical calibration is provisional.
- Execution recovery: the original notebook runner terminated after its first
  cache, but its owned kernel continued the numerical loop. All three caches
  completed, that kernel was shut down and verified exited, and a fresh kernel
  successfully replayed the notebook. No task jobs remain running. Syntax,
  notebook-schema and whitespace checks passed. Source data remain read-only.
- Next action: inspect all three rotatable fields with the user, particularly
  start-depth and low-support regions, and tune the exposed three depth controls
  or signal threshold if needed. Mean voxel projection is the agreed default;
  cell segmentation/areas/adjacency remain deferred.

2026-12-10 quick projection timing comparison: the user is reconsidering the
projection scheme and requested a speed check. No scheme or notebook was changed.

- Fresh, single-run comparison in SphericalHarmonics on A06_31: 71,998 vertices,
  fixed 3–5 µm band, same source mesh/label/calibration, normal step 0.25 µm.
  Images and labels were copied into RAM before timing; loading, plotting and
  cache serialization were excluded. Both existing implementations performed
  their normal validation, geometric queries, filtering and reductions.
- Normal projection plus band reduction: 18.808 s. Distance/nearest-vertex
  voxel projection: 30.116 s. Distance took 1.601 times as long (normal about
  38% less time). Normal sampling evaluated 1,511,958 points across 0–5 µm,
  retaining its first-exit rule before reducing 3–5; distance projection searched
  24,977,198 candidate voxels and retained 3,310,261. Both outputs matched the
  earlier comparison arrays. This measures the current implementations for a
  fixed band, not equivalent signal-onset-aware implementations.
- Timing/provenance artifact:
  `exports/bcat_projection_comparison/projection_timing_A06_31.json`.
  The user's active signal-started notebook was read back with controls 3/10/2
  µm; preserve these user edits. Its newer cached distance runtimes are
  101.34/121.58/118.04 s for 25/31/61, but these include a deeper adaptive search
  and are not directly comparable to the fresh fixed-band timing.
- No jobs remain running. Next action: user decides whether to change scheme;
  implementing signal-start detection along normals has not yet been requested.

2026-12-10 signal-started mean normal projection (complete): the user chose
normal sampling and clarified the three depth controls. This supersedes the
voxel method as the preferred projection for subsequent inspection.

- Exact rule: skip at least `MIN_START_DEPTH_UM` from the mesh, find the first
  above-threshold normal sample in the inclusive interval from minimum to
  `MAX_START_DEPTH_UM`, then average the following `INTEGRATION_DEPTH_UM`.
  There is no additional skip after delayed signal detection. No signal in the
  search range means missing data. Maximum start bounds the start only, not the
  integration end. Preserved the user's latest values: **3 / 10 / 2 µm**.
  Thus normal signal at 3 averages 3–5; delayed signal at 6 averages 6–8;
  signal exactly at 10 averages 10–12; signal only beyond 10 is excluded.
- Added `projection/normal_signal.py`, reusing the existing normal sampler.
  Trilinear intensity interpolation, 0.25 µm sampling, exact search endpoints,
  outward area-weighted normals, leading label-gap allowance and permanent
  first-exit termination are retained. The per-Z background threshold is
  interpolated at each sample's Z coordinate; detection uses the literal first
  sample strictly above threshold. All valid intensities after onset, including
  dim samples, enter the trapezoidal line mean. Coverage reports observed /
  requested integration length; no signal or zero observed length gives NaN.
- New executed notebook: `notebooks/project_bcat_signal_started_normals.ipynb`.
  Three main depth controls, threshold overrides, shared intensity limits,
  provenance caches and diagnostics are included. Added
  `plot_signal_started_normal_mean` to the plotting package, sharing the Plotly
  implementation with the preserved voxel plotting interface. Dropdown views:
  mean intensity, detected start depth and observed integration coverage.
  Hover exposes actual start, requested end, sampled length and coverage.
- Completed cache/HTML stems in `exports/bcat_signal_normal_projection/`:
  `day4p5_A06_25_3d42a5afdd7d`, `day4p5_A06_31_ba85691e5db6`, and
  `day4p5_A06_61_dd73fb27d971`. Numerical runs took 22.71/22.19/21.61 seconds.
  Additional artifacts: `manifest.json`, `projection_summary.csv`,
  `background_thresholds.png`, mean previews for all three and start/coverage
  previews for A06_31. Raw normal profiles are retained in the NPZ caches.
- Results for 25/31/61: finite mean at 96.308%/99.989%/98.787% of vertices;
  all detected bands have the full requested 2 µm available. Median starts are
  3 µm for all three; p95 starts are 5.75/3.00/6.25 µm. Starts beyond 5 µm
  occur at 5.721%/0%/6.984% of vertices. No background slices required
  interpolation. Shared display limits are 808.53–6979.49 raw intensity.
  Signal detection remains an adjustable heuristic; physical calibration
  remains provisional, using the previously recorded spacing and zero origin.
- Validation: 45 relevant projection/section tests passed (12 new normal
  cases), including delayed starts without extra skip, inclusive maximum,
  missing signal, dim integration samples, gaps, off-grid integration ends,
  equal search bounds, per-Z thresholds, translated anisotropic volumes and
  unchanged inputs. All five notebook code cells ran in SphericalHarmonics.
  Independent real-data checks verified every first crossing and 100 means
  per organoid; all dropdown states preserved cameras, the all-missing view
  and previous voxel plotting interface worked. Rendered views were inspected;
  notebook schema, syntax and whitespace checks passed. No jobs remain running.
- Next action: inspect the three normal-projected fields with the user and
  adjust depth controls or detection thresholds as needed. Cell segmentation,
  cell areas and adjacency algorithms remain deferred.

2026-12-10 local Bcat binarization (complete): the user requested the first
boundary-detection step, accounting for uneven illumination. Their proposed
later fitting priors are 5–7-sided cell polygons and approximately straight
edges determined by corners. Those priors and gap repair are not applied by
this binarization stage.

- Created and executed `notebooks/binarize_bcat_surface.ipynb` for all three
  organoids. It loads the latest normal-projection manifest/caches (currently
  3/10/2 µm), preserving the TIFFs, projection arrays and geometry.
- Added reusable numerical functions in `projection/binarize.py`: bounded
  mesh-edge shortest-path neighborhoods, barycentric-area-weighted local
  percentiles, and a separate fast threshold operation. Defaults: radius 8 µm;
  local percentiles 10/50/90; threshold halfway between the 10th and 90th;
  relative contrast (q90-q10)/q50 at least 0.10. Strictly above threshold is 1;
  ties and low-contrast/flat neighborhoods are 0. Require 10 observed neighbors
  and 50% observed neighborhood area. Missing/insufficient support stays NaN.
  Neighborhoods follow surface connectivity rather than Euclidean proximity
  across folds. Mesh-edge distances approximate intrinsic distances, retaining
  the provisional calibration. No fixed foreground fraction is imposed.
- Plotting lives in `plotting/binarization.py`, reusing the existing mesh
  plotting helper. Each organoid has raw/binary Plotly panels: black=1,
  white=0, gray=unknown. The live widget exposes organoid, radius, threshold
  fraction and minimum relative contrast with an explicit Apply button.
  Threshold changes reuse statistics; new radii compute new neighborhoods.
  Both widget and offline HTML link cameras; applied updates retain the pose.
  An export cell saves the currently applied selection with provenance.
- Artifacts in `exports/bcat_local_binarization/`: statistics caches, binary
  NPZs with original mesh/projected mean/local diagnostics, offline HTMLs,
  comparison previews, `manifest.json` and `binarization_summary.csv`.
  Binary stems: `day4p5_A06_25_f1031c94095c_binary`,
  `day4p5_A06_31_7caa65aca07b_binary`, and
  `day4p5_A06_61_31dbbc3ab709_binary`. Initial selected widget export:
  `day4p5_A06_31_81bff2b5ca32_selected`.
- Neighborhood runs took 15.23/12.81/11.68 seconds for 25/31/61. Bright
  fractions of classified surface area are 34.57%/33.43%/31.79%; unknown
  fractions of total area are 3.724%/0.0063%/1.577%. These masks are candidate
  membrane evidence and retain visible noise and gaps for later modelling.
- Validation: 12 focused tests passed, including surface connectivity,
  physical scale and batch invariance, area-weighted percentiles, missing and
  insufficient support, ties, uniform/noisy regions and unchanged inputs.
  A synthetic spatially varying illumination check retained 97.53% of the
  reference classifications in the interior. All three real-data masks obey
  the recorded rule. Plotly previews were inspected; widget threshold,
  organoid and radius updates, bidirectional camera linking and all-missing
  rendering passed. A camera reset during updates and a widget NaN-serialization
  warning were fixed before refreshing the executed notebook. All seven code
  cells completed in SphericalHarmonics without errors or warnings; schema,
  syntax, JSON and whitespace checks passed. No task jobs remain running.
- Next action: inspect/tune the local masks with the user before implementing
  missing-boundary repair and corner/polygon fitting with the proposed priors.

2026-12-10 retain weak projection measurements and enable live threshold tuning
(complete): the user reported extra gray regions relative to the original
fixed 3–5 µm normal projection, and requested more permissive interactive
binarization after fixing that discrepancy.

- Diagnosis: strict onset detection was converting measured weak profiles to
  NaN whenever no sample crossed its background threshold. For 25/31/61,
  adaptive missing counts were 2658/8/873 versus 11/8/6 in the fixed 3–5 band.
  The lost 2647/0/867 vertices had actual measured intensities in that band.
  A06_61's old notebook cache gives exactly the same fixed-band means as the
  newer cached profiles, with identical vertices/faces. The old widget also
  defaults to max rather than mean, affecting brightness but not explaining
  these extra missing values. Its user-edited settings were preserved.
  Evidence: `exports/bcat_signal_normal_projection/missing_signal_diagnosis.json`.
- Added explicit `no_signal_policy="minimum_band"` to the normal notebook:
  detected starts retain their original shifted bands; failed detection falls
  back to measured [minimum start, minimum start + integration depth], currently
  3–5 µm. No deeper fallback or filling is used. Truly absent/zero-length
  measurements remain NaN. `fallback_used` and status code 3 identify retained
  weak measurements independently of `signal_found`. The library also retains
  the old opt-in/default `"missing"` policy for compatibility. This supersedes
  the notebook's earlier rule equating no detected onset with no measurement.
- All detected-start results remain unchanged; all fallback means match the
  fixed 3–5 band. Missing counts now match 11/8/6. Refreshed normal notebook,
  HTMLs, diagnostics and schema-v2 caches with stems
  `day4p5_A06_25_7014e10fb5a0`, `day4p5_A06_31_72e6b6863435`, and
  `day4p5_A06_61_e3ac8cb55ab2`. Plotly exposes selected start, integration
  coverage and shallow-fallback views; hover also identifies the fallback.
- Moved the binarization widget ahead of the default three-organ comparison
  plots. Threshold and contrast controls now update on release, with 0.01
  increments; radius edits remain pending until Recompute neighborhood.
  Organoid changes apply automatically, both cameras remain linked, and field
  updates retain the pose. The contrast veto is now an explicit checkbox,
  initially off. Gentler notebook defaults: threshold fraction 0.30 and
  minimum relative contrast 0.0. Initial widget organoid is A06_61, matching
  the user's current fixed-band comparison. New source loading requires the
  updated normal projection schema; exports also retain the source fallback
  flag. Hover values are rounded only for display/JSON size, not analysis.
- Refreshed `notebooks/binarize_bcat_surface.ipynb`, cached fields, standalone
  viewers and comparison previews. New binary stems in
  `exports/bcat_local_binarization/`: `day4p5_A06_25_3f6eccda4a94_binary`,
  `day4p5_A06_31_d45688222e18_binary`, `day4p5_A06_61_f0a9f195cf4f_binary`.
  Initial selected export: `day4p5_A06_61_2aef00c29598_selected`.
  Bright fractions of classified surface area at the gentler default are
  51.87%/50.09%/47.34%; unknown area is 0.0140%/0.0063%/0.0103%, all due to
  missing source measurements. Threshold choice remains for user inspection.
- Validation: 43 focused numerical tests passed, including five new fallback
  regressions (weak/zero values, unchanged delayed starts, absent support,
  leading gaps, permanent first exit and no deeper fallback). Both notebooks
  executed in SphericalHarmonics without errors/warnings. Real-data checks
  verified every retained fallback against the fixed band, source provenance,
  binary rules and widget changes. Live threshold update on A06_61 took 0.118 s.
  Synthetic and real widget checks covered live sliders, optional contrast
  veto, pending/applied radius, organoid switching and preserved linked cameras.
  All three rendered comparisons were inspected; notebook schema, strict JSON,
  saved widget state, code hashes and whitespace checks passed. No jobs remain.
- Next action: user tunes membrane-candidate masks with the live controls;
  boundary repair, corner/polygon fitting and cell adjacency remain deferred.

2026-12-11 fixed 3–5 µm mean becomes the preferred Bcat default (complete):
the user preferred the field in `project_bcat_to_surface.ipynb` with min=3,
max=5 and mean, and requested that those settings become the default.
This explicitly supersedes signal-dependent bands for the binarization input.

- Diagnosis: binarization still used adaptive start depths, affecting 11.918%
  of A06_25, 0.0083% of A06_31 and 11.103% of A06_61 vertices relative to the
  fixed 3–5 mean. It also used different color scaling: per-mean-field limits
  in the widget and pooled limits in the three-organ exports, while the original
  widget used per-organoid percentiles of all cached normal samples. Thus both
  the numerical field and its display differed, even with mean selected.
- Updated `project_bcat_to_surface.ipynb` and the band widget's defaults to
  fixed 3–5 µm mean; preserved the user's selected organoid A06_61. Corrected
  stale notebook prose describing A06_31 and a 0–10 default. Cumulative panels
  remain explicitly labeled as optional references.
- `binarize_bcat_surface.ipynb` now loads the SAME raw normal-profile caches
  and calls the SAME `reduce_surface_profiles` function for every vertex.
  It no longer reads adaptive projection means or fallback flags. The shared
  A06_31/A06_61 profile caches were reused; the missing A06_25 profile cache
  was created as `exports/bcat_surface_projection/day4p5_A06_25_30ca6855502e.npz`.
  Numerical calibration, mesh subdivision, label filtering and sampling remain
  those of the original projection notebook.
- Added `surface_display_limits` to the plotting package and reused it in
  both viewers. Binarization now uses each organoid's original profile-derived
  1st/99.5th-percentile limits, Viridis and the same unshaded lighting. Limits
  for 25/31/61 are 803.54–5583.71 / 794.13–7114.65 / 747.36–7181.96.
  A separate Auto contrast image checkbox matches the original selected-band
  auto mode. Display changes leave raw means, binary masks and thresholds
  unchanged. Live threshold, contrast-veto, radius and camera controls remain.
- New fixed-band caches and manifest in `exports/bcat_fixed_band_projection/`:
  `day4p5_A06_25_6ae0a64c1388`, `day4p5_A06_31_27edb1947331`,
  `day4p5_A06_61_f7bd3a741547`. Refreshed binary caches/HTMLs/previews in
  `exports/bcat_local_binarization/`: `day4p5_A06_25_2b612946f1a0_binary`,
  `day4p5_A06_31_e9bc4382f60b_binary`, `day4p5_A06_61_b4cf80435097_binary`.
  Selected-widget export: `day4p5_A06_61_3d02f7c9b252_selected`. Manifests
  record the fixed band, source profiles and per-organoid display limits.
- Validation: 26 existing volume-projection/binarization tests passed. Both
  notebooks executed successfully in SphericalHarmonics without warnings.
  For all three organoids, every cached vertex mean exactly matches the
  original fixed-band reduction; the live viewers match colored geometry,
  observed intensities, color limits, colorscale and lighting in BOTH fixed
  and auto-contrast modes. Display toggles preserve masks; threshold changes
  preserve both cameras. Three rendered comparisons were inspected. Evidence:
  `exports/bcat_local_binarization/viewer_consistency.json`. Notebook schemas,
  strict widget JSON, saved widget state, provenance and whitespace checks
  passed. No jobs remain running.
- Next action: inspect and tune the local binary masks using fixed 3–5 µm
  normal means. Adaptive-start notebooks remain available as earlier
  experiments; polygon fitting, missing-edge repair and adjacency are deferred.

2026-12-11 continuous Bcat contrast gain notebook (complete): the user now
wants continuous intensity for later fitting, with local background retained
and approximately uniform signal-to-background contrast. This supersedes
binarization as the next inspection step; existing notebooks remain available.

- Added `notebooks/equalize_bcat_surface_contrast.ipynb` for all three organoids,
  using the same fixed 3–5 µm inward-normal MEAN caches and original-viewer
  display limits. No new projection or binary classification is performed.
- Added reusable numerical code in `projection/contrast.py` and linked Plotly
  views/widget in `plotting/contrast.py`. Local background B and signal reference
  H are area-weighted 10th/90th percentiles within 8 µm mesh-edge neighborhoods.
  Compatible existing local-statistics caches are reused. The common target T
  is the area-weighted 75th percentile of H−B across all three organs: 2948.546
  intensity units. Gain is clipped to 0.25–4 and blended with unity by strength.
  Apply `adjusted = original + (gain−1)*max(original−B, 0)`: the estimated
  baseline and every sample at/below B remain exactly unchanged. Small signals
  stay continuous; missing measurements remain missing. Flat/unsupported
  neighborhoods retain their original values with gain 1. Noise above B may
  also be amplified; the gain cap and background control expose this limitation.
- Widget controls target difference, strength, gain limits, neighborhood radius
  and percentiles. Radius/percentile edits apply on Recompute; other controls
  update on release. Original/adjusted intensity always share color limits,
  including optional shared auto contrast. Background, gain and continuous
  excess views have labeled diagnostic scales. Rotation stays linked and
  retained during changes. Initial organoid is A06_61. Selected exports use
  the applied widget settings; all-organ exports retain notebook initial settings.
- Saved original intensity, adjusted intensity, background, gain, signed excess
  and full source/algorithm provenance under `exports/bcat_contrast_equalization/`.
  Default cache/HTML stems: `day4p5_A06_25_6b617e31f39a_gain`,
  `day4p5_A06_31_c98c9ade1248_gain`, `day4p5_A06_61_f4e82f8a592b_gain`.
  Initial selected export: `day4p5_A06_61_501e917f2928_selected`.
  Original values remain the reference for absolute fluorescence comparisons.
- Recomputed local percentiles on the adjusted fields to measure actual
  contrast uniformity. Area-weighted contrast p90/p10 ratios for 25/31/61 fell
  from 4.057/5.457/4.586 to 1.374/1.442/1.243; adjusted median contrasts are
  2919.9/2883.0/2936.6. Gain caps affect 8.62%/13.98%/5.65% of observed area.
  Missing counts remain 11/8/6. Evidence: `contrast_summary.csv`,
  `measured_contrast_distribution.png`, adjusted-statistics caches and manifest
  in the same export directory. This is a contrast diagnostic, not validation
  of biological boundaries.
- Validation: 24 focused contrast/binarization tests passed. All seven code
  cells executed successfully in SphericalHarmonics without errors/warnings.
  Real-data checks verified exact source/mesh preservation, unchanged samples
  at/below B, continuous gain formula, missingness and common color scales.
  Synthetic and real widget checks covered strength-zero identity, diagnostic
  views, gain/target controls, pending/applied neighborhoods, organoid switching,
  display-only auto contrast and linked/retained cameras. A real gain update
  took 0.139 s. All three paired renders, background/gain maps and measured
  distributions were inspected. Notebook schema, strict JSON, saved widget
  state, source/code provenance and syntax/whitespace checks passed. No jobs
  remain running.
- Next action: inspect/tune the continuous gain fields before designing cell
  boundary fitting. Polygon fitting, missing-edge repair and adjacency remain
  deferred.

2026-12-11 Bcat notebook consolidation (complete): the user requested about
3–4 clearly titled notebooks in a dedicated subfolder before starting fitting.

- The active collection is now `notebooks/bcat/`, with a README and navigation
  links between four executed notebooks:
  `01_raw_data_and_alignment.ipynb`, `02_surface_projection.ipynb`,
  `03_projection_method_comparison.ipynb`, and
  `04_local_contrast_preparation.ipynb`. Use SphericalHarmonics. Main workflow:
  01 → 02 → 04; notebook 03 is optional.
- Notebook 02 now owns fixed 3–5 µm normal-mean generation for all three organs,
  previously embedded in the binarization notebook. It retains the depth-band
  widget and original display limits. Notebook 04 consumes that shared manifest,
  retains continuous background-preserving gain as the preferred path, and
  includes the binary threshold widget/selection export as an optional final
  section. Binary controls do not overwrite gain state or source intensities.
- Notebook 03 retains voxel-versus-normal projection, shared atlas/patch
  comparisons, and optional cached viewers for both earlier signal-start trials.
  Their full parameter-editing/recomputation notebooks remain in the archive;
  their numerical APIs remain unchanged. Notebook 01 retains raw Bcat/DAPI,
  label and mesh-slice inspection. No library or numerical algorithm changed.
- Preserved all seven originals including outputs byte for byte in
  `exports/bcat_notebook_archive/2026-12-11_before_consolidation.zip` before
  removing them from the top-level notebook folder. Checksums and old-to-new
  mapping are in `consolidation_manifest.json` alongside it. Historical notebook
  paths in earlier plan entries refer to these archived originals. Unrelated
  notebooks, source data and existing artifacts were retained.
- Artifact links now resolve from the nested notebook location even if the
  kernel starts at the project root. Duplicate all-organ mesh figures are
  optional in notebook 04; the organoid dropdown and offline HTML exports remain.
  The four active notebooks total about 75 MB, down from about 354 MB across
  the seven originals, while retaining saved widget state and inspected outputs.
- Validation: all 35 code cells executed successfully from `notebooks/bcat/`
  in SphericalHarmonics, without errors/warnings. All six optional normal/voxel
  reference views loaded; optional binary tuning and selected export passed
  with raw/gain arrays and the gain widget unchanged. Project discovery and
  artifact links passed from the root, `notebooks/` and `notebooks/bcat/`.
  Fixed-band and continuous-gain caches AND manifests remain byte-for-byte
  identical. Notebook schemas, strict JSON, saved widget state and local links
  passed. Evidence: `exports/bcat_notebook_archive/validation.json`. No jobs remain.
- Next action: use `notebooks/bcat/04_local_contrast_preparation.ipynb` to tune
  or inspect continuous fields, then discuss the cell-boundary fitting stage.

2026-12-11 nuclei/Bcat alignment before cell-boundary fitting (complete): the
user requested a new fitting notebook, initially showing projected nuclei on
the processed Bcat surface for all three organoids, colored by projection distance.

- Added executed `notebooks/bcat/05_cell_boundary_fitting.ipynb`, titled
  "Bcat 5 — Cell-boundary fitting: nuclei alignment". It loads notebook 04's
  unchanged continuous `equalized` fields and original per-organoid display
  limits. Fitting, Voronoi tessellation and boundary inference are not performed.
  The guide now includes the inspection notebook in the 01 → 02 → 04 → 05 path.
- Nuclei come from the matching 20250929 `cell_features_class.csv`, with
  configured `0.x_pos`, `0.y_pos`, `0.z_pos` coordinates. Read only identity/
  coordinate columns, reuse `prepare_cells_table` and `make_nuclei_extractor`,
  preserve graph-preprocessing cell order, and cache the three-organoid subset
  with original row/cell IDs and source hashes. No image-coordinate conversion
  or registration is fitted to the nuclei.
- Reused `project_nuclei_to_mesh`, the graph normalization and duplicate handling
  on the original ~18,000-vertex meshes. Every original vertex maps with exactly
  zero error into the ~72,000-vertex Bcat meshes; no finer-grid reprojection or
  Bcat interpolation is used. Default cutoff is 20 µm = 2 normalized graph
  units, applied before duplicate resolution. Set the notebook cutoff to None
  to include all nuclei. Point color is actual nucleus-to-final-vertex distance,
  including any duplicate-resolution movement, using a common 0–20 µm scale.
- Plotting lives in `plotting/bcat_fitting.py`, reusing `plot_organoid_mesh` and
  `add_mesh_overlay`. It restores per-nucleus order after the existing overlay
  helper sorts/deduplicates vertex IDs, preventing color/ID mismatch and retaining
  overlapping assignments. Points stay exactly on vertices; separate Bcat and
  distance colorbars, cell-ID/distance hover, point-size buttons and a legend
  visibility toggle are available in notebook and standalone HTML viewers.
- Projected/total nuclei: 349/349, 1028/1042, 930/955 for 25/31/61. The cutoff
  excludes 0/14/25, retained in CSV/NPZ with ID −1 and missing projected values.
  Duplicate resolution moves 0/8/4 nuclei; no duplicate assignments remain.
  Median final distances are 5.692/6.486/5.847 µm. All retained vertices have
  measured Bcat. These are inspection diagnostics, not biological fit scores.
- Artifacts in `exports/bcat_nuclei_alignment/`: subset `nuclei_56c5dcb26bfc.npz`,
  NPZ/CSV/HTML stems `day4p5_A06_25_1642984d73cd_nuclei`,
  `day4p5_A06_31_d09f8bb7d06c_nuclei`,
  `day4p5_A06_61_838d060c5d82_nuclei`, plus manifest, projection summary,
  validation JSON and three rendered previews.
- Validation: all four code cells executed in SphericalHarmonics without errors
  or warnings, including reuse of the nuclei subset cache. Every retained
  original vertex ID and cell ordering matches the existing saved cell graphs
  exactly; original/transformed centroids and projected coordinates also match.
  Checked unchanged Bcat/geometry, exact vertex coordinates, point-color/ID order,
  shared distance limits, rejected points, repeated/unsorted indices, missing
  Bcat faces and empty overlays. All three final renders were inspected. Notebook
  schema/strict JSON, provenance hashes, syntax, links and whitespace checks
  passed. No jobs remain running.
- Next action: inspect the nuclei overlays in notebook 05 before specifying or
  implementing cell-boundary fitting.

2026-12-11 replace notebook 03 with nuclei/Bcat projection comparison (complete):
the user requested notebook 05's alignment content in notebook 03 and a projection
toggle. They explicitly clarified that the toggle should change the Bcat field,
keeping projected nuclei fixed.

- Replaced the atlas/patch/signal-start content of
  `notebooks/bcat/03_projection_method_comparison.ipynb` with the nuclei-loading,
  projection and alignment workflow from notebook 05, plus live organoid and
  Bcat-method controls. Title: "Bcat 3 — Nuclei alignment and projection comparison".
  Notebook 05 itself remains unchanged as the fitting draft. Both originals with
  saved outputs are preserved in
  `exports/bcat_notebook_archive/2026-12-11_before_alignment_comparison.zip` with
  checksums; the guide links the archive and now routes inspection 01 → 02 → 04 → 03.
- Normal based uses notebook 04's processed normal mean exactly. Distance based
  uses the existing raw-voxel-to-nearest-Bcat-vertex algorithm on the identical
  mesh, inside the matching organoid label/mesh, over the same fixed 3–5 µm band.
  Mean only. Distance-field local background/high estimates are computed from
  that field using the same radius/percentiles/support rules; target contrast
  2948.546, gain limits 0.25–4 and strength 1 are copied from notebook 04's manifest.
  Bcat color limits are identical between methods for each organoid. No new
  nucleus projection method, cell fitting or missing-data filling was introduced.
- Added comparison widget and standalone comparison builder to
  `plotting/bcat_fitting.py`. Switching only changes Bcat intensity and its
  observed/missing face masks. The 349/1028/930 nuclei, their assigned vertices,
  distances and 0–20 µm color scale are fixed. Camera, point size and legend
  visibility survive method/organoid changes. Both methods are also available
  via buttons in each offline HTML. The default live view is A06_61 / Normal based.
- Artifacts are in `exports/bcat_projection_alignment/`: raw distance cache stems
  `day4p5_A06_25_3c8c256c02dc_distance`, `day4p5_A06_31_0f0d01f68936_distance`,
  `day4p5_A06_61_6028377eda15_distance`; processed stems
  `day4p5_A06_25_68b2ff2d07c6_distance_gain`,
  `day4p5_A06_31_0fba3c954d78_distance_gain`,
  `day4p5_A06_61_50cd5ced5cf7_distance_gain`. A06_31 reused its prior matching
  raw voxel comparison. Per-organoid `*_projection_comparison.html`, manifest,
  summary, validation JSON and six previews are saved alongside the caches.
- Normal missing-vertex counts stay 11/8/6; distance counts are 1442/356/147.
  The additional gray regions reflect empty eligible voxel assignments, and
  remain missing through contrast processing. Both source fields retain their
  own support masks; projected nuclei are not removed when Bcat is unavailable.
- Validation: all six code cells executed in SphericalHarmonics without errors
  or warnings; the initial run took 94 s and the cached rerun reused every field.
  Real and synthetic widget checks verified field/mask changes, fixed ordered
  nucleus coordinates/colors/IDs, common scales and retained camera/size/visibility
  across both methods and all three organs. Median live switch took 0.171 s.
  Replayed the standalone buttons' targeted trace updates and rendered both
  methods for all organs; inspected the distance views and normal reference.
  Verified exact normal-field/manifest preservation, identical gain settings,
  unchanged below-background samples/missingness, and exact A06_31 raw-cache
  reuse. Notebook schema, strict JSON, saved widget state, provenance, source-05
  preservation, syntax, links and whitespace checks passed. No jobs remain.
- Next action: inspect the fixed-nuclei overlays while toggling Bcat projection
  in notebook 03 before deciding on the cell-boundary fitting stage.

2026-12-11 initial Bcat boundary fitting (implemented): the user approved a
membrane-driven surface partition with shared polygon boundaries, confidence
assessment and existing-Voronoi fallback, and requested all intermediate plots.
Nucleus-to-patch assignment remains explicitly deferred because nuclei can be
laterally displaced from their corresponding surface patches.

- Replaced `notebooks/bcat/05_cell_boundary_fitting.ipynb` with the executed
  fitting workflow for A06_25, A06_31 and A06_61. Its former alignment-only
  contents and outputs are preserved in
  `exports/bcat_notebook_archive/2026-12-11_before_boundary_fitting.zip`;
  notebook 03 remains the nuclei/projection comparison. The guide now routes
  01 → 02 → 04 → 03 → 05.
- Added reusable numerics in `src/organograph/segmentation/bcat.py` and plotting
  in `src/organograph/plotting/bcat_segmentation.py`. Reuse notebook 04's exact
  fixed 3–5 µm normal means, continuous gain, local statistics and display limits.
  Physical units retain the earlier provisional calibration; source caches,
  nucleus projections and graph exports are unchanged.
- Stages: physical-scale graph smoothing and continuous normalized excess;
  pre-gain contrast/noise quality (prefer dim interiors to avoid classifying
  sharp membranes as noise); persistent-minimum seeds with geodesic spacing;
  seeded minimax watershed; conservative weak-boundary merges; connectivity-
  preserving shared-boundary refinement. The objective combines membrane-
  weighted dual perimeter, weak 5–7-neighbour preference and broad area bounds.
  All numerical intermediates, merge logs and refinement energies are retained.
- The polygon representation is an initial discrete approximation: shared paths
  through triangle centres and edge midpoints with shared triple junctions.
  Patch count is set by watershed/merging; refinement can change local neighbour
  contacts while preserving connected regions. It cannot introduce a missing
  cell or find a globally optimal network. Mesh-scale jaggedness remains visible.
- Confidence combines supported perimeter, pre-gain signal quality and longest
  unsupported run along a shared edge, with explicit missing-data, area and
  long-gap vetoes. Scores are heuristic; manual calibration and sensitivity-
  based confidence remain future work. Candidate table records evidence
  acceptance separately from actual use after fallback-interface checks.
- Fallback reuses `voronoi_on_mesh_dijkstra` on the original mesh and original
  assigned nucleus vertices. Original vertex owners are preserved exactly;
  subdivision midpoints select the smaller interpolated endpoint distance.
  A 3 µm transition band absorbs only reachable narrow residual strips and
  permits local boundary refinement. Ambiguous remaining slivers conservatively
  reject adjacent Bcat patches. Baseline ownership outside the transition is
  unchanged. Final IDs describe connected geometry, not nucleus assignment;
  source IDs and split/clipped fallback territories remain identifiable.
- The Plotly viewer exposes 12 stages for all three organs and preserves camera
  orientation. Pink/cyan distinguish supported versus inferred/weak boundaries;
  a separate provenance stage shows Bcat, Voronoi and transition regions. Optional
  duplicate final mesh figures are disabled to keep notebook size about 29 MB.
  Standalone HTML stage selectors need neither a running kernel nor network.
- Current candidates / Bcat patches used: 346/269, 866/508, 796/561 for 25/31/61.
  Surface coverage (Voronoi/Bcat/transition, percent): 11.1/64.4/24.5,
  19.4/38.8/41.8 and 14.1/50.4/35.5. These describe the initial conservative
  partition, not segmentation accuracy. Fitting and numerical export take about
  4.5/6.9/6.4 seconds; all seven notebook code cells run in about 28 seconds.
- Artifacts: `exports/bcat_boundary_fitting/`, with NPZ/JSON/CSV/HTML stems
  `day4p5_A06_25_e7472a2cbbd8`, `day4p5_A06_31_cf02958ad2e4`,
  `day4p5_A06_61_232ab41cf5b7`; manifest, summary, diagnostics, nine rendered
  previews and validation report. Exports include exact shared segments,
  junctions, curved-surface areas, positive-length adjacency, confidence,
  rejection reasons, source provenance and source/code hashes.
- Validation: eight synthetic/invariant tests in `tests/test_bcat_segmentation.py`
  pass, including membrane recovery, decreasing refinement energy, connected
  patches, area conservation, exact all-flat/all-missing fallback, rejection of
  amplified noise, missing-region fallback, nucleus-independent Bcat candidates
  and exact preservation of original Voronoi vertex owners. All three real
  partitions pass completeness/connectivity/area and unchanged-fallback checks.
  Notebook schema, saved widget state and execution pass without warnings.
  Standalone payloads and all live stage selections are checked for matching
  fields, masks and legends; the camera reset found during validation is fixed.
- Next action: inspect steps 5–9 for missed or extra cells, then compare steps
  8/11/12 to distinguish Bcat-fit errors from conservative fallback-interface
  decisions. Tune physical scales and thresholds before calibrating confidence
  or implementing nucleus-to-patch assignment. No biological accuracy claim is
  made from these initial fits.

2026-12-11 straight Bcat polygons and local topology changes (implemented): the
user requested the two proposed stages, explicitly prioritising Bcat fitting
without applying Voronoi fallback during this development phase.

- Notebook 05 is now "Bcat 5 — Straight cell polygons and missing-boundary
  recovery". Its previous executed hybrid workflow is preserved in
  `exports/bcat_notebook_archive/2026-12-11_before_straight_polygon_fitting.zip`.
  The active fitting dependency path is 01 → 02 → 04 → 05; notebook 03 remains
  optional nuclei-alignment inspection. Neither nuclei nor Voronoi data are
  loaded by notebook 05. The legacy hybrid implementation/exports are retained.
- Factored the existing membrane-only initializer into
  `segmentation.bcat.initialize_bcat_surface`; the legacy `fit_bcat_surface`
  remains compatible. Added `segmentation/bcat_polygons.py` and kept new plotting
  in `plotting/bcat_polygons.py`. Original means, local gain, mesh geometry and
  display limits are unchanged for all three organoids.
- Stage 1 extracts shared junctions and ordered polygon cycles, then optimises
  junction positions with connectivity fixed. Each edge has two endpoints and
  is straight in an injective local tangent chart. It is clipped into exact
  surface-triangle pieces using barycentric interpolation. These are local
  normal-section curves, not exact global geodesics. Whole-edge strip evidence,
  flank subtraction and saturated samples reduce sensitivity to uneven wall
  brightness. A tiny plotting-only normal offset avoids depth-buffer flicker;
  exported curve coordinates remain on the original mesh.
- Stage 2 evaluates explicit splits/merges. Splits insert two shared junctions
  and a dividing edge, updating neighbouring cycles. Merges remove weak edges
  and suppress resulting two-way junctions everywhere. Both current/proposed
  local explanations are refitted; accepted changes must improve the objective.
  Side counts are actual junction-to-junction counts. Split children must have
  5–7 sides and broad plausible initial projected areas; moves cannot push an
  already compliant neighbour outside 5–7. Added cells and unsupported edges
  carry costs, and surrounding signal/quality must support inference. Surface
  coverage and crossing checks veto invalid proposals. Search is local/bounded,
  with unresolved regions retained rather than replaced by fallback geometry.
- The 14-stage Plotly viewer exposes the original initialization (1–8), straight
  edges at initial junctions (9), junction-fitted straight edges (10), topology
  changes (11), actual side counts (12), added/removed edges (13) and unresolved
  polygons (14). The camera is retained across stages/organoids. The first code
  cell exposes both sets of fitting parameters. All proposals, including tested
  endpoint-edge choices, score improvements and rejection reasons, are exported.
- Current initial → final polygon counts: 346 → 364, 866 → 919, 796 → 830 for
  A06_25/31/61. Accepted splits/merges: 19/1, 55/2, 37/3. Fractions with 5–7
  sides improve from 89.3/85.6/90.8% to 97.3/95.6/97.8%. These are structural
  diagnostics, not biological accuracy. All final surface paths/geometry pass
  the implemented coverage and crossing checks. Remaining degree/support
  problems stay visible. Full notebook execution takes about 173 seconds;
  topology stages take about 16/54/37 seconds.
- Artifacts: `exports/bcat_polygon_fitting/`, with NPZ/JSON/CSV/HTML stems
  `day4p5_A06_25_01dd68f69411`, `day4p5_A06_31_6c0171a21cd9`,
  `day4p5_A06_61_d96391fde03c`, plus summary, diagnostics, previews and validation.
  Files preserve both fitting stages, exact curve pieces with source triangle
  IDs, shared junction coordinates, polygon cycles, adjacency, support, side
  counts, proposal logs, initialisation arrays and source/code hashes.
- Area semantics: exported `tangent_area_um2` is an approximate projected area
  used by the shape prior, not a measured curved cell area. The old label-mask
  areas are not substituted for the new polygons. Exact surface-region clipping
  and downstream biological area measurements remain deferred until the network
  fit is satisfactory, as do nucleus assignment and Voronoi fallback.
- Validation: 14 Bcat tests pass (eight preserved initializer/hybrid tests plus
  six new polygon tests). New tests verify fixed connectivity, shared endpoints,
  straightness in local charts while remaining on curved mesh triangles,
  recovery of a deliberately erased membrane between known synthetic hexagons,
  removal of an unsupported small-cell subdivision, and no inferred topology in
  a uniform region. All seven notebook code cells execute without warnings.
  Numerical notebook checks cover unchanged stage-1 cycles, exact on-surface
  curve pieces, true side counts and positive accepted-proposal improvements.
- Next action: inspect stages 8 → 10 → 11 on clear and imperfect regions,
  then examine 12–14 and the proposal logs. Tune endpoint search, side-count
  weight and inference evidence requirements from these comparisons. Confidence
  remains heuristic, and the higher 5–7 fraction alone does not validate the
  inferred cell identities or missing boundaries.
- Final inspection/validation: all 42 live stage selections retain camera,
  fields and legends; all 42 standalone HTML payloads reproduce their intended
  plots. Nine previews were rendered and representative final/changed-edge
  views inspected for all three organoids. Source-field hashes, code provenance,
  notebook schema and saved widget state pass. Detailed evidence is in
  `exports/bcat_polygon_fitting/validation.json`. No jobs remain running.

### Bcat local anomaly refinement — 2026-12-11

- Latest scope: add a third Bcat-only stage scrutinising locally longest edges,
  cells around 1.5–2× their neighbours' area, and elongated polygons. The user
  wants weak/missed junctions and short boundaries recovered; nucleus assignment
  and Voronoi fallback remain deferred. This is separate from joint crypt/villus
  representation work.
- Added `segmentation/bcat_anomaly.py`: local physical-length comparisons,
  neighbour-relative tangent areas, and filled-polygon moment aspect ratios.
  Flags initiate evidence-gated off-centre split and merge/resplit searches.
  Candidate sites search up to 2.4 µm beside existing edges, ranked by possible
  third membrane arms. Reconnection is tried before adding cells. Short dividers
  require an interior ridge above immediate flanks, observation/raw quality,
  and fitted junction evidence. Shape alone cannot authorise an edit.
- New hypotheses keep shared surface-straight curves, 5–7-sided children and
  previously compliant neighbours. Old/proposed local models are refit and
  compared with frozen local scale references. Base and shape contributions
  are logged separately; only positive combined improvements pass. Surface
  coverage, simple polygons and crossings are checked. Bounded shortlists and
  round/neighbourhood limits are exported, including deferred targets.
- Notebook 05 now exposes three stages and 20 Plotly views. New views 15–20:
  long edges, oversized/elongated cells, tested weak dividers, refined network,
  changed edges and remaining anomalies. `final_*` retains the earlier topology
  result; `refined_*` stores stage three. All intermediate numerical arrays,
  local ratios, screened candidates and decision reasons are exported under
  `exports/bcat_anomaly_refinement/`. Older exports are preserved. Snapshot:
  `exports/bcat_notebook_archive/2026-12-11_before_local_anomaly_refinement.zip`.
- Validation so far: all 22 Bcat tests pass. New tests include neighbour-relative
  outliers below the old absolute area threshold, aspect invariance to redundant
  corners, shared off-centre junctions, weakened membrane recovery, replacement
  of a wrong boundary without adding cells, no corrections in a uniform positive
  field, and recovery of a 1.73 µm divider with <0.4 µm endpoint error after its
  junction was flattened into a long edge. Earlier 14 tests remain unchanged.
- Active run: `/tmp/run_bcat_anomaly_notebook.py` executes notebook 05 using the
  SphericalHarmonics kernel. Next: finish all three organoids, inspect rendered
  anomaly/candidate/refined views, verify all live/HTML selections and numerical
  provenance, then record final metrics. Pilot data is only in `/tmp/anomaly_pilot`
  and used superseded search settings; it is not the final result.
- Full notebook execution completed in 608 s without cell errors. New review
  stages took 72.5/208.9/173.1 s for A06_25/31/61. Accepted corrections: 12/45/34,
  comprising splits 1/9/6 and reconnections 11/36/28. Polygon counts become
  365/928/836; 97.8/97.0/98.3% have 5–7 sides. All final geometry checks pass.
  Flags change 146→151, 398→391 and 290→287; oversized-cell flags fall 28→26,
  80→74 and 48→44. Some long-edge/aspect flags increase as neighbourhoods change;
  these are review cues, not biological error counts, and are not hidden.
- Final artifact stems under `exports/bcat_anomaly_refinement/`:
  `day4p5_A06_25_fcfedb0db84d`, `day4p5_A06_31_776509076e3f`,
  `day4p5_A06_61_c2f02b78e7cd`. Notebook saved with outputs and widget state.
  Next: finish viewer/provenance validation and inspect previews, then user
  inspection of stages 15–20. Full-data corrections remain unvalidated against
  biological ground truth; synthetic endpoint recovery does not establish that
  each real correction is right.
- Final validation completed: all 60 live widget selections retain camera,
  intended overlays and colorbars; all 60 standalone selector payloads reproduce
  their plots. Eighteen previews rendered; representative flags, candidates,
  changed edges and final networks inspected across all three organoids. All
  eight notebook code cells execute without warnings/errors. Saved widget state,
  source/code hashes, exact on-surface curves and prior-stage equality pass.
  The initial/straight/previous-final arrays are exactly unchanged from the
  previous exports. Evidence: `exports/bcat_anomaly_refinement/validation.json`.
  No jobs remain active. Next action is user inspection of stages 15–20 and the
  accepted/rejected proposal tables; remaining anomalies and biological accuracy
  require visual review before further fitting or cell/nucleus assignment.

### Bcat polygon/nucleus overlay — 2026-12-11

- Latest user direction: sideline the slow geometric anomaly-refinement stage;
  its remaining failures can involve two adjacent wrong boundaries. Move toward
  nucleus-to-patch assignment and nucleus-guided refinement later. **Current
  request is visualization only:** projected nuclei colored by projection distance
  on notebook 05's Bcat polygons. No assignment or new fitting implemented.
- `RUN_ANOMALY_REFINEMENT=False` is now the default. Optional stage code and
  earlier exports are retained. The viewer defaults to split/merge stage 11;
  stages 15–20 are only offered when the optional refinement has actually run.
  Skipping it also skips its diagnostics/exports and clears stale optional state.
- Reuse notebook 03's existing projection caches, verifying source Bcat identity,
  mesh vertices/faces, projection-code hashes, assigned-point coordinates and
  distances. Same original-mesh projection, exact mapping to the subdivided
  surface, cutoff and duplicate handling. Accepted nuclei: 349/1028/930;
  rejected: 0/14/25. Shared distance scale 0–20 µm. Nuclei are not fitted to Bcat.
- Extracted the existing vertex-point overlay into a shared plotting helper;
  notebook 03 retains its original renderer behavior. Notebook 05 adds the
  overlay on every stage, visibility and point-size controls, cell/vertex/distance
  hover labels, camera persistence and separate colorbars. Standalone HTMLs get
  matching controls. No geometry/projection implementation changed.
- Snapshot: `exports/bcat_notebook_archive/2026-12-11_before_polygon_nuclei_overlay.zip`.
  Current outputs will be under `exports/bcat_polygon_nuclei/`. Prior fitting
  and refinement artifacts are preserved. Active notebook execution uses
  `/tmp/run_bcat_anomaly_notebook.py` with refinement disabled; next action is
  validate live/HTML overlay ordering, distances, controls, saved output and
  optional-stage compatibility, then inspect representative renders.
- Default notebook run completed in 148.4 s, all nine code cells executed. The
  optional refinement was skipped. Current artifact stems under
  `exports/bcat_polygon_nuclei/`: `day4p5_A06_25_eeb314321f59`,
  `day4p5_A06_31_b805ec52a269`, `day4p5_A06_61_4489a39e2bf8`. Notebook outputs and
  widget state are saved. Overlay validation/rendering is running via
  `/tmp/validate_polygon_nuclei.py`; no numerical fitting/projection changes.
- Viewer checks caught and fixed a FigureWidget batching issue that cleared
  unchanged `customdata` while switching stages (lost hover IDs). Updates now
  set absent payloads explicitly and retain unchanged arrays. The saved notebook
  widget and HTMLs were refreshed from verified numerical caches with
  `/tmp/refresh_polygon_nuclei_viewer.py`, without repeating numerical fitting.
- Checked exact point coordinates, source-order IDs and distances (including a
  synthetic unsorted/duplicate/rejected-point case), the unchanged notebook-03
  renderer, all 42 default live selections and all 42 HTML stage payloads.
  Camera, nucleus size, visibility and hover identity persist across selections.
  All 18 optional anomaly-view overlays also pass using previous cached review
  results; no refinement recomputation needed. Six previews rendered and
  representative overlays/colorbars visually inspected for all three organoids.
- Final saved-output/provenance validation passed after refreshing the widget:
  all nine notebook code cells have outputs with no warnings/errors, widget
  state is saved, source and plotting hashes match, and every prior numerical
  fitting array and cached nucleus projection is unchanged. Detailed report:
  `exports/bcat_polygon_nuclei/validation.json`. No jobs remain active.
  Next action: user inspection of projected nuclei versus fitted patches;
  nucleus-to-patch assignment and nucleus-guided refinement remain future work.

### Independent nucleus-depth correction experiment — 2026-12-11

- Latest request: implement the proposed correction in a new notebook, showing
  original/corrected nuclei on the processed Bcat field **before any polygon
  fitting**. Keep polygon and nucleus fitting independent, and keep runtimes
  and checks lightweight. This runtime constraint applies to subsequent work.
- Added `notebooks/bcat/06_nucleus_depth_correction.ipynb`,
  `projection/nucleus_drift.py`, and `plotting/nucleus_drift.py`. No segmentation
  or polygon code/data is imported. Uses cached 0–20 µm normal profiles plus
  existing nucleus projections; no raw TIFF reads, gain recomputation, global
  registration or cell assignment. Original nucleus/projection arrays stay fixed.
- Local surface-chart images retain the actual mesh triangles. Start depth uses
  a 3 µm averaged normal. Track background-subtracted Bcat texture outward in
  ≤2 µm depth steps with normalized correlation, 0.5 µm translation sampling,
  ≤1 µm per-step motion and ≤2 µm total physical correction. Require a distinct
  correlation peak, positive improvement, forward/back consistency and stability
  under a smaller patch. Missing/weak signal, converging depth coordinates,
  ambiguous matches, uncertain starting directions and new near-collisions
  abstain; duplicate-resolution shifts are retained. Corrections are continuous
  points on original surface triangles, without vertex snapping.
- One Plotly viewer with Original / Corrected / Both + shifts, preserved camera
  and point size, original-position markers for moved points, and magenta surface
  paths. Color retains original projection distance (0–20 µm). No polygon lines.
  Per-nucleus reasons/match metrics exported; confidence is heuristic, not a
  guarantee of cell identity. This is a neighbourhood texture-translation model,
  not an estimate of each individual cell's full 3D shape or axis.
- Focused validation only: three tests in `tests/test_nucleus_drift.py` ran in
  0.031 s (translation sign, known depth transport/on-plane path with blank-field
  abstention, missing-observation rejection). A 100-nucleus A06_31 pilot took
  0.2 s. Final notebook took 6.25 s; full correction computations took
  0.89/1.67/1.52 s for A06_25/31/61 and accepted 8/44/24 corrections. Maximum
  applied shifts: 1.415/1.803/1.803 µm. Most remain unchanged, notably in shallow
  or strongly converging normal-coordinate regions. No broad test suite or
  exhaustive viewer matrix was run.
- Artifacts: `exports/bcat_nucleus_drift/manifest.json`, summary CSV, compact
  per-organoid correction NPZ/decision CSVs. Source identities and parameter/code
  signatures invalidate correction caches when needed. HTML export is off by
  default. Notebook is executed and saved. Next: one representative render and
  control smoke check, then user inspection of the limited proposed corrections.
- Completed the single A06_31 render and three-mode control smoke check: camera,
  point size, nucleus identities and corrected coordinates persist. Fixed the
  inherited standalone point-size menu so the optional view buttons are replaced
  correctly; refreshed the saved notebook using cached corrections. No polygon
  work or broad checks were run. Next action is user inspection of notebook 06's
  proposed shifts; improving the local transport model is deferred until that
  assessment. The notebook leaves most projections untouched by design.
- Final saved notebook cache-hit execution took 1.74 s, with outputs/widget state
  present. The refreshed preview is `exports/bcat_nucleus_drift/day4p5_A06_31_preview.png`.
  No jobs remain active.

### Relaxed nucleus-depth correction — 2026-12-11

- Latest user request: relax the correction restrictions, including the maximum
  shifted distance. Notebook 06 now exposes all thresholds in its first code cell.
  Total correction cap is 5 µm (was 2), per-layer translation cap 2 µm (was 1),
  minimum correction 0.25 µm. Translation sampling remains 0.5 µm.
- Removed the blanket exclusion below 6 µm. Track toward the 4 µm target from
  either side, except within 0.5 µm; clip depth bands to cached observations,
  without extrapolating. Duplicate-resolved starting positions may now move.
- Replace whole-neighbourhood geometry vetoes with individual pixel masks for
  triangles whose depth Jacobian is ≤0.05. Require 60% valid overlap in the actual
  matching patch; incomplete expanded search margins no longer reject a nucleus.
  Normal alignment threshold is 0.6. Invalid surface charts still abstain.
- Relaxed correlation/peak-margin/relative-texture thresholds to 0.4/0.002/0.015,
  return-path tolerance to 1.5 µm, patch-size sensitivity to 2 µm, tangent residual
  to 5 µm, and collision radius to 0.4 µm. Reduced displacement penalty to 0.003;
  disabled the separate positive-improvement gate. These are permissive proposals
  for visual inspection, not established biological corrections.
- Three focused tests pass in 0.12 s, including shallow/inward transport, known
  displacement beyond the old 2 µm cap, duplicate-resolved starts, partial geometry
  masking and blank/missing-signal abstention. A 100-nucleus pilot took 1.26 s.
  One fresh all-three notebook execution took 29.86 s; numerical runs took
  5.81/11.60/9.60 s for A06_25/31/61. Accepted corrections: 256/654/480, up from
  8/44/24. Median shifts 1.12/1.12/1.00 µm; maxima 4.72/4.96/4.96 µm.
- Updated notebook saved with outputs/widget state. Current correction stems in
  `exports/bcat_nucleus_drift/`: `day4p5_A06_25_14e109851dc9`,
  `day4p5_A06_31_59989ab08539`, `day4p5_A06_61_ae1aa3d4311f`; manifest and summary
  identify this run. Earlier caches remain available. No raw TIFF reads or polygon
  fitting; original nuclei/projections and processed Bcat background remain fixed.
- Of 2307 projected nuclei, 1390 move; most remaining cases have negligible drift
  (515) or lie near the target depth (251). Only two are rejected by the initial
  local geometry-coverage check. Next action: inspect relaxed shifts in notebook
  06, especially their direction and the larger displacements, before cell fitting.

### Nucleus-to-patch assignment and local refinement — 2026-12-14

- Resumed the interrupted implementation. Notebook 06's requested correction
  update had completed, but notebook 07 had only saved A06_25's numerical cache;
  its remaining computations, saved plots and documentation were unfinished.
- User-approved settings: correct nuclei toward **2–4 µm** while retaining the
  displayed/fitted **3–5 µm** Bcat band. Preserve the user's other notebook 06
  choices: 1 µm depth steps, 1 µm translation per step, 10 µm total correction.
  Notebook 06 is executed with saved widget state; 260/595/356 nuclei corrected
  for A06_25/31/61 in 40.85 s including setup.
- Added `notebooks/bcat/07_nucleus_patch_assignment.ipynb`, reusable matching in
  `src/organograph/segmentation/nucleus_assignment.py`, and plots in
  `src/organograph/plotting/nucleus_assignment.py`. Reuse notebook 05's final
  straight polygons and notebook 06's corrections; no raw TIFF reads, global
  fitting, slow anomaly-refinement run, or Voronoi fallback.
- Membership follows actual fitted surface curves with a same-sheet lift check.
  Safe cells have one ordinary nucleus clearly inside, valid 5–7-sided geometry
  and supported/observed edges. Lock their assignment and boundary geometry.
  Splits can insert junctions along unchanged shared curves, preserving compliant
  neighbor side counts. Original, corrected and matched positions remain separate.
- Very deep defaults to ≥1.75× median depth of six surface-nearest projected
  neighbors (30 µm search, at least three neighbors; ratio adjustable through the
  requested 1.5–2 range). Prioritize ordinary nuclei, then the closest-to-center
  candidate within 3 µm of the shallowest. Prefer original-position returns;
  remaining candidates can enter immediately neighboring empty patches along a
  surface path ≤3 µm. Solve competing candidates together. Deep candidates are
  considered last and do not trigger splits alone.
- Remaining conflicts propose straight dividers or movement of unlocked shared
  boundaries. Require locally supported ridges, valid surface geometry, plausible
  child areas, 5–7 sides and improved combined assignment/Bcat/shape score. Search
  is bounded to eight screened split proposals per target, two rounds and 30
  accepted changes per organoid. A06_61 reaches the 30-change cap; this run does
  not claim to exhaust possible refinements or establish biological identity.
- Final results for A06_25/31/61: assigned 323/863/815; unassigned 26/179/140;
  empty patches 47/81/45; accepted splits 6/25/30. None of the shared-boundary
  adjustment proposals passed all gates. Unassigned counts include 0/14/25
  nuclei rejected by the original surface-projection cutoff. Initial safe locks:
  172/333/404; very-deep flags: 28/114/75.
- Fixed two completion issues: CSV cache loading now preserves source IDs and
  restores missing numeric coordinates as NaN rather than text; undefined hover
  values serialize as JSON null. The final notebook execution completed without
  errors or serialization warnings in 38.51 s (numerical/cache-save stages
  6.55/14.81/12.62 s). All five focused tests passed in 1.05 s: priority, competing
  routes, original-position restoration, fixed boundaries, membrane-guided versus
  flat-field splits, and missing-coordinate/source-ID cache round trips.
- Six Plotly stages expose containment, safe locks, ordinary assignments, final
  refinement, unresolved cases and changed boundaries. Controls retain camera,
  point size, assignment/depth colors, opacity and pre-reassignment positions.
  Cached A06_31 viewer smoke check passed; one rendered preview inspected. No
  broad fitting suite or exhaustive render matrix was run.
- Current artifact stems under `exports/bcat_nucleus_assignment/`:
  `day4p5_A06_25_e268cb2e3726`, `day4p5_A06_31_7aa7acffe977`,
  `day4p5_A06_61_2da04ec77240`. Manifest, summary, full nucleus/patch/decision CSVs,
  stage NPZs, `assignment_summary.png`, `day4p5_A06_31_assignment_preview.png`,
  and `viewer_validation.json` are saved. Notebook 07 has all five code cells
  executed and widget state saved. README now documents seven notebooks and the
  current correction/assignment settings. No jobs remain active.
- Next action: user inspection of notebook 07's assignments, splits and unresolved
  cases before choosing further refinement or handling of unmatched nuclei and
  empty patches. Original caches remain available.

### VS Code WebGL rendering failure — 2026-12-14

- User reports that the interactive mesh stopped displaying after a VS Code
  update, with “WebGL is not supported by your browser”. Read-only `code --status`
  reports Code 1.150.0, `webgl: disabled_off`, `opengl: disabled_off` and software
  compositing. No GPU-disabling launch flag or explicit hardware-acceleration
  override was found. No editor restart, graphics settings change, cache removal
  or dependency installation was performed; the exact graphics failure remains
  unconfirmed.
- Added `plotting.nucleus_assignment.write_assignment_html`, following the
  existing standalone Plotly export pattern. A single reusable WebGL scene has
  six stage selections, assignment/depth colors, point size, opacity and original
  pre-reassignment markers. Plotly and all data are embedded for offline use;
  no Jupyter widget/frontend is needed, but the external browser needs WebGL.
- Exported all three saved results in 4.66 s without recomputing correction,
  matching or fitting: `exports/bcat_nucleus_assignment/browser_viewers.html`
  links `day4p5_A06_{25,31,61}_assignments.html` (22.8/31.7/30.6 MB). The existing
  A06_31 PNG remains the non-WebGL fallback. Notebook 07 and README link the
  viewers; its optional HTML export now includes all stages. Numerical outputs,
  saved widget state and matching provenance are preserved.
- Representative exported browser script passes Node syntax validation using
  VS Code's embedded Node runtime. No automated test in the user's external
  browser was available. Next: open the index externally and fully restart
  VS Code after saving work; if graphics remain disabled, investigate its GPU
  cache/driver using the documented VS Code troubleshooting path. No jobs remain
  active.

### VS Code WebGL workaround verified on the workstation — 2026-12-14

- The user wants the interactive notebook in VS Code. The post-restart log
  showed an ANGLE initialization pbuffer failure followed by GPU process exit.
  Host X11 OpenGL and EGL worked on the RTX 5090. The cache reset was insufficient.
- Tested alternate backends in isolated VS Code 1.150.0 windows with a temporary
  local webview. Vulkan did not render WebGL reliably. Launching with
  `--use-angle=gl-egl` created WebGL and WebGL2 contexts on the integrated AMD
  GPU. VS Code reported `webgl: enabled_readback`. Both a small test mesh and
  notebook 07's full cached A06_31 Plotly figure rendered after camera rotation.
  The full test used 71,998 mesh vertices and 19 traces. The render is saved at
  `exports/bcat_nucleus_assignment/day4p5_A06_31_vscode_egl.png`.
- Added a separate personal application entry at
  `~/.local/share/applications/code-webgl.desktop` named Visual Studio Code
  (WebGL). Verified GNOME discovers it and invokes `/snap/bin/code --use-angle=gl-egl %F`.
  The standard launcher and VS Code settings are unchanged. Updated the Bcat guide.
- The main notebook had unsaved changes, so the existing session remains open.
  The user needs to save, fully quit VS Code and start the WebGL launcher, then
  run notebook 07 from its saved assignment cache. The test covered the Plotly
  figure in a VS Code webview. The live Jupyter widget in the user's regular
  profile still needs confirmation. No fitting or correction was rerun.

### Paired Bcat nucleus assignments and shape review — 2026-12-14

- The user can inspect notebook 07 in VS Code. Updated and executed
  `notebooks/bcat/07_nucleus_patch_assignment.ipynb` with independent corrected
  and raw runs on the same notebook 05 fits. The corrected input retains
  notebook 06's 2–4 µm target. Raw matching uses the original projected
  vertices and no corrected routes. Deep extras in occupied patches are
  retained for inspection and excluded from neighbor reassignment.
- Reuse the saved surface curves at unchanged endpoints and subdivide them
  directly for new junctions. The extra review considers large or elongated
  patches with multiple ordinary nuclei and extreme empty fragments. It
  requires local Bcat evidence for dividers, weak observed separating edges
  for merges, improved shape, preserved assignments and protected boundaries.
  No global fit, slow anomaly search or Voronoi fallback was run.
- Both inputs had 341 empty patches before assignment. Corrected/raw results
  had 1,988/1,979 assigned nuclei, 151/163 unmatched projected nuclei,
  168/165 ignored deep extras, 39/39 rejected projections and 193/202 empty
  patches. Each run accepted nine extra splits and two merges. Both merged
  A06_31 fragments 791 and 915. The prior 173 empty patches rose to 193 in
  the corrected run after setting aside 22 previously matched deep extras
  and merging two fragments. Counts favor raw on A06_25 and corrected on
  A06_31 and marginally A06_61. Biological accuracy remains unverified.
- Current outputs in `exports/bcat_nucleus_refinement/` include `manifest.json`,
  `summary.csv`, `shape_edits.csv`, `assignment_summary.png`, and six sets of
  CSV and NPZ outputs. Prior exports under `exports/bcat_nucleus_assignment/`
  remain intact. Total numerical runtime was about 55 s. Cached notebook
  execution and validation took under 5 s in SphericalHarmonics.
- All 21 focused assignment, polygon and anomaly tests passed. Checked all 42
  widget selections in Python, camera preservation, marker counts, depth and
  ignored-extra controls, unique matches, valid final edges and the exact
  saved paths of unchanged edges. New junctions preserved the locked curves
  within 1e-7 µm. No runs remain active. Next inspect stage 7's added and
  removed dividers against Bcat and stage 5's remaining unresolved cases
  before choosing projection defaults or further changing geometry.

### Isolated pre-refinement nucleus reassignment experiment — 2026-12-14

- Created and ran `notebooks/bcat/08_nucleus_assignment_cascades.ipynb` in
  SphericalHarmonics. It reads the saved step 4 ordinary assignments from 07
  and fixed polygons from 05. No changes were made to 07, its caches or the
  global fitting pipeline for this experiment.
- For each vacant patch, search one or two shared edges for ordinary surplus
  nuclei. Keep the source incumbent, respect locks and move no deep nuclei.
  In two-edge routes, shift one unlocked middle resident to the vacancy and
  put the surplus nucleus in the middle patch. The default 3 µm limit is per
  nucleus along the surface. Deep-only destinations are opt-in. The compatible
  set maximizes filled vacancies then minimizes squared travel. The viewer can
  preview one route, competing alternatives, distance limits and the full set.
- With the defaults, corrected projections propose filling 1/15/7 vacancies on
  A06_25/31/61, raw projections 1/13/4. All are two-edge routes. Vacancies
  before boundary edits fall from 244 to 221 corrected and 256 to 238 raw in
  the preview. Each newly filled vacancy involves changing one previously
  retained resident. Results are provisional and have no downstream effect.
- Outputs under `exports/bcat_nucleus_cascades/` include `summary.csv`,
  `vacancies.csv`, `proposals.csv`, `proposed_moves.csv`, `sensitivity.csv`,
  `settings.json` and an A06_31 overlay preview. Numerical and widget modules
  are in the respective segmentation and plotting packages as
  `nucleus_cascades.py`. Notebook execution took 7.47 s. All 15 focused
  nucleus tests passed, including five cascade tests. Checked 41 route views,
  84 parameter combinations, unique assignments, destination containment and
  protection of earlier locks. Inspected two headless Plotly renders.
- No active jobs. Next visually review changes to the middle assignments in
  notebook 08 before deciding whether to integrate this step into notebook 07.

### Five-micrometer nucleus reassignment limit — 2026-12-14

- Updated both direct neighbor entries and individual cascade moves to 5 µm.
  The depth tie remains 3 µm. In notebook 07 the initial matching now
  considers all ordinary occupants of a crowded patch together and reserves
  one resident for the source. It uses depth and centrality as preferences.
  Locks and deep-nucleus handling remain in place. Notebook 08 remains an
  isolated preview on the updated step 4 snapshots.
- Re-executed notebooks 07 and 08 in SphericalHarmonics (57.1 and 7.2 s).
  Updated outputs live under `exports/bcat_nucleus_refinement/` and
  `exports/bcat_nucleus_cascades/`. The prior manifests or settings and
  summary tables are in their respective `previous_3um/` subfolders.
  Existing signature-keyed numerical caches remain available.
- Final unresolved counts for corrected/raw runs changed from 151/163 to
  109/114 with both changes. A06_31 corrected nucleus 5963 now enters 249
  at 0.267 µm and 6003 stays in 330. With the new direct assignments held
  fixed, the cascade sensitivity table gives 13/10 proposals at 3 µm and
  21/21 at 5 µm. These counts precede boundary edits and cannot be added
  to the final totals.
- All 17 focused nucleus tests passed, including keeper replacement and
  per-step travel limits. Checked 42 individual previews, 84 parameter
  combinations and the saved slider value. No active runs. Next inspect
  the longer shifts in notebook 08 before integrating any cascades.

### Comparing adaptive Bcat projections — 2026-12-14

- Implemented and ran `notebooks/bcat/09_adaptive_bcat_projection.ipynb` on
  A06_25, A06_31 and A06_61. The fixed reference exactly matches notebook 04.
  Two adaptive methods score 11 overlapping 2 µm bands along the cached
  normals, using local contrast alone or adding ridge strength and persistence.
  The depth search precedes gain. It rejects locally folded triangles and
  incomplete bands, smooths starts on the mesh and flags fixed-band fallback.
  Nuclei, polygons and the downstream defaults remain unchanged.
- `exports/bcat_adaptive_projection/` contains the manifest, numerical caches,
  `summary.csv`, `starting_depths.png` and an `A06_31_high_z.png` preview.
  First calculations took 33–38 s per organoid. The cached notebook executed
  in 2.35 s in SphericalHarmonics. All 31 focused projection and contrast
  tests passed. Checked Plotly controls and vertex callbacks programmatically,
  and inspected the rendered comparison, profile and depth distributions.
- Mean local relative contrast rose by 0.49–1.15 percentage points across
  all six adaptive comparisons. The weak high-z region of A06_31 persists.
  These contrast measures alone cannot validate cell boundaries. No active
  runs. Next review the paired fields and fallback regions before deciding
  which input to use for a new polygon fit.

### Tracking tilted Bcat membranes — 2026-12-14

- Implemented and ran `notebooks/bcat/10_membrane_tracking.ipynb` on all
  three organoids. Four 0.5 µm layers span the original 3–5 µm interval.
  Patch tracking on the original TIFF follows local motion through depth
  and places the aligned mean at the shallow layer. Reverse checks, texture,
  correlation, labels and fold detection gate the tracks. Incomplete paths
  retain the ordinary mean. The straight baseline reproduces notebook 04.
- `exports/bcat_membrane_tracking/` contains a manifest, per-organoid NPZ
  files with positions, inward unit vectors, validity, estimated wall normals,
  intensity fields and quality checks, plus `summary.csv`, section images
  and `A06_31_comparison.png`. No changes to nuclei or polygon fitting.
- Complete tracks cover 83.1%, 84.9% and 89.9% of observed area on A06_25,
  A06_31 and A06_61. Median net lateral shifts are 0.60, 0.50 and 0.39 µm.
  Raw relative contrast rose by 0.37–0.93 percentage points. These estimates
  describe the shallow layers only. Motion along a uniform line is uncertain.
- All 38 tracking, adaptive, volume and contrast tests passed. Verified
  synthetic tilts in both directions, label gaps, folds and stationary lines.
  Checked both linked viewers programmatically and inspected rendered
  sections and meshes. Processing took about 34 s per organoid in parallel.
  Re-executed notebook 10 from cache in 2.34 s. No active runs. Next inspect
  the tracked projections against the shallow reference before considering
  extending the measured trajectories toward deeper nuclei.

### Tracking in the ridge-guided band — 2026-12-14

- Updated and ran `notebooks/bcat/10_membrane_tracking.ipynb`. The two
  default panels share the exact continuous starts from notebook 09.
  Four 0.5 µm slabs preserve the original integration weights at fractional
  starts. Optical flow follows depth selection. Failed tracking retains the
  selected ridge mean. Ridge fallback vertices retain the 3–5 µm mean.
- `exports/bcat_ridge_tracking/` contains the manifest, per-vertex depths,
  directions and diagnostic arrays, summary, TIFF sections and A06_31
  comparison. In A06_25, A06_31 and A06_61 order, complete tracks cover
  81.4%, 79.1% and 86.1% of measured area. Local contrast increased by
  0.91, 0.54 and 0.25 percentage points over the straight ridge result.
- 41 focused tests passed. Checked all four method choices and linked
  inspection, validated saved trajectories and fallbacks, and verified
  identical fixed numerical results against the previous caches. The
  notebook ran in 3.18 s from cache. No active runs. Next review the
  paired ridge results before changing the fitting or nucleus workflow.

### Comparing and tuning tracked Bcat projections — 2026-12-14

- Implemented `scripts/run_bcat_projection_study.py` and ran
  `notebooks/bcat/11_projection_optimization.ipynb` in SphericalHarmonics.
  Evaluated 57 settings and five controls on each organoid. The new
  comparisons compose adjacent-layer motion before depth scoring, smooth
  compatible velocities along putative walls, retain contiguous supported
  prefixes and search 1, 2 and 4 µm integration widths. Starts are selected
  on the 0.5 µm candidate grid after smoothing. The depth-first control
  separates this sampling change from the effect of scoring tracked bands.
- `exports/bcat_projection_study/` holds all 186 fields, 21 direction files,
  `manifest.json`, `metrics.csv`, `leaderboard.csv`, `held_out_changes.csv`,
  `method_means.csv`, `changes.png` and a paired A06_31 render. The large
  motion, trajectory and scoring caches are losslessly compressed and
  optional for viewing. No changes to the polygon or nucleus pipeline.
- The highest average rank used a 4.8 µm patch, 0.5 µm layers, coherence
  weight 1, partial tracks, adaptive thickness, 8 µm scoring neighborhoods
  and 3 µm smoothing. Contrast and continuity rose by 0.73 and 0.80
  percentage points over notebook 10 on average. Peak width hardly changed.
  With each organoid excluded from parameter selection, mean contrast rose
  by 0.85 points, but continuity fell by 0.66 points on A06_31.
  These are exploratory fluorescence metrics without labeled boundaries.
- All 48 focused tests passed. Validated every saved map and primary path,
  exercised linked controls for all three organoids, inspected rendered
  meshes, overlays and change plot, and checked the executed notebook
  (1.89 s from cache). No active runs. Next inspect gaps on A06_31 and
  compare the best pooled projection to 09 and 10 before changing fit inputs.

### Comparing membrane-guided nucleus projections — 2026-12-14

- Implemented `scripts/run_bcat_nucleus_motion.py` and executed
  `notebooks/bcat/12_membrane_nucleus_projection.ipynb` in SphericalHarmonics.
  Compared the original and 06 texture controls with translation and affine
  fits to transverse membrane motion from 11's pooled model. Shallow fits
  extend the selected track tilt. Layered fits follow measured half-micron
  intervals between 1.25 and 9.75 µm. All four target the local first layer
  center. The 05 polygons enter only after projection, with no reassignment.
- `exports/bcat_nucleus_motion/` contains the manifest, observation caches,
  per-nucleus CSVs, `comparison.csv`, `changes.png` and `A06_31_comparison.png`.
  All methods used the same 2,307 projected nuclei. Another 39 rows lack
  starting vertices. Both layered fits give 1,376 single-nucleus patches
  against 1,351 originally, across 2,113 fixed polygons. Layered translation
  changed that count by 0, +11 and +14 in A06_25, A06_31 and A06_61.
  Layered affine changed it by −2, +12 and +15. These counts are proxies.
- 37 focused tests passed, including depth reversal, confidence attenuation,
  missing support, parallel walls, depth clipping and signed shifts. Checked
  the saved tables, linked controls across all three organoids, marker clicks,
  rendered meshes, polygon overlay and change plot. The notebook ran in
  1.94 s from cache. No active runs. Next inspect different-patch cases
  across both layered fits before changing the assignment pipeline.

### Following Bcat cell interiors during nucleus projection — 2026-12-14

- Implemented `scripts/run_bcat_nucleus_paths.py` and ran
  `notebooks/bcat/13_nucleus_path_refinement.ipynb` in SphericalHarmonics.
  Five cumulative stages extend the affine flow to 15 µm, track interior
  centers from opposing radial peaks, trace nearby walls to nuclear depth,
  compare 3D paths and apply a bounded interior preference. Polygon fitting
  and assignment are unchanged. Stage 1 uses the saved 12 endpoint for
  nuclei up to 9.75 µm deep. Stages 2–5 had usable sections for 1,919 of
  2,307 projected nuclei. Another 39 source rows lack a starting vertex.
- `exports/bcat_nucleus_paths/` holds the manifest, deep motion and trajectory
  archives, per-nucleus CSVs, `comparison.csv`, `pooled.csv`, `close_pairs.csv`,
  `changes.png` and A06_31 mesh and section previews. Bright overlaps changed
  from 524 in notebook 12 to 526, 430, 344, 244 and 204. Points within
  0.5 µm of a fixed 05 boundary decreased from 481 to 272. Single-nucleus
  patches rose from 1,376 to 1,391 but fell by three on A06_25. Pairs
  within 3 µm rose from 103 to 113. Bright overlap is partly optimized
  directly and does not verify cell identity.
- All 57 focused tests passed. Checked all rows, displacement limits,
  baseline reproduction, linked controls and selection on all organoids,
  and rendered the surfaces and section views. Notebook runtime was
  2.43 s from cache. No active runs. Next review the five final pairs
  within 1 µm and compare stages 4 and 5 before changing assignments.

### Joint Bcat boundary fitting and nucleus assignments — 2026-12-14

- Implemented stages 14–17 in `notebooks/bcat/14_17_joint_cell_fitting.ipynb`.
  Run all cells in SphericalHarmonics to restore linked mesh and local
  comparisons. The input field comes from 11 and the independent endpoints
  and paths from 13. Notebook 05 and the production graph pipeline keep their
  original defaults. No Voronoi filling or lineage exclusion in this experiment.
- Stage 14 adds a light perimeter-to-square-root-area penalty during mesh
  refinement and uses a 0.45 geometry weight on straight polygons. A paired
  control holds the mesh initialization fixed. Adding the polygon term
  decreased the 90th percentile of q on A06_25/31/61 from 4.400/4.608/4.329
  to 4.362/4.463/4.265 with up to 0.39 percentage points lower initial
  membrane support. The areas in the shape prior are tangent approximations.
- Stage 15 uses sparse partial matching with trajectory and depth costs.
  A 1.75× local depth ratio triggers a review flag. All 2,346 rows retain
  their source index and cell ID, including 39 with no projection and 217
  flagged for review. Stage 16 raises the geometry weight to 1.25, keeps
  397 protected identities and boundaries fixed, and alternates junction
  descent and matching. Stage 17 refits competing local topologies and
  rematches globally. All three organoids still changed at pass three, so the
  limit was increased to eight. Passes 5/8/7 accepted no further edits.
- Across all specimens the number matched rose from 1,880 to 1,885 to
  1,910. The final fit has 2,051 polygons, 141 vacancies, 194 unflagged
  projected nuclei unmatched and 14 provisional matches with depth flags.
  There were 96 accepted proposals out of 3,497 considered, including
  31 neighbor exchanges, 31 merges, 27 splits and 7 merge/resplits.
  All five pairs under 1 µm have at least one depth flag. These consistency
  measures are not cell identity validation.
- `scripts/run_bcat_joint_fit.py` and `scripts/check_bcat_joint_fit.py` build
  and check the cached data. `exports/bcat_joint_fit/manifest.json` maps each
  organoid to the per-stage nuclei, patches, adjacency, curves, histories
  and proposals. `pooled.csv`, `comparison.csv`, `stages.png`, `review_depth.csv`,
  `accepted_edits.csv`, `close_pairs.csv`, `vacant_patches.csv`,
  `unmatched_unflagged.csv` and `no_projection.csv` support review.
- Checked source identities against the original feature CSV and its hash,
  geometric consistency, containment and energy accounting at all stages.
  173 targeted tests and 6 subtests passed in organoid-gnn. The optional
  xatlas test skipped there passed separately in SphericalHarmonics.
  A synthetic missing-wall test restored both matches and rejected a split
  with no ridge and only one ordinary-depth seed.
- Repeating assignment and optimization with the cached inputs reproduced
  all 60 per-organoid CSVs byte for byte and all 12 sets of boundary
  coordinates, cycles and segments exactly. The final notebook executed
  in 2.82 s from cache. Checked linked cameras, marker selection, case
  browsing, color and edge controls on all three organoids. Rendered the
  A06_31 comparison and close-ups. No active runs. Next inspect the 14
  provisional depth matches, weak dividers and 21 vacancies that contain
  an unassigned projected nucleus before deciding on a monolayer policy.

### Recovering missing walls before assignment — 2026-12-15

- Added 14b in `notebooks/bcat/14_17_joint_cell_fitting.ipynb` and
  `src/organograph/segmentation/joint_splits.py`. Use the original notebook 13
  endpoints as fixed landmarks before assignments or locks. Consider large
  6–10 sided parents even when the degree and shape index look acceptable.
  Test paired dividers on a shared side first, then isolated splits. Keep
  previous junctions fixed, require distinct unflagged interiors, and check
  local signal, shape, areas, shared edges and neighboring memberships.
- The notebook opens at A06_61 nucleus 13610. The two original heptagons
  542 and 602 became four hexagons (542, 804, 602, 805), each with one
  assigned nucleus and zero displacement through 17. See
  `exports/bcat_joint_fit/A06_61_13610_splits.png`, `early_splits.csv`,
  `early_comparison.csv` and `14b_proposals.csv` in the run directories
  mapped by the manifest. The earlier fit remains cached.
- Reran all three organoids. All 1/3/6 new walls survived through 17.
  Matches changed from 1,910 to 1,919, patches with multiple unflagged
  nuclei from 160 to 152 and vacancies from 141 to 143. This run's
  `early_split_assignment_changes.csv` lists the 11 gained and two lost
  matches relative to the Dec 14 fit. A06_31 still accepted one topology
  change at the eight-pass limit. A06_25 and A06_61 stopped with no edits.
- Ran 175 tests and six subtests in organoid-gnn, plus the skipped optional
  xatlas test in SphericalHarmonics. Synthetic paired and single erased walls
  were recovered with fixed anchors. Flagging the extra nuclei prevented
  those splits. Validated all checkpoints, viewer controls and the executed
  notebook (3.75 s from cache). No active runs. Next inspect A06_31 patch
  58, which had very weak divider support, and A06_61 nuclei 13793 and
  13857, which lost matches after the later optimization.

### Whole-organoid stage 17 viewer — 2026-12-15

- Added the final-assignment Plotly viewer above the paired viewer in
  `notebooks/bcat/14_17_joint_cell_fitting.ipynb`. The current stage 17
  assignments and geometry remain unchanged. The shared scale uses the
  original 0–20 µm projection distance. Large markers denote unassigned
  nuclei. Cyan and pink indicate multiple projections and no assignment,
  respectively. The 81 edges shared by these categories alternate colors.
- Executed and validated the notebook in SphericalHarmonics in 3.91 s from
  cache. Checked marker data, highlighted IDs, total border lengths, camera
  reset and controls on all three organoids. All 18 joint-fit tests passed.
  Preview in `exports/bcat_joint_fit/A06_61_final_assignments.png`. No
  active runs. Use the first viewer to review vacancies and crowded patches.
- Restored the processed Viridis field by default in the whole-organoid
  viewer. **Bcat only** hides the overlays and shows the intensity scale.
  Checked the data, limits and toggle on all three organoids against the
  paired viewer and reran the notebook from cache in 3.89 s. Compare
  `exports/bcat_joint_fit/A06_61_final_bcat.png` with the assignment view.
- Simplified the final viewer using the same mesh renderer and plotting
  module reload pattern as notebook 07. The new **Defects** default shows
  only crowded (red) and vacant (amber) boundaries, unassigned nuclei and
  their partners. **All assignments** and **Bcat only** retain the camera.
  Tested all modes on all three organoids, ran the 18 joint-fit tests,
  rendered the three A06_61 previews, and executed the notebook in 4.15 s.
  Confirmed the saved first widget contains the visible 71,998-value Bcat
  trace. Rerun the first two code cells in VS Code to refresh the live widget.
- 2026-12-15 · Bcat stage 18 revisits residual crowding with fixed stage 17
  endpoints. It uses local singleton areas, a soft side-count penalty and
  straight shared walls, then rechecks crowded children. A depth flag alone
  no longer vetoes a split. Very long flagged projections require a clear
  ridge. Every original record, flag and previous match is retained.
  Run `scripts/run_bcat_crowding.py` or the updated
  `notebooks/bcat/14_17_joint_cell_fitting.ipynb`. The output paths are in
  `exports/bcat_joint_fit/18_manifest.json`. The notebook resolves
  `notebooks/bcat/reviewed_splits.json` after fitting, with results in
  `18_split_review.csv` and `18_reviewed_splits.pdf` in the same export area.
  All 61 distinct reviewed parents split, including all 43 double occupancies.
  48 now have one nucleus per child, 13 retain a crowded child. The remaining
  unassigned listed IDs are A06_31 5926 and 6473 and A06_61 13107 and 13784.
  64 additional parents split. Unflagged crowding fell from 152 to 66,
  shape alerts rose from 442 to 533 and 28 new matches carry depth flags.
  Completed 102 tests and 6 subtests, reloaded all three networks and verified
  curves and containment, exercised both widgets, executed the notebook from
  cache in 5.17 s and verified the 63-page PDF. No active runs. Next review
  the weak dividers, additional splits and residual crowding against Bcat.
  These tuning examples do not independently establish segmentation accuracy.
- 2026-12-15 · Bcat stages 19–20. Fit the six human-confirmed pairs in
  `notebooks/bcat/confirmed_splits.csv` at fixed positions after automatic
  refinement. All six ended with one resident per child. Then filled 24
  adjacent empty polygons (8/11/5 for A06_25/31/61) within 5 µm. Unflagged
  candidates have first priority. All 18 flagged moves remain provisional.
  Compared with stage 18, crowding fell from 210 to 182 and vacancies from
  143 to 119. One additional shape alert. Stage 20 leaves all walls fixed.
  Run `scripts/run_bcat_review.py` or the updated joint notebook. The
  `exports/bcat_joint_fit/20_manifest.json` records each `review_folder`.
  See `19_reviewed_splits.csv`, `20_vacancy_moves.csv` and `20_review.pdf`
  in the same exports directory. Ran 105 tests and 6 subtests, tested the
  controls for all three organoids, ran the notebook from cache in 5.38 s
  and verified every final pair, move and PDF label. No active runs.
  Next inspect the provisional moves, especially A06_31 6700 and 6734
  with less than 0.5 µm clearance, and the dim divider at A06_31 6355.
- 2026-12-15 · Supersedes the previous Bcat stage 19 procedure. No
  reviewed IDs or pairs enter the fit. Stage 19 checks elongated pairs
  automatically using local area, aspect, separation, child geometry and
  Bcat evidence. Both example lists are now in
  `notebooks/bcat/reviewed_splits.json` for post-fit review only. Stages
  18–19 split all 67 distinct reviewed parents among 69 examples. 54 have
  singleton children and 13 retain a crowded child. Stage 19 added 18
  dividers, including the six recent cases. Stage 20 filled 23 vacancies
  (17 flagged). See `exports/bcat_joint_fit/20_manifest.json`,
  `19_split_review.csv`, `19_elongated_splits.csv`, `19_reviewed_splits.pdf`
  and `20_review.pdf`. Checked the 69 and 41 pages, exercised the new
  comparison filters and executed the joint notebook in 5.96 s from cache.
  These tuning examples do not independently measure generalization.
- 2026-12-15 · Optional apical inspection only. Ran
  `scripts/run_bcat_apical.py` and executed
  `notebooks/bcat/21_apical_mesh_and_projection.ipynb` in 4.35 s from
  cache. See `exports/bcat_apical/manifest.json` and `summary.csv` for
  meshes, original nuclei and closest surface points, Bcat profiles,
  sections and previews. Each single closed mesh has 5,000 vertices.
  A 1 µm opening and 0.85 µm smoothing preserved the A06_61 neck.
  Bcat defaults to a mean 1–3 µm into tissue with local gain. All 2,346
  nuclei are retained, with 244 projections longer than 30 µm and one
  starting in the lumen. Rechecked the PLYs, endpoints and source rows,
  rendered and exercised all three views, and ran 122 tests plus six
  subtests. No active runs. Next inspect missing lumen regions on A06_31
  and A06_61 in the raw sections and review long paths. No apical fitting,
  assignment, reassignment or basal corrections from these data.
- 2026-12-15 · Bcat notebook 22 extends the optional apical branch. Reused the
  calibrated basal mesh order and saved HKS crypt coordinates. Recovered
  A06_31 crypts 1 and 2 and A06_61 crypt 0 using local DAPI and Bcat.
  A06_25 was unchanged. Connected separated cavities and reinforced thin
  necks via internal minimum-cost paths with a nominal radius of 1.8 µm.
  Preserved input TIFFs, source IDs, 3D nuclei and basal assignments. All
  three meshes were closed, connected, 5,000 vertices and Euler 2. Long
  projections (>30 µm) fell from 244 to zero. A06_31 6480 remains inside
  the lumen. No apical polygon fitting, position correction or assignment.
  Run `scripts/run_bcat_apical_repair.py` and
  `notebooks/bcat/22_recover_crypts_and_track_apical_bcat.ipynb`.
  `exports/bcat_apical_repair/manifest.json` identifies corrected TIFFs,
  provenance, paths, meshes, projections and trajectory data. See
  `metrics.csv`, `crypts.csv` and `summary.csv` in the same directory.
  The apical tracker reuses the pooled 11 configuration with normals
  reversed for sampling, 0.5–4 µm starts, a 0.035/µm depth penalty
  and a 1–3 µm straight fallback. Tracked contrast increased on each
  organoid versus the fixed mean. Continuity decreased on each. All saved
  trajectory centers sampled tissue. Ran 126 tests and 6 subtests including
  synthetic dark-route and narrow-neck cases. Executed notebook 22 from
  cache in 4.33 s, exercised all modes and rendered the six mesh previews.
  No active runs. Next inspect the uncertain A06_31 bridges of about 15.5
  and 17.7 µm and contrast versus continuity before using apical evidence.
- 2026-12-15 · Added the toggleable registered basal surface and opacity
  slider to notebook 22. Uses the same physical XYZ mesh as the basal
  containment check. Re-executed the notebook from cache in 4.3 s and
  checked visibility, opacity, camera, sample switching and containment
  on all three organoids. See `basal_overlay.png` in each folder listed
  in `exports/bcat_apical_repair/manifest.json`. No active runs. Next
  inspect the crypt necks with **Show basal mesh** on and nuclei hidden.
- 2026-12-15 · Added the optional membrane-guided apical projection in
  `notebooks/bcat/23_apical_nucleus_tracking.ipynb` and
  `scripts/run_bcat_apical_nuclei.py`. Kept notebook 22 geometry, all
  2,346 rows and the basal assignments. Three traces retain flagged
  closest-point fallbacks. See `exports/bcat_apical_nuclei/manifest.json`,
  `comparison.csv`, and the listed folders for XYZ paths, per-cell CSVs,
  mesh and raw-section previews. Among 566 neck nuclei, counts with a
  projected neighbor under 1 µm were 104 originally, 139 after independent
  search and 32 after the optional tie-break. Whole-organoid counts within
  2 µm rose from 912 to 1,003. These are fit diagnostics. Ran 132 tests
  and 6 subtests, executed notebook 23 from cache in 2.25 s and checked
  the linked paths, filters, ID selection and original viewer. No active
  runs. Next inspect the 103 tie-break changes at necks and cases on
  inferred tubes before using apical evidence for basal double occupancy.
- 2026-12-15 · Notebook 24 experiments in progress. Added the physical
  tissue direction field, basal and apical transport, return checks and
  79,970-point Bcat sampling in OrganoGraph. Inputs remain the cached
  11/12 and 22/23 results. Intermediate field, surface and nucleus arrays
  are in `exports/bcat_lateral/`. The initial four synthetic cases ran
  with `scripts/check_bcat_lateral.py`. Comparing the original and stronger
  tensor weights across the three organoids. Next validate the path
  selection, inspect filtered and unfiltered signals and execute the viewer.
- 2026-12-15 · Completed and executed
  `notebooks/bcat/24_bidirectional_membrane_tracking.ipynb` in 4.76 s
  from cache. See `exports/bcat_lateral/{default,strong}/manifest.json`,
  per-organoid field, surface and path arrays and the default comparison
  tables and previews linked from `notebooks/bcat/README.md`. Scripts are
  `run_bcat_lateral.py` and `check_bcat_lateral.py`. The default keeps
  the more conservative tensor weight. At matched depths, basal guidance
  increased continuity in each sample. Filtering reduced isolated bright
  fragments but continuity in both neck regions was lower than in 22.
  Of 2,346 rows, 672 selected a new route and 359 moved at least 1 µm.
  Among 566 neck nuclei, counts within 1 µm fell from 32 to 26. Bright
  endpoints fell from 47 to 38 on the new unfiltered map but rose from
  46 to 61 on the older map. All are proxy metrics. Kept the three
  fallback rows, original geometry, cell IDs and basal fits intact.
  Ran 140 tests and 6 subtests, synthetic curves and dim gaps, triangulated
  endpoint and first-hit checks, linked controls, earlier viewer checks
  and render previews. No active runs. Next inspect disagreement between
  maps, neck changes and inferred tubes before using apical evidence in
  basal assignment.
- 2026-12-16 · Implemented and ran all eight combinations of adaptive
  apical band selection, joint through-wall and apical track fitting and
  image-guided lumen alignment. See
  `notebooks/bcat/25_adaptive_apical_refinement.ipynb`,
  `scripts/run_bcat_refinement.py`, `scripts/check_bcat_refinement.py` and
  `exports/bcat_refinement/default/manifest.json`. Each sample has an
  adjusted PLY and cached trajectory and projection arrays. Notebook 24
  remains the control. All 2,346 nucleus markers reuse their triangle
  coordinates for display only. Earlier assignments and meshes are intact.
  The mesh check at unused edge midpoints improved mean absolute sheet
  offset from 0.29–0.37 to 0.17–0.24 µm. Joint tracking improved cross-depth
  agreement in both necks. Combining all changes reduced apparent ridge
  continuity in all three specimens. These are image proxies. Verified the
  arc-length displacement bound after resampling, synthetic bends, a dim
  gap and a displaced spherical lumen with debris. Ran 150 tests and 6
  subtests, the notebook, widget checks and rendered previews. No active
  runs. Next compare joint tracking alone with 24 and the combined result
  around the necks before changing nucleus projections or assignments.
- 2026-12-16 · Completed and executed
  `notebooks/bcat/26_apical_nucleus_routes.ipynb` in 2.78 s from cache.
  `scripts/run_bcat_apical_routes.py` uses notebook 24 paths and the
  joint field and paths from 25. One parameter set for all samples.
  See `exports/bcat_apical_routes/default/{manifest.json,summary.csv,nuclei.csv}`
  and the per-crypt comparisons linked from the Bcat README. Of 2,346 rows,
  151 changed, with all three fallback rows retained. In the 10 µm
  neighborhoods of A06_31 neck markers, 41 projections changed. Nuclei
  with a neighbor within 1.8 µm fell from 254 to 214. Uncovered candidate
  interiors fell from 51 to 27 and from 45 to 29 on the deeper check.
  Coverage and raw wall evidence are proxies for identity. The previous
  meshes, paths and basal assignments are intact. Verified cell alignment,
  first hits, unchanged paths, linked controls, previews and synthetic
  cases in `scripts/check_bcat_apical_routes.py`. Ran 160 tests and
  6 subtests. No active runs. Next inspect shifts above 4 µm and persistent
  gaps around both pairs of A06_31 crypts before using these projections
  in assignment.
- 2026-12-16 · Completed and executed
  `notebooks/bcat/27_apical_polygon_fitting.ipynb` in 2.07 s from cache.
  `scripts/run_bcat_apical_polygons.py` fits Bcat polygons independently
  of nuclei, then tests notebook 26 endpoints against the fitted curves.
  See `exports/bcat_apical_polygons/default/{manifest.json,summary.csv,nuclei.csv,patches.csv}`
  and the per-organoid previews. Across 2,028 usable patches there are
  437 empty, 1,152 single and 439 multiple. Of 2,346 nuclei, 86 have no
  hit and two have overlapping hits. The optional preview changes 13
  labels in isolated double/empty pairs. No shuffling or joint edits.
  Basal stage 20 and all nucleus endpoints are unchanged. Verified all
  preview distances, source rows, on-mesh curves, linked widgets and
  rendered outputs. Ran 165 tests and 6 subtests including synthetic
  containment, open boundaries and competing destinations. No active runs.
  Next inspect the 53 basal-unassigned nuclei with supported single
  apical hits, starting with the 11 without route review or depth flags.
  Check missing coverage around the necks before using apical evidence
  to resolve basal conflicts.
- 2026-12-16 · Completed and executed
  `notebooks/bcat/28_apical_refinement_and_basal_matching.ipynb` in 2.61 s
  from cache. Run `scripts/run_bcat_two_surfaces.py` for the derived
  results in `exports/bcat_two_surfaces/default/`. See the manifest,
  reviewed_patches.csv, basal_nuclei.csv, apical_pairs.csv and previews.
  Kept 27 and stage 20 intact. The general apical pass added 231 dividers
  (86 ridge-supported). Of 27 reviewed originals, 16 now have single
  occupancy throughout, nine partially split and two remain unchanged.
  Twelve provisional basal assignments reduce unmatched rows from 245
  to 233. Seven carry a depth flag. Of 102 provisional layer pairs,
  13 have stronger raw membrane and partner evidence. No identities
  were merged or removed. Ran 170 tests and six subtests plus network,
  containment, source, widget and preview checks. No active runs.
  Next visually check all 12 recoveries, layer candidates and inferred
  boundaries before combining basal and apical patches into model cells.
- 2026-12-16 · Added the final basal pair viewer to the second code cell
  in notebook 28 and executed the notebook in 3.32 s from cache. Checked
  all 102 partner links, both roles, assignment filters, zoom and reset
  across three organoids. Static previews are in
  `exports/bcat_two_surfaces/default/day4p5_A06_31/basal_pair*.png`.
  No fit or assignment changes. No active runs. Next review the proposed
  pairs and raw sections before using them to combine cell identities.
- 2026-12-16 · Reran notebook 28 after allowing a sole unpaired basal
  occupant to claim its polygon without apical corroboration. The 14
  additions (2, 5, 7) keep their depth flags and positions. Unmatched
  nuclei fell from 233 to 219. A06_61 patches 237 and 616 remain vacant
  with a paired projection. All 102 partner links and prior assignments
  are unchanged. The final basal widget independently outlines the 165
  multi-occupied and 99 vacant patches. See `Basal sole occupant` in
  `exports/bcat_two_surfaces/default/basal_nuclei.csv` and the refreshed
  previews beside that table and in its organoid subdirectories.
  Notebook execution took 3.43 s from cache. Verified the saved geometry,
  before/after assignments, filters and every displayed edge across all
  three organoids. 172 tests and six subtests passed. No active runs.
  Next inspect these provisional assignments and the two paired exceptions.
- 2026-12-16 · Notebook 29 work resumed after a VS Code interruption.
  The original state remains under `exports/bcat_two_surfaces/default`.
  Verified original vertex IDs on all 2,346 rows and completed all three
  translated basal runs through stage 20 sequentially. Registration is
  opt-in and adds (−2.18, −2.18, 0) µm to raw nucleus XYZ only in the
  trial. No DAPI detections. See `exports/bcat_registration/trial/registration`
  and the per-organoid `stage20.json` files under `exports/bcat_registration`.
  The scan favored negative XY in all 24 spatial blocks. Raw near-edge counts
  were 455 original, 161 translated and 585 reversed. Apical reruns active.
  Next compare the deep and volume switches and verify notebook 29.
- 2026-12-16 · Completed and executed
  `notebooks/bcat/29_nucleus_registration_and_3d_conflicts.ipynb`. All 24
  combinations of organoid and switches ran. With all switches off the
  2,346 rows match notebook 28 across all 24 original columns. No DAPI
  detections or changes to source tables. The API and CLI default to off.
  Notebook 29 explicitly opens the (−2.18, −2.18, 0) µm trial. Its cause
  is unconfirmed. Switching it off or excluding it entirely both work.
  See `exports/bcat_registration/comparison_30d491ce81cfca/` for the
  registration map, basal previews, per-run totals, cutoff and assignment
  changes, and `runs.json`. All options on correspond to
  `exports/bcat_registration/run_3b135c5366c8fe/`. Unassigned fell from
  219 to 201 (57 gained and 39 lost), vacant from 99 to 89 and near-edge
  projections from 145 to 80. Tracking brought back all 13 deferred nuclei
  for review, including 11 new candidate partners. None claimed a patch.
  With deep and 3D review on in both frames, multi-occupied patches fell
  from 194 to 184 overall but rose from 72 to 74 in A06_61. The shifted
  3D review split A06_61 patch 425, accepted no transfers and flagged
  five conflicting pairs. No layer flags imply deletion.
  Verified all widget combinations, unshifted-only execution, raw section
  plots and Plotly rendering. Cached notebook execution took 9.77 s.
  211 tests and six subtests passed. No active runs. Next inspect the 39
  lost assignments and five conflicts and check the crop origin against
  imaging metadata before generalizing the offset.
- 2026-12-16 · Notebook 30 investigation in progress. The user wants
  automatic per-organoid registration with off and manual modes, local
  polygon refits, vacancy investigation and synthetic checks before any
  creation or exclusion of nuclei. No shared automatic offset. The initial
  120 perturbations of the notebook 29 trial retained 30/30 hidden cells,
  reversed 25/30 extra dividers and 25/30 incorrect projections, and
  recovered 26/30 missing dividers within 1.5 µm. Development logs are in
  `/tmp/og37/synth.log`. Independent fits under `exports/bcat_registration/`
  are running sequentially, with A06_25 through the 3D review. Next run
  local review and fresh perturbations on these fits, then check notebook 30.
- 2026-12-16 · Completed and executed
  `notebooks/bcat/30_local_reconstruction_and_validation.ipynb` in
  SphericalHarmonics. See `exports/bcat_local_review/comparison_175b2668a69df5/`
  for summary, identities, fixed-edge checks, per-patch figures and study
  paths. The independent automatic fit is `study_9c01c75c8786cf/` beside it.
  The automatic spatial checks accepted XYZ shifts in µm of (−2.4, −2.4, 0)
  for A06_25 and (−2, −2, 0) for A06_31 and A06_61. Registration defaults
  to off in the API and CLI. Notebook 30 explicitly compares automatic
  and manual frames with off. No DAPI, synthetic owners or deletions.
  The automatic fit after 3D review had 196 unassigned, 177 multi-occupied
  and 90 vacant. Local refits split A06_31 patches 104, 182 and 759 and
  A06_61 patch 802. No vacancy edits passed. Final counts were 192, 173
  and 90 respectively. Manual control ended at 195, 178 and 89. On
  fixed stage 14 boundaries the original, automatic and manual frames
  had 455, 175 and 161 near-edge projections. Fewer conflicts do not
  establish more accurate identity assignments.
  The 225 synthetic checks used separate copies of the automatic fit.
  Preserved 45/45 hidden nuclei's patches and 44/45 small hidden patches,
  restored 30/45 extra dividers to the correct parent, 40/45 missing
  dividers within 1.5 µm and 41/45 wrong-side projections. One incorrect
  absorption of a small cell and one merge into the wrong neighbor merit
  caution. See `validation.csv` in the automatic study. All 27 widget
  combinations, saved mesh connectivity, coordinate transforms, occupancy,
  2,346 IDs and off-only notebook execution checked. 218 tests and six
  subtests passed. No active runs. Next inspect the four proposed splits
  and the unresolved vacancies before deciding on final identity policies.
- 2026-12-16 · Revised notebook 30 after review of A06_31 patch 104 and
  A06_61 patch 802. Local reconstruction now checks sustained contrast
  against both flanks of a candidate basal divider before and after fitting.
  Protect compact, well-supported polygons and consider longer cuts through
  elongated patches when supported by a ridge and independent evidence.
  No patch IDs enter the fitting rules. The automatic fit leaves 104
  crowded and splits 802 along the faint oblique ridge (16/19 samples).
  Splits 182 and 759 remain. The widget flags 759 for weak basal evidence
  (0/19). Automatic totals are 193 unassigned, 174 multi-occupied and
  90 vacant. All 2,346 measured IDs are retained.
  Reran `notebooks/bcat/30_local_reconstruction_and_validation.ipynb`.
  See `exports/bcat_local_review/comparison_598353d3ac06fe/` for the
  four previous/revised figures and `exports/bcat_local_review/study_1d7573cd3add4a/`
  for automatic results. All 27 widget combinations checked, 220 tests and
  six subtests passed. Recovery counts on 225 synthetic cases were unchanged.
  No active runs. Next review the weak divider in 759 and the remaining
  vacancies before deciding on final identity policies.
- 2026-12-16 · Notebook 31 investigation in progress. Added bidirectional
  candidate membrane traces, disjoint global pair selection, geometry-aware
  scale estimates and bounded joint polygon proposals after notebook 30.
  Physical traces and sensitivity samples are under
  `exports/bcat_tissue_review/day4p5_A06_*/`. Initial tests recovered
  12/12 deliberately hidden edges on copies of well-supported cells, with
  the correct owner and mean symmetric edge distances below 1.5 µm.
  Replaying the previous fits retained 104 and the corrected split in 802
  across all seven settings. Next save the complete study, compare flags
  and vacancy hypotheses, and execute the notebook and regression checks.
- 2026-12-16 · Completed and executed
  `notebooks/bcat/31_tissue_wall_tracking_and_joint_review.ipynb` in
  SphericalHarmonics. Study `exports/bcat_tissue_review/study_3465b9f40cb69e/`
  contains the trace evidence, global matching, fit and replay logs, all 2,346
  measured IDs, vacancy review, diagnostics and individual cross sections.
  Notebook uses notebook 30's independently calibrated translations. The API
  and CLI default to off. Experimental results are separate from notebook 30.
  No new basal ownership passed the joint checks across 303 alternatives in
  23 neighborhoods and seven settings. Totals remain 193 unassigned, 174
  crowded and 90 vacant. The global matching selected 137 possible or likely
  pairs. Eight meet the stricter likely rule and four provisional links have
  conflicting orientation evidence. Geometry reduced median area error from
  20.50% to 19.21% for 303 negative-curvature reference patches, with no
  overall improvement over the previous local estimate.
  The endpoint search selected the shared side for 114/120 controls, 82
  meeting the stricter support and alignment tests. Recovered all 12 masked
  edges with median error 0.37 µm. All 49 notebook 30 replays agreed.
  The two viewers, measured IDs, mesh geometry and occupancy checked on all
  samples. 231 tests and six subtests passed. No active runs. Next inspect
  the seven consistent boundary/fragment cases in `vacancy_examples.png`,
  the four conflicting links in `pairs.csv` and A06_31 patch 759 before any
  owner insertion, removal or layer collapse.
- 2026-12-16 · Executed the separate A06_31 saddle-region review in
  `notebooks/bcat/32_saddle_patch_refinement.ipynb` using SphericalHarmonics.
  The registered notebook 31 frame adds (−2, −2, 0) µm to measured nuclei
  for this sample. The API and CLI default to off. Cached stages, controls,
  decisions, margins and galleries are under
  `exports/bcat_saddle_review/day4p5_A06_31/01dc0095d42de7/`.
  All 14 distinct requested patches had negative fitted Gaussian curvature.
  The local fit allows compression in the negative principal direction.
  Junction refits improved perimeter support on 11/14 optimized fields
  and 12/14 deeper bands held out from junction movement. The two
  provisional splits separate 6523 into 996 from 659 and 6351 into 997
  from 859. The latter remains crowded. Assignments rose from 933 to 935,
  multi-occupied patches fell from 98 to 97 and 39 vacancies remained.
  Four further divisions are geometry previews only. No change to notebook
  31, the 1,042 measured IDs, projections, previous owners or layer partners.
  The directional search recovered 30/40 hidden sides versus 32/40 with
  the ordinary shape prior. Keep the experiment local. Verified all 56
  patch/stage views, 18 paired volume traces, mesh and containment at
  all stages. 238 tests and six subtests passed. No active runs. Next
  inspect the original and new dividers in 659 and 859 and the geometry
  proposals in 485, 679, 159 and 687 before adopting any changes.
- 2026-12-16 · New persistent Bcat investigation started at 16:33 UTC.
  The user requested all curvature-aware fitting stages, lateral tracking,
  three or more evidence-driven refinement rounds, transfer checks and
  notebooks. Keep prior fits untouched. Research log and next steps in
  `notebooks/bcat/CURVATURE_STUDY.md`. Preparing the three membrane-only baselines
  via `scripts/run_bcat_curvature.py prepare` under `exports/bcat_curvature/`.
  Next compare compression models before changing initialization.
- 2026-12-16 · 16:52 UTC. Saved calibration, eight watershed settings,
  three initial fits, seven alignment variants, displacement controls and
  bidirectional wall checks in `exports/bcat_curvature/day4p5_A06_*/`.
  See `notebooks/bcat/CURVATURE_STUDY.md` for the first three rounds and limitations.
  Corrected motion backtracking and bounded mask entry. Comparing the
  18,423 volume guides with peak-only motion and optional smooth bows.
  Next test masked sides and topology, run assignment, inspect and save
  notebooks. Use at most two heavy geometry runs together on this machine.
- 2026-12-16 · 17:06 UTC. Curvature experiment through round 4.
  See `notebooks/bcat/CURVATURE_STUDY.md` and `exports/bcat_curvature/`.
  Completed light-guidance replay through stage 31, 180 hidden dividers,
  1,783 reserved lateral pairs and posterior trajectories on guarded and
  reference graphs. Running separate repaired assignment branches. Next
  compare membership-preserving junction motion, inspect counterexamples
  and package measured stages with tests and executed notebooks.
- 2026-12-16 · 17:35 UTC. All four assignment sequences audited across
  A06_25, A06_31 and A06_61. Results and continuous shared curves are
  under `exports/bcat_curvature/day4p5_A06_*/{reference,light,repaired,supported}/`.
  Inspect notebooks 33–35. All stages and selectors exercised. Measured
  identities preserved. A four-step refinement won the parameter sensitivity
  comparison. Testing how far gains continue through eight updates via
  `polish(name,choices=['long'])` and then `export`. Next rerun summary
  checks, update notebook 35 and document regressions. Full suite has a
  pre-existing mismatch between 4% in run_crypt_segmentation.py and
  2% in test_crypt_segmentation_settings.py. Leave that setting alone.
- 2026-12-16 · 17:42 UTC. Curvature study completed through eight measured
  rounds. No active runs. Executed notebooks 33, 34 and 35 and reviewed
  matching successes and failures. Read `notebooks/bcat/CURVATURE_STUDY.md`
  for reproduction, limitations and the stopping decision. Use
  `exports/bcat_curvature/results.csv` for the 30 materialized fits.
  Suggested geometry is `day4p5_A06_*/reference/balanced/review/` below
  that root. It preserves all projections, owners and flags from notebook 31.
  The experimental reconstruction is `supported/balanced/review/`.
  It improved saddle alignment on A06_31 and A06_61 but gained 18 and
  lost 18 assignments. For A06_25, deeper saddle agreement declined.
  Fixed topology at four and eight updates gave smaller marginal returns
  and more local regressions than two. Keep all alternatives separate.
  Checked all 81 menu entries per sample and 11 Plotly fits. Targeted
  tests passed (252 plus six subtests). Full suite 612 passed, two skipped
  and the unrelated HKS settings failure recorded above. Next review both
  ends of notebook 35's ranking and collect independent outlines before
  adopting topology changes. No change to modelling inputs or publication
  status.
- 2026-12-17 · Investigated directional Bcat fringes in six notebook 35
  locations. See the latest section of `notebooks/bcat/CURVATURE_STUDY.md`
  and `exports/bcat_curvature/directional_checks/`. Resampling the TIFF
  on interpolated trajectories at mesh edge midpoints cut mean intensity
  interpolation error by 55–59% on a quarter-point check. Replayed all
  three organoids and checked vertex agreement. No change to fitting,
  assignments or original projections. No active runs. Next test dense
  evidence during initialization and junction motion, before considering
  directional filtering on the residual blur.

- 2026-12-17 · Bcat signal study, stages 1–2. Replayed both optimized
  projections on all three organoids. Sampled one and two subdivisions
  from the TIFF on fixed interpolated tracks. Measured line width, depth
  persistence and directional support, including spatial holdouts across
  three neighborhood sizes. See `scripts/run_bcat_signal.py` and
  `exports/bcat_signal/day4p5_A06_*/{basal,apical}/`. Both sides benefit
  from direction in the held-out width check. Projection, profile and
  estimation runs completed. Next test bounded deconvolution and short
  gap correction in isolation and together. Fitting is deferred.

- 2026-12-17 · Bcat signal study, stage 3. Compared ridge-center inverse
  filtering, direction-independent control, full-axis correction, short
  interruption repair and fine smoothing. Repeated direction estimation on
  deliberately blurred copies and attenuated real ridges. All runs complete
  under `exports/bcat_signal/`. The fine smoother lowered the local ripple
  score but worsened blur recovery across all surfaces. Kept it separate.
  The selected field in `corrected.npz` uses guarded broad-axis correction
  and depth-supported continuity. Widget checks active. Next finish
  notebook 36, targeted tests and the study log. No polygon changes.

- 2026-12-17 · Bcat signal study complete on both surfaces of A06_25,
  A06_31 and A06_61. See `notebooks/bcat/SIGNAL_STUDY.md` and executed
  `notebooks/bcat/36_bcat_signal_both_surfaces.ipynb`. The chosen branch
  damps only the sharpening update and retains large relative dips in the
  continuity test. Dense sampling reduced interpolation error by 89–92%.
  Added-blur recovery was 1.15–5.91% across surfaces. Native along-line
  fluctuations still rose by 4–8%. Keep both `level2.npz` and
  `corrected.npz` in the local `exports/bcat_signal/` study. Verified
  all restored fields against the exports, original vertex positions,
  depth means and missing masks. Tested the controls on all six sides
  including preview and full mesh, and validated the executed notebook.
  Ten synthetic signal tests passed in SphericalHarmonics. Targeted
  organoid-gnn regression run passed 92 tests and three subtests, with
  two Numba-specific skips covered in SphericalHarmonics. No active runs.
  Next compare unfiltered and corrected dense evidence during fitting
  when requested. Existing polygon and assignment results remain intact.

- 2026-12-17 · Apical area sensitivity, initial study. The user prefers a
  smoother lumen for eventual cell-area comparisons. Verified that the
  79,970 apical samples in notebook 36 are linear subdivisions of the
  5,000-vertex repaired contour. Compared coordinate smoothing, curvature
  variation and compensation for local normal offset. Direct smoothing
  contracted narrow passages. `scripts/run_bcat_area.py` is evaluating
  three compensated scales under `exports/bcat_area/` with fixed face IDs,
  mask and path checks, and a matched basal control. Next verify exports
  and inspect surface geometry and local patch areas. No new fits.

- 2026-12-17 · Smoother apical surface comparison complete. Selected the
  1.3 µm filter with local normal offset compensation for inspection, with
  0.8 and 1.8 µm alternatives. See the executed and validated notebook
  `notebooks/bcat/37_smooth_apical_surface_and_area.ipynb` and per-organoid
  `exports/bcat_area/day4p5_A06_*/{apical_smooth.ply,surfaces.npz,patches.csv,summary.csv}`.
  All three lumen meshes are closed and connected with the same face and
  vertex IDs. Containment, nonincident collisions, orientation, repaired path
  clearance and mask distances were checked. Total apical area fell by
  0.31–0.82%, basal area by 0.02–0.03% in the matched control. At fixed
  face ownership 55 of 2,028 usable apical patches changed by over 5%.
  Keep 105 sensitivity flags including alternate transfers for future area
  comparison. Tested all widget modes on all surfaces, checked the exported
  meshes and passed 64 targeted tests. No active runs. The visual comparison
  transports Bcat by vertex ID. Previous projections and fits remain intact.
  Next evaluate tracking on the new geometry before fitting or measuring
  paired cell areas.

- 2026-12-17 · Refit after the Bcat resolution and lumen geometry studies.
  New runner `scripts/run_bcat_refit.py` and separate `exports/bcat_refit/`
  intermediates. Reprojected the TIFF on all three smoothed apical meshes,
  retraced the registered nuclei and checked endpoints. Five initializers
  per side, dense shared-edge fitting and two basal assignment trials.
  Open-seed trial through stage 20 has 1/27/13 ordinary unmatched nuclei
  versus 3/29/15 in the checked curvature study. Vacancies are mixed.
  Active work includes the second assignment trial, folded apical neck
  checks, layer and tissue review, final profile optimization and notebook
  38. Recheck geometry, containment and tests before recommending a fit.

- 2026-12-17 · Completed and executed
  `notebooks/bcat/38_dense_bcat_refit_and_assignment.ipynb`. Details and
  reproduction in `notebooks/bcat/REFIT_STUDY.md`. Both basal trials and
  both apical split policies reached tissue review. Recommended paths are
  in `exports/bcat_refit/day4p5_A06_*/selection_auto.json`. Read
  `comparison.csv`, `audit.csv`, `assignment_changes.csv` and
  `sensitivity.csv` at that export root. Per-specimen automatic registration
  was enabled for this study. No synthetic nuclei or deletions. Basal
  matches 2153 → 2160, vacancies 93 → 79, multiply occupied 174 → 168.
  The stricter apical rule left the basal results unchanged and 37 apical
  projections unresolved. Retain the A06_31 saddle caveat and the previous
  network refit control. A06_61 has five more vacant patches. Passed 173
  targeted pytest tests with two skips and three subtests. The 17 kernel
  unittest checks including the accelerated code passed. Validated physical
  segments and endpoints, IDs, assignment and layer consistency, and all
  viewer stages on all six surfaces. No active runs. Next inspect the lost
  assignments and compare alternative local connectivity on saddles before
  attempting paired cell area measurements.

- 2026-12-17 · Completed the separate basal Bcat contour study in
  `notebooks/bcat/39_basal_membrane_contours.ipynb` and `CONTOUR_STUDY.md`.
  Initial membrane alignment takes priority over matching. Local gain and
  seed eligibility from both depth halves restore dim basins near A06_31
  location 398. The same shared junctions, divider search and bounded cubic
  sides improved ridge agreement in 75 of 77 scored views and on all three
  whole specimens. Review A06_31 805/19 and 794/939 for regressions.
  `scripts/run_bcat_contours.py` and `scripts/inspect_bcat_contours.py` write
  `exports/bcat_contours/day4p5_A06_*/`. Use `fine/ends_arc/model.npz` with
  `curves.npz`. The two requested specimens have `views.pdf` comparisons.
  Tests passed (192, two skipped), all 138 geometry records checked, notebook
  executed and 19 viewer stages checked on each specimen. No active runs.
  Next evaluate the later assignment stages with these shared curves held
  fixed and review the extra first-pass vacancies. Keep notebook 38 for
  downstream work until then.

- 2026-12-17 · Investigating notebook 39 basal fits contested at 38 interiors,
  22 possible extra sides, 29 placements and A06_31 region 924. The supplied
  pair 575/211 has only 211 in the reference. A first pass in
  `src/organograph/segmentation/membrane_repair.py` retains curved perimeters
  during edits. Stage comparisons with and without projection evidence are
  under `exports/bcat_contours/day4p5_A06_*/40/`. Testing edit order, then
  joint smoothing to remove sharp turns left at deleted junctions. Rerun
  the A06_25 signal-only control before compiling the final results.

- 2026-12-17 · Completed the basal edge study after resuming from the saved
  fits. Notebook `notebooks/bcat/40_basal_edge_repairs.ipynb` and
  `EDGE_REPAIR_STUDY.md` cover all 90 reported sites. Replaying the two
  notebook 39 topology passes reproduced the exact cycles and junctions
  within 1e-7 µm. `scripts/run_bcat_repairs.py` and
  `scripts/inspect_bcat_repairs.py` produce `exports/bcat_contours/repairs.csv`
  and `exports/bcat_contours/day4p5_A06_*/40/`. Restore `checked/model.npz`
  with `checked/curves.npz`. The two requested organoids have `40/views.pdf`.
  Registered reference projections inform topology, with Bcat-only controls.
  Recovered separation at 36/38 missing-wall sites, under 25% of the original
  length retained at all 22 extra sides and better local ridge agreement at
  24/28 identifiable placements. First-pass assignments rose from 2,018 to
  2,104. The A06_25 control, all 60 geometry checks, longer convergence runs,
  executed notebook and 15 viewer choices on all three organoids are complete.
  Regression suite passed 200 tests with two skips. No active runs.
  Next inspect A06_31 947, 692, 649/621 and 924 and compare the sensitive
  second review to `regular` before advancing downstream assignment.
  Notebook 38 retains the previous full assignment workflow.

- 2026-12-17 · Active persistent goal for final Bcat assignment, numerical
  optimization and 3D cells. User approved use of deeper layer exclusions
  with full provenance and artificial nuclei only after neighbor shuffles,
  local subdivisions and evidence-based merges. Final cells must keep basal
  connectivity and degree to the lumen. Independent apical fits serve as
  image evidence. Work in `exports/bcat_cells/day4p5_A06_*/`. Initial
  `scripts/run_cell_apical.py guard` and `scripts/run_cell_assignment.py all`
  are running serially by specimen. The eight motion controls under
  `assignment/sweep/` and the registration audit are complete. All eight
  likely pairs have distinct ordered depths. Prior source data is untouched.
  Next evaluate assignment and apical controls, optimize the slow steps,
  build the shared 3D map and wall models and validate the notebook views.
  Working notes under `notebooks/bcat/CELL_RECONSTRUCTION.md`.

- 2026-12-17 · Final cell work in progress. Completed controls in
  `exports/bcat_cells/day4p5_A06_*/{apical,assignment,benchmark,map}`.
  Notebook 40 basal replay is bitwise identical on all specimens and dense
  volume sampling matches the vectorized reference. The balanced snapshot
  in `final/{audit,nuclei,patches}.csv` has 2,153 measured and 109 synthetic
  basal endpoints for 2,262 patches. All eight deeper partners excluded,
  all eight basal partners retained. See CELL_RECONSTRUCTION.md for review
  notes. Spherical map calibration finished for four guide strengths.
  Exact shared cuts and area conservation passed a pilot on each organoid.
  Apical flex and firm spline controls running. Next evaluate and improve
  common map, fit and check ruled and curved walls, estimate 3D synthetic
  positions, test and create notebooks. Keep earlier data unchanged.


- 2026-12-17 · All three cell reconstructions exported under
  `exports/bcat_cells/day4p5_A06_*/reconstruction` using map `strong_fit12`
  and wall setting `local`. Checked each mesh with CGAL and oriented closure,
  positive volumes, shell conservation and per-nucleus winding numbers.
  2,262 closed cells. 79 measured points outside their assigned volume,
  all synthetic points inside. Original data and all trial results retained.
  Surface and 3D widget smoke checks passed in SphericalHarmonics. Inspected
  successes and failures in all three. No active runs. Next test an extra
  through-volume registration control, finish notebooks, tests, speed checks
  and documentation. Current log in notebooks/bcat/CELL_RECONSTRUCTION.md.

- 2026-12-17 · Extended the registration tests to include raw cross sections,
  shape regularization and reciprocal apical edge matches. Chose `linked10`
  with locally checked walls over the earlier `strong_fit12` reference.
  Kept the latter as `reconstruction_strong_fit12_local/`. Final CGAL
  checks passed, including a self-fold in A06_61 after a small twist.
  Compared 11 maps for sensitivity. Notebook 41 executed. Notebook 42
  ready for final verification. A clean replay on all three organoids is
  running in `exports/bcat_cells_replay` via `scripts/run_cell_pipeline.py`.
  Next compare outputs, inspect the new cutouts and finish the log.

- 2026-12-17 · Final Bcat cell reconstruction study complete. Start at
  `notebooks/bcat/41_apical_contours_and_final_assignment.ipynb` and
  `42_shared_3d_cells.ipynb` with `CELL_RECONSTRUCTION.md` in the same folder.
  Both executed, widget controls exercised in Python. Selected `balanced`,
  `flexible`, `linked10` and `local` for all three specimens. Outputs in
  `exports/bcat_cells/day4p5_A06_*/reconstruction/`. Independent replay in
  `exports/bcat_cells_replay/` matches exactly after updating two early
  controls and applying wedge opening before twist correction. Use
  `scripts/run_cell_pipeline.py` and `scripts/benchmark_cell_fit.py verify`.
  296 targeted tests passed, two optional skips both passed with Numba.
  All ten new geometry and assignment tests passed in SphericalHarmonics.
  2,262 closed volumes with one active ID each. 109 synthetic, 193 excluded,
  79 measured outside own volume. Review flags on 491 heights and 1,471
  areas. No active runs. Next scientific check is independent inspection of
  crypt compression and area sensitivity before relying on area ratios.
  This study does not change any original lineage table or learning input.

- 2026-12-18 · Updated Bcat assignment policy at the user's request.
  Only connected groups of ≥3 vacant patches in the upper Z quartile
  qualify for imputation. Other vacancies join measured neighbors based
  on separator evidence. All 2,346 measured records retain their positions
  and assignment history. 64 synthetic positions remain after 45 mergers.
  11 strong-side removals are flagged. The 2,217 rebuilt cells have closed
  geometry and zero detected intersections. 79 measured points are outside
  their 3D cells. See `exports/bcat_cells_clustered/day4p5_A06_*/` and
  `notebooks/bcat/43_clustered_vacancies_and_apical_comparison.ipynb`.
  Earlier studies remain intact. Notebook executed and stage switches tested.
  Repeated finalization matched exactly. Verified neighbor contraction and
  area conservation for each union. 239 targeted tests passed and the two
  optional skips passed separately in SphericalHarmonics, as did all 12
  reconstruction tests. No active runs. The apical comparison shows both
  adjacency conflicts and misplaced edges. The next suggested experiment
  is direct motion of apical edges with the graph held fixed, before any
  relaxation of topology. See `notebooks/bcat/CELL_RECONSTRUCTION.md`.
  No changes to learning inputs or original lineage records.

- 2026-12-18 · Revisited basal B1175 and built the independent apical
  correspondence study requested by the user. Protecting narrow, strongly
  supported joins separates A06_31 B1175 (6363) and vacant B1309 without
  inventing an isolated nucleus. The 2,218 basal polygons keep the existing
  2,153 measured and 64 imputed assignments. Earlier 3D cells remain intact.
  Notebook 44 compares four apical fields, the basal contour sequence, the
  shape and signal screen, progressive one-to-one matching, fixed contacts
  versus flexible contacts and regular-first basal guidance of open areas.
  In the recommended flexible view, 1,367 direct matches and 709 guided
  estimates leave 142 basal polygons without area and 79 accepted apical
  polygons without a secure identity. The provisional comparison gives all
  1,446 accepted polygons an ID. Of the 79 extra pairs, 60 have zero
  sampled overlap. Keep those identities separate for review.
  See `exports/bcat_apical_match/day4p5_A06_*/`,
  `notebooks/bcat/44_apical_polygons_and_matching.ipynb` and
  `notebooks/bcat/APICAL_MATCHING.md`. The latter includes the replay command
  and results from each experiment. All three specimens passed area,
  connectivity, Euler characteristic, fixed graph and locked outline checks.
  Targeted tests passed (246 plus six subtests, two optional skips separately
  passed in SphericalHarmonics). Notebook executed and viewer controls tested.
  No active runs. Next review large center disagreements and changed contacts
  against lateral evidence before any 3D reconstruction with changing neighbors.
  No changes to learning inputs or original lineage records.

- 2026-12-18 · User selected the notebook 44 flexible outlines. Investigate
  cell layers and early endings before changing assignments. No assignments,
  polygons, lineage or heights changed. Registered TIFF tracking is complete
  for 2,346 measured nuclei in all three specimens. Raw profiles, opposing
  wall tracks, two shifted scans of the tissue, wide alternative routes and
  candidate interfaces are in `exports/bcat_interior/day4p5_A06_*/`. Initial
  held-out center contrast improved on each specimen. There are 311 accepted
  apical polygons with multiple projected positions and 179 pass the stricter
  review screen. Next verify flags and build the inspection notebook.

- 2026-12-18 · Completed the interior Bcat evidence study using flexible
  apical polygons. [Notebook 45](notebooks/bcat/45_interior_bcat_and_layer_evidence.ipynb)
  and [the research log](notebooks/bcat/INTERIOR_BCAT.md) document the
  tracking controls, raw sections and reproduction command. See
  `exports/bcat_interior/flagged_nuclei.csv` for 68 IDs. There are 22
  possible layer pairs involving 43 nuclei, two other regional sheet
  crossings and 23 possible early endings. Five stronger pairs retained
  that status in the stricter run. Of 179 priority polygons, 6 contain
  a newly flagged nucleus and 17 show a persistent lateral divider close
  to the apical side. Do not equate crowding with an anatomical layer.
  Preserved all basal assignments, identities, exclusion records, original
  images and previous reconstructions. The 254 targeted tests and six
  subtests passed. The two optional skips passed separately with Numba.
  Checked all measured IDs and registration, all 21 sheet viewer groups,
  notebook execution and an independent fresh replay of all specimen
  tables and numerical arrays. No active runs. Next review the five stronger
  pairs, A06_61 A116 and taper examples before deciding, with the user,
  how to handle these cases during assignment.
