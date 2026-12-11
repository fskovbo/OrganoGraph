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
