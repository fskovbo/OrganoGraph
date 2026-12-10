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
