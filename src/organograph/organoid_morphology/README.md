# Villus representation and organoid round trips

This package represents the villus in physical source coordinates and joins it
to the existing repaired radial crypt representations. It contains geometry,
not a learned encoder/decoder. The corresponding inspection notebook is
`notebooks/organoid_morphology/01_villus_representation_roundtrip.ipynb`.

For rotatable source meshes of the rejected cases, run
`notebooks/organoid_morphology/02_failed_organoid_inspection.ipynb`. Its widget
filters failures and browses the repaired parent meshes using the existing
`plot_mesh_by_regions` Plotly function, with the original HKS crypt labels.

`notebooks/organoid_morphology/03_boundary_refinement.ipynb` compares original
and refined openings, with an optional view of the refitted reconstruction.

## Representation

The full villus field is

```
x(direction) = origin + exp(log_scale + Y(direction) @ coefficients) * direction
```

`Y` is the real orthonormal spherical-harmonic basis, ordered by increasing degree
`l`, then `m=-l,...,l`. Negative orders use `sqrt(2)*Im(Y_l,|m|)` and positive
orders use `sqrt(2)*Re(Y_l,m)`; zero order uses the real harmonic. The constant
harmonic is omitted: its role is supplied by `log_scale`. Degree 16 therefore
has 288 shape coefficients and one log scale. Distances retain the source mesh
units. There is no independent size normalization.

The origin starts at the observed villus surface's area centroid. If necessary,
it is moved to the nearest point satisfying oriented face-plane clearance
constraints. The same rule applies to every organoid. Angular overlap is checked;
failure is reported instead of changing representation. This rule can make large
adjustments for difficult bodies. The origin, its displacement, and the fit
diagnostics are retained explicitly.

Only observed villus triangles enter the fit. Three-point triangle quadrature
and area weights avoid a vertex-density-weighted objective. Large meshes use
deterministic area-stratified sampling. The penalty is the mean squared spherical
Laplacian of log radius, weighted by `regularization`. Values inside crypt holes
are smooth extrapolations, not measured villus targets. A closed radial field is
well defined there, but its biological accuracy is not identifiable from these
data alone.

The common basis does **not** remove rotation dependence. Archives retain native
physical frames and relative crypt poses. The joint learning adapter uses unchanged-parent surface principal axes
and a training-only crypt phase reference, transforming the villus and all crypt
poses consistently. Ambiguous principal frames are flagged explicitly. The rotation tests here verify geometric equivariance, not a
unique canonical orientation for nearly spherical organoids.

## Exact source partition versus reconstructed assembly

`partition_membrane` replays the existing smoothed HKS cuts and clips both sides
of the same refined source triangles. Shared rim vertices have the same sparse
interpolation map to the repaired parent. Welding these source pieces exactly
conserves area and produces a closed mesh; this is an identity/provenance check.

`reconstruct_organoid` performs a separate, coefficient-only reconstruction:

1. Decode each crypt in its stored native frame and recover its rim curve.
2. View the curves from the villus origin and generate a new constrained
   spherical triangulation with those openings.
3. Evaluate the villus radial field. It owns the final shared rim positions.
4. Move each crypt's outer 20% of cap polar angle with a cubic Hermite collar to
   match rim positions and tangents. Keep the deeper region unchanged.
5. Weld identical rim indices and check closed, consistently oriented topology.

The collar width is a parameter-domain fraction, not 20% of physical crypt
length. Its displacement is measured relative to the original fitted crypt.
Source mesh vertices/faces and sampled boundary curves are **not** decoder
inputs. Native attachment poses **are** inputs: this is an observed-organoid
round trip, not condition-only generation of a new arrangement. Independently
positive radial components do not guarantee a collision-free combined organoid;
intersection checks remain necessary. Finite-mesh checks do not certify all
possible resolutions or the continuous joined surface.

## Reuse

```python
from organograph.organoid_morphology.villus import fit_villus, reconstruct_villus
from organograph.organoid_morphology.assembly import (
    load_organoid_representation, reconstruct_organoid,
)

# Fit an oriented observed body mesh with crypt holes.
villus = fit_villus(vertices, faces, degree=16, regularization=1e-5)
points = reconstruct_villus(villus, unit_directions)

# Rebuild a complete organoid from an exported coefficient archive.
villus, crypts, metadata = load_organoid_representation(archive_path)
mesh = reconstruct_organoid(villus, crypts, n_points=2048,
                           n_rings=24, n_sectors=96)
```

`save_organoid` / `load_organoid_representation` use the NPZ schema
`joint_radial_organoid_v1`. It stores villus coefficients, origin and log scale;
each crypt's radial/opening coefficients and reversible frame; and JSON
provenance. The study metadata records input/code hashes, eligibility, settings,
fit errors and geometry checks separately. Generated meshes are optional review
artifacts, not part of the compact representation contract.

## Reproducing the study

Use the `organoid-gnn` environment. Assembly requires the optional dependency
`triangle==20250106` (`pip install triangle==20250106`). It is also declared in
the package's `organoid-morphology` extra. Triangle provides
[constrained triangulation with holes](https://rufat.be/triangle/API.html);
boundary segments are retained without splitting.

From the OrganoGraph root:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python scripts/organoid_morphology/check_villus_roundtrip.py --stage pilot --workers 4
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python scripts/organoid_morphology/check_villus_roundtrip.py --stage audit --workers 4
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python scripts/organoid_morphology/check_villus_roundtrip.py --stage controls --workers 4
```

Defaults read the existing repaired cap/radial export and frozen train/validation
split. Only complete eligible organoids are included: a failed or ineligible
crypt is not absorbed into the villus. Existing skeleton branch flags are a
screen, not a manual guarantee that every split crypt has been identified.
The pilot selects training organoids before fitting. Validation organoids are
audited without tuning on their results. Boundary variants are sensitivity checks,
not additional training rows. No cell membership or lineage definition changes.

Outputs default to `exports/organoid_morphology/villus_roundtrip_v1/`, which is
ignored by Git. `--output` changes this location. The runner refuses to mix
changed input/code fingerprints with existing results; use a new output directory
after geometry changes. Completed pilot/audit cases can be resumed unchanged.
The notebook loads completed artifacts without launching the full audit on refresh.

Interpret whole-surface RMS alongside local rim/collar movement and junction
normal angles. A small global error can conceal a neck defect. Boundary controls
compare decoded positions on an unchanged observed core, under a recomputed
geometric origin and a fixed-origin diagnostic. Completion controls compare two
smoothness penalties; synthetic shapes additionally supply hidden ground truth.

## Refining failed openings

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python scripts/organoid_morphology/refine_failed_boundaries.py --workers 4
```

This runs a separate, resumable study in
`exports/organoid_morphology/villus_boundary_refinement_v1/`. Original crypt
exports and the original villus audit are preserved. `--organoid ID` selects a
case (repeat for several); `--output` selects a separate study directory.

`iter_boundary_refinements` tries the baseline, outward offsets up to 0.25 of
original crypt RMS size, and physical tilts of 5/10/15 degrees in eight directions.
The existing smoother and protected-neighbour constraints remain active. Single
changes and uniform outward shifts are ordered by their predicted squared rim
movement. A greedy radial-clearance fallback can change additional openings;
the default budget is 180 trials per organoid. This finite search does not prove
that an unresolved case lacks a suitable anatomical cut or that an accepted
candidate is globally minimal. It never uses the HKS bottom to define a new axis.

`refit_refinement` refits each changed crypt, retains the existing crypt radial
QC thresholds, and checks complete assembly at two resolutions. Acceptance
requires a closed sphere, no detected intersections or collapsed faces at either
resolution, and whole-surface RMS distance at most 2% of organoid RMS size.
Local rim/collar movement is reported separately. The actual measured plane
angle can differ from the angle of the prescribed tilt field.

Each case retains `trials.json` and `result.json`. Accepted cases additionally
save `representation.npz`, `review.npz` (source partition, reconstructed mesh,
original/refined rims), `crypt_changes.json`, and `resolution_checks.json`.
The unchanged parent geometry and sparse cut interpolation are validated during
partitioning. Source hashes and prescribed variants permit replay of the cut.
Cell counts and compositions are still those of the original baselines; this
sidecar does not automatically become a new training dataset.

### Extended outward search with a measured length limit

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python scripts/organoid_morphology/refine_failed_boundaries.py --max-length-increase 0.20 --max-trials 600 --workers 4
```

This selects **only unresolved cases from the first refinement** and writes to
`exports/organoid_morphology/villus_boundary_length20_v1/`. Set
`--previous-output` to select a different prior refinement. Inspect it in
`notebooks/organoid_morphology/04_extended_boundary_refinement.ipynb`.

`iter_length_refinements` caches each cut/smoothing result, explores larger outward
shifts and combined shift/tilt candidates, then explores combinations of the best
radial-clearance states. The measured limit is checked after smoothing, against
the **original smoothed baseline**. Length is opening-centroid to deepest-vertex
projected depth, consistent with the existing depth-coordinate convention; it is
not curved-centerline length. Both the new opening normal and the frozen original
normal must give at most 20% growth. Surface travel can exceed 20% of axial depth
on an oblique/flaring neck, which is why the cut is measured rather than limiting
its raw shift parameter alone. Existing crypt/assembly QC limits are unchanged.

Expanded computational collars apply only to changed cuts. Untouched crypts
retain their exact original cuts. `local_trials.json` records individual-cut
failures, including measured length violations; `trials.json` records partition,
origin and downstream QC attempts. Accepted archives additionally store all
per-crypt support configurations and baseline/refined length measurements for
replay. The length limit applies to source cuts; the subsequent coefficient fit
and host-owned-rim assembly have their own fidelity checks and reported movement.

The shared `plotting.organoid_morphology.boundary_refinement_viewer` supplies the
interactive panel used by both refinement notebooks. Historical notebooks check
source hashes strictly and disclose code differences when showing cached runs;
this does not relabel those historical results as newly recomputed results.

## Consolidated joint learning export

`exports/organoid_morphology/joint_v1/` combines all 848 accepted complete
organoids (809 original fits, 39 rescued cuts), with 1,765 linked crypts. Inspect
`notebooks/organoid_morphology/05_joint_export.ipynb`. Source component targets
remain separate from the stitched mesh; original biological memberships remain
frozen. The source cell table's `cell_index` is explicitly mapped to renumbered
graph nodes and checked against projected vertex IDs and lineage labels.

```bash
python scripts/organoid_morphology/export_joint_organoids.py --workers 4
python scripts/organoid_morphology/export_joint_variants.py --workers 4
```

The export contains `samples.csv`, `crypts.csv`, `cell_memberships.csv`, per-case
coefficient archives, observed rim contours, parent surface moments/quadrature,
and file hashes. Crypt conditions are own bottom-75% composition plus K; villus
conditions are all organoid cells plus K. No cell count or lineage is recalculated
from a technical cut. `joint_boundary_variants_v1/` contains validation-only
small offsets/tilts, explicit fit failures, and recomputed geometric origins.

`transforms.py` provides common harmonic quadrature, rigid harmonic rotation,
principal-frame ambiguity flags, and reversible attachment packing. Crypt phase
rotation updates its physical frame so relative orientation is not lost.
`measurements.py` provides fast full-field villus descriptors; they describe
smooth completion as well as observed tissue and are labelled accordingly.
Learning preprocessing, all CVAEs and generation analysis live in sibling
CryptEncoding (`notebooks/joint_organoid/`, `reports/joint_organoid/report.html`).

The reusable `plotting.organoid_morphology.component_meshes`,
`plot_component_comparison` and `interactive_components` inspect any supplied
component set. Failed assembly is shown explicitly as unjoined components;
that fallback is never counted as a valid whole organoid.
