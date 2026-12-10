# Crypt morphology

Reusable geometry and cell-condition export for the physical crypt CVAE in the
sibling CryptEncoding project. This package does not train neural encoders.

## Active representation

The corrected source is the smoothed HKS cap export at
`../NicoleData/CryptCaps/degree_16_smoothed_repaired`. The original
`degree_16_smoothed` version is preserved for existing trained models and comparisons.
Positive radial representations in
`radial_v1` reference these source cap NPZs by relative path and hash; both are
required. Body degree 16 gives 169 log-radius coefficients. Opening Fourier order
8 gives 17 log angular-opening coefficients. Physical size and pose are retained
separately. The opening-centered nearest-feasible origin policy is fixed across
crypts. Optional scalar fields retain channel metadata and missingness.

```python
from organograph.crypt_morphology.radial_export import radial_source_path
from organograph.crypt_morphology.radial_representation import load_radial_representation, reconstruct_radial
from organograph.crypt_morphology.radial_metrics import load_export_patch, reconstruction_metrics

path = '/path/to/radial_v1/samples/FAMILY/baseline.npz'
rep = load_radial_representation(path)
vertices, faces = reconstruct_radial(rep)  # original physical size and pose
patch, distance, metadata = load_export_patch(radial_source_path(path, verify=True))
```

The radial manifest preserves attempts, failures and explicit exclusions. The
current fidelity limits are 2% symmetric surface RMS and 5% rim RMS, relative to
source RMS radius, plus mesh checks. An accepted baseline is required for a
family's training eligibility. These are representation-fidelity limits, not
biological shape thresholds.

## Reusable responsibilities

- `patches`, `boundaries`, `tilts`, `smoothing`: source geometry and opening families.
- `basis`, `parameterization`, `representation`, `alignment`: shared cap basis and XYZ export machinery.
- `radial`, `radial_representation`: radial validity, fitting and physical reconstruction.
- `radial_alignment`: joint body/opening azimuthal alignment, extracted from the origin experiment.
- `radial_metrics`: source loading, surface/rim fidelity and unchanged-core comparisons.
- `radial_curvature`: differentiable physical mean/Gaussian curvature of the continuous radial fit (optional PyTorch).
- `mesh_quality`: mesh diagnostics, including intersections without an rtree dependency.
- `mesh_repair`, `mesh_repair_export`, `mesh_repair_validation`: conservative parent-mesh edge flips, versioned corrected VTPs and complete post-repair audits.
- `morphometrics`: five compact descriptors and separate area/volume/closure audit values.
- `fields`, `export`, `radial_export`: geometry/scalar interchange and provenance.
- `conditions`: lineage-condition sidecars using original projected mesh vertex IDs.

Plotting remains in `organograph.plotting`. General geometry routines retain
reversible size normalization for compatibility; the active CryptEncoding
workflow uses physical units only.

## Cell conditions

`organograph.graph.lineages` defines shared markers and ordered exclusivity.
Cyclin A/Cyclin D/KI67 are combined into KI67 by OR; panel-specific markers are
removed. Rules suppress their key if any listed blocker is currently positive.
The next rule sees the updated flags. Unassigned is a category, so every cell
has exactly one assignment. Rule order is stored explicitly in export metadata.

Conditions use stored graph `markers_bin`, after existing graph-level cleaning.
`proj_vertex` membership in `selected_source_vertex_ids` identifies the original
HKS crypt's cells. One cell is one contribution, even if several nuclei project
to one vertex. These family conditions remain fixed across technical variants.
Separate `cut_*` columns describe original vertices retained by each smoothed
cut; interpolated vertices are never counted as cells. Empty families are kept
with NaN fractions and `condition_valid=False`, not mislabeled as unassigned.

Source mesh paths and vertex bounds are verified. Stored graphs lack historical
geometry hashes, so export does not claim a historical mesh-hash verification.
Graph hashes and marker-cleaning metadata are recorded with the condition table.
For repaired meshes, export additionally verifies the original file fingerprint,
corrected geometry fingerprint, and identical original/corrected vertex arrays
before accepting the stored graph projections. Face attributes and point normals
are invalidated when necessary; vertex stain data are preserved.

## Repair policy

Run `scripts/crypt_morphology/repair_crypt_meshes.py` to audit all parent meshes in
the original selection, including organoids with rejected crypt representations.
The same repair applies to all crypts and boundary variants from a parent. No
vertex is moved or reindexed; local edge flips replace two triangles at a time.
The detector requires poor triangle quality, a small area relative to neighboring
faces, and a strongly inconsistent normal. Thin planar triangles and resolved
creases are retained. Replacement quality, orientation, sampled surface distance,
local area change and intersections are checked before acceptance.

The audit keeps unresolved configurations for source review, rather than removing
faces, changing anatomy, or excluding crypts. Successful source repairs trigger
refitting of the affected cap and radial representations. The existing strict
radial-validity tests and opening-centered origin policy remain in force; no
triangle constraints are silently ignored when choosing origins.

## Inspection and checks

Active notebooks: `06_export_inspection`, `07_boundary_smoothing`,
`08_compact_shape_parameters`, `09_radial_curvature`, and
`10_expanded_shape_descriptors` in
`notebooks/crypt_morphology`. They read the
geometry exports directly rather than depending on a training experiment.

## Differentiable radial curvature

Import `RadialCurvature` and `curvature_mse` explicitly from
`organograph.crypt_morphology.radial_curvature`. PyTorch is not imported by the
package's geometry-only entry point. `RadialCurvature.from_spec(radial_spec)`
accepts the physical `positive_radial_v1` specification from CryptEncoding's
prepared data. Inputs are **packed radial parameters**, not the metric-weighted
features: body log-radius coefficients, opening Fourier coefficients, then
`log(physical_size / global_scale)`. Move the operator to the input dtype/device.

The operator differentiates the body basis **and the angular opening warp**,
then uses the first/second fundamental forms. It returns mean curvature H
(positive on an outward sphere), Gaussian curvature K, physical area weights,
vertices, normals and pointwise validity. H and K have inverse-length and
inverse-length-squared units. Targets should be evaluated once from the fitted
radial parameters and cached. `curvature_mse` uses detached target area weights
and fields; its H/K scales should be fixed training-set quantities. An optional
target-defined rim taper can modify those weights. Predictions with invalid
geometry must not be silently dropped from the loss.

The default integration grid uses 24 Gauss-Legendre rings × 96 sectors. It
avoids the exact pole and cut edge; custom points can include the rim, but must
exclude the pole. Custom-point `area_weights` are only area Jacobians, **not
integration weights**. The existing opening warp is generally C1 but not C2 at
the pole, so a unique curvature there does not always exist. The implementation
leaves the representation unchanged and does not fill that value artificially.
The executed notebook documents this limitation, quadrature convergence,
coefficient-gradient checks and CPU/GPU timings. No curvature-regularized VAE
has been trained by this validation.

```bash
python -m pytest tests/crypt_morphology tests/test_crypt_morphometrics.py tests/test_lineages.py -q
```

The standalone radial reconstruction/origin experiment runners and older
exploratory notebooks were retired after extracting their reusable functions.
Their pre-cleanup source, executed notebooks and final summaries are preserved in
`../CryptEncoding/archive/pre_cvae_20261119.tar.gz`. Archived results retain their
original experiment definitions and are not new CVAE results.

All crypt export scripts and active inspection notebooks now default to the repaired
version via `dataset_paths.default_cap_dataset()`. CryptEncoding uses separate
repaired prepared arrays, PCA baselines and neural experiment folders. Historical
results and the repair pipeline’s original source remain available explicitly.

### Spatial cell-lineage sidecars

`lineage_fields.py` transfers harmonized Voronoi lineage probabilities through
saved parent-mesh interpolation maps to the repaired smoothed source patch, then
samples the native radial cap. `scripts/crypt_morphology/export_lineage_fields.py`
writes `lineage_fields_v1` beside the current repaired cap/radial data. This is a
representation/export utility; training alignment and field-conditioned models
remain in CryptEncoding. See the export scripts README for the grid, provenance,
missing-data policy and relationship to original HKS cell-count membership.

## Expanded exploratory shape descriptors

`shape_descriptors.py` provides 20 candidate descriptors in `DESCRIPTORS`.
The existing five-item `morphometrics.FEATURES` registry and model inputs are
unchanged. Instantiate `RadialShapeMeasurements` once and call
`values, audit, profiles = operator.measure(radial_representation)` for each
physical radial fit. `mesh_shape_descriptors` also accepts an open mesh and its
ordered rim; analytic mean curvature must be supplied separately if curvature
roughness is required. Timings are returned in `audit['timing_ms']`.

The added measures describe opening ellipticity and nonplanarity, depth relative
to opening diameter, section widths and aspect ratios, lateral offset, centroid
trajectory bending/tortuosity proxies, and surface/curvature roughness. Sections
use **s=0 at the deepest projected membrane point, s=1 at the fitted opening
plane**. This is opening-normal projected depth, not cap angle, HKS distance, or
centerline arc length. The dataset study uses opening-parallel planes at
s=0.1,...,0.9 plus 1/3 and 2/3. Section radii are area-equivalent; aspect ratios
come from exact filled-polygon moments rather than iterative ellipse fits.
Oblique sections can exaggerate widths in bent crypts. Centroid proxies are not
anatomical skeleton measurements.

Nonplanar openings are closed temporarily using the same virtual fan/ear closure
as the compact volume calculation. The proportion of each section's contour on
that closure is recorded; the source membrane is never modified. Multiple loops
or failed sections remain explicit missing values. Body/opening radius and peak
position are candidate bud-versus-bulge descriptors, not validated classifiers.
Body/neck-band radius is at least one by construction, so one is not a useful
classification threshold for that measure.

Roughness uses the intrinsic filter `(I-S)^2`, where
`S=(M+ell^2 L)^-1 M`, with cotangent stiffness L, lumped area M and
`ell=0.2*surface_RMS_size`. A geodesic rim taper extends 0.6 RMS units. The
roughness integration excludes the pole; filtering analytic H requires filling
its undefined pole from the first ring, which can still influence neighbors.
Neither roughness quantity is pure wrinkle amplitude: broad shape and boundary
effects remain. The executed resolution check shows material sampling dependence
of surface roughness, so it remains an exploratory descriptor.

`shape_descriptor_study.py` measures accepted baseline crypts without requiring
cell-condition availability. It stores provenance, source exclusions, missing
values, raw and standardized covariance/correlations, shared-stage timings,
synthetic checks and a small resolution audit. See the executed notebook
`notebooks/crypt_morphology/10_expanded_shape_descriptors.ipynb` and the export
scripts README for the runner. Plot functions live in
`organograph.plotting.shape_descriptors`.

### Cross-sectional elliptical unevenness

`elliptical_unevenness.py` provides a position-based candidate for circumferential
lumpiness. `contour_ellipse_deviation(xy)` uses the filled polygon's area centroid
and covariance to construct a reference ellipse, with semiaxes `2*sqrt(eigenvalues)`.
Its score is the arclength-weighted RMS of `sqrt((x/a)^2 + (y/b)^2) - 1`, integrated
on each polygon edge with four-point Gaussian quadrature. It is a fractional
radial residual, not an orthogonal-distance fit. Vertex density is not a weight.

`RadialUnevennessMeasurements().measure(rep)` returns metrics, section records and
optional plotting contours. It caches the degree-16 body basis and connectivity;
there is no curvature or diffusion calculation. Sections are opening-parallel at
`s=0.1,...,0.9`, with `s=0` deep and `s=1` opening, and prior weights `sin(pi*s)^2`.
The combined score is a weighted RMS. Open/multiple contours are excluded without
virtual closure. A finite score requires at least five sections and 80% of the
planned section weight. Coverage and every exclusion remain explicit.

The executed `11_elliptical_unevenness.ipynb` checks ellipse/lean/bend controls,
increasing lobes, axial ripples, nonplanar rims, full-cohort resolution changes,
64 predetermined cases at a third resolution, timings and correlations with the
user-selected nine descriptors. The score converges well on these checks, but
axial rings with elliptical sections remain invisible and oblique cuts can add
a bending bias. It describes non-ellipticity, not all forms of surface roughness.
The earlier candidate study does not alter trained models. Plot functions are in
`organograph.plotting.elliptical_unevenness`.

### Selected descriptors and depth-cropped cell conditions

`selected_morphometrics.py` exposes the ten descriptors selected for current
CryptEncoding experiments: elongation, global flatness, hemisphere compactness,
transverse RMS size, opening aspect ratio, body/opening radius, widest position,
lateral offset, centroid bending and elliptical unevenness. Its transforms
retain legitimate zero offsets/bending; unavailable sections remain missing per
descriptor. The original five-descriptor module remains for historical readers.

`condition_policy.py` defines the active learning policy: at least ten cells in
the original HKS crypt, whole-crypt cell count as input, and composition computed
only from cells at projected physical depth s <= 0.75 (s=0 deep, s=1 opening).
`depth_conditions.py` reconstructs the baseline radial mesh in its original
physical frame and locates original cell projections relative to its fitted
opening plane. This is not an angular cap-coordinate cutoff. Cells beyond the
fitted deep end retain negative s and are included. Empty bottom-region
populations are excluded explicitly.

The exporter reuses audited lineage identities and projected vertex IDs from
`cell_spatial_v1`, preserving multiple cells at the same vertex. Conditions and
the depth mask are frozen on the baseline across technical cut variants. The
`conditions_depth75_v1` sidecar stores original counts/fractions as well as
cropped counts/fractions, per-cell masks and source hashes. Raw whole-crypt cell
graphs and fields remain intact; CryptEncoding uses the new global composition
channels. Lineage enrichment is a training-reference analysis transform in
CryptEncoding, not a source-export or model-input transform.

### Curvature at projected cells

`cell_curvature.sample_cell_curvature(rep, theta_phi)` samples analytic mean and
Gaussian curvature of a native radial fit at the stored projected-cell cap
coordinates. It returns physical H and K, size-normalized H*R and K*R^2 using
the radial frame's surface RMS scale R, and per-cell validity/reason fields.
Convex outward spheres have positive H. The default five-degree pole/rim margin
avoids the potentially nonsmooth pole and unstable boundary estimates; excluded
points stay NaN. No interpolation, lineage-dependent fit, or implicit clipping
is performed. Duplicate projected cells remain separate records.

The physical bottom-75% depth mask is separate from this angular validity mask.
The helper has no lineage-statistics or model-training dependencies beyond the
existing PyTorch curvature operator. The frozen-model lineage study in sibling
CryptEncoding notebook `11_lineage_structure.ipynb` verifies source hashes,
matches cells within crypt and depth, averages contrasts per crypt and reports
whole-organoid bootstrap intervals. It measures the fitted basal surface, not
cell-apical geometry or causal curvature generation. Tests check scale
conventions, duplicate points and explicit angular exclusions.
