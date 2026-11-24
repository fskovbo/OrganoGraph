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
`08_compact_shape_parameters`, and `09_radial_curvature` in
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
