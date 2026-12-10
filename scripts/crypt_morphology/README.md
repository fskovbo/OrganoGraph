# Crypt geometry and condition exports

Run these entry points in `organoid-gnn`. Reusable implementations live in
`organograph.crypt_morphology`; cell classification is in `organograph.graph.lineages`.

## Corrected mesh dataset

```bash
python scripts/crypt_morphology/repair_crypt_meshes.py --workers 8
python scripts/crypt_morphology/repair_crypt_meshes.py --stage verify --workers 8
```

This audits every parent mesh in the existing HKS export selection and writes
`../NicoleData/CryptCaps/degree_16_smoothed_repaired`. Originals and the previous
`degree_16_smoothed` dataset remain unchanged. Tiny, skinny faces with anomalous
normals are repaired by conservative local edge flips. Vertex positions and IDs
are preserved, so HKS membership, projected cells and vertex stain values remain
valid. Replacements must improve quality/orientation, stay close to the original
surface, and pass local intersection checks. Complex candidates that fail these
checks remain explicitly logged; the pipeline never creates a blacklist.

Affected organoids' crypt families are rebuilt, including all smoothed offset and
tilt cuts, cap coefficients, radial sidecars and cell conditions. Unaffected
representations are copied after provenance checks. `--stage` also accepts
`meshes`, `caps`, `radial`, and `conditions`; stages resume their own completed
results. Use the same source and output paths when resuming.

`mesh_repairs/manifest.csv` and per-organoid receipts record every inspected mesh
and edge flip. `unresolved_candidates.csv`, `crypt_patch_audit.csv`,
`flagged_training_cuts.csv`, `baseline_comparison.csv` and `validation.json` record
the full post-repair audit. The corrected learning input is
`degree_16_smoothed_repaired/radial_v1`, with its sibling `conditions_v1` and cap
samples. CryptEncoding now prepares `artifacts/datasets/physical_repaired_v1` and writes
benchmarks/experiments to separate `*_repaired_v1` folders. Historical model
weights and results remain unchanged and must not be mixed with this version.

## Active export entry points

```bash
python scripts/crypt_morphology/export_crypt_caps.py --workers 6
python scripts/crypt_morphology/export_radial_caps.py --workers 12
python scripts/crypt_morphology/summarize_radial_export.py
python scripts/crypt_morphology/export_cell_conditions.py
```

All individual entry points default to the repaired export. The cap exporter
automatically uses its audited `mesh_repairs/mesh_overrides.json`; `--mesh-overrides`
allows an explicit alternative repair map. Completed exports are checked and reused
without rewriting manifests or invalidating dependent sidecars. For changed
configurations use a new `--output`. The repair pipeline intentionally retains the
old dataset as its migration input and before/after audit reference.

The cap exporter uses HKS segmentations for batches 20250929/20251201, day >=3.5,
and existing exclusions. Its default is `NicoleData/CryptCaps/degree_16_smoothed_repaired`.
It retains smoothed source meshes, original vertex/face IDs and parent-mesh
interpolation metadata. Offset and geometric-tilt variants are technical repeats.
The tilt is relative to a fitted rim plane; before smoothing, zero tilt preserves
the original nonplanar rim. Invalid cuts are rejected and recorded.

The radial exporter writes `radial_v1` alongside the source cap export. It uses
body degree 16, opening order 8 and a fixed opening-centered origin policy.
Source meshes are referenced, not duplicated. Optional surface scalar fields
are refitted in the radial basis. Fidelity limits and blacklists are explicit in
the manifest; an exclusion is not automatically a segmentation-error diagnosis.

The condition exporter writes `conditions_v1/conditions.csv`, `settings.json`
and `complete.json`. It combines proliferation markers, drops nonshared markers,
and applies sequential, ordered exclusivity. The eight fractions include
unassigned and sum to one for nonempty crypts. `n_cells` counts graph cells whose
projected vertex is in the original HKS membership. `cut_n_cells` and the other
`cut_*` columns describe each smoothed/augmented cut separately. Graph/source
paths, hashes, marker field and rule order are recorded. Empty crypts stay in the
audit with invalid conditions. Default marker field is processed `markers_bin`;
`--marker-field markers_bin_raw` is an explicit alternative requiring a new output.

Learning preparation and PCA references are now
`../CryptEncoding/scripts/prepare_dataset.py` and `fit_pca_baselines.py`.
Historical reconstruction/origin sweep drivers have been retired; the source
snapshot is `../CryptEncoding/archive/pre_cvae_20261119.tar.gz`.

## Curvature validation and timing

```bash
python scripts/crypt_morphology/check_radial_curvature.py --device cuda --compile
python scripts/crypt_morphology/check_radial_curvature.py --device cpu --stage benchmark
```

This checks the continuous radial fit used by the current prepared physical
dataset, without training a model or changing the export. The default input is
`../CryptEncoding/artifacts/datasets/physical_repaired_v1`; override with `--prepared`.
Results go to `exports/radial_curvature_repaired_v1`, inspected by
`notebooks/crypt_morphology/09_radial_curvature.ipynb`. `--stage validate` runs
only geometry/precision checks; `--stage compiled` refreshes compiled timings.
Timing includes forward/loss/backward where indicated, with targets and basis
matrices cached. Initialization, compilation, data loading and optimizer updates
are excluded from steady-state timings. Compilation first-call timings are
recorded separately and may benefit from the local compiler cache.

Active notebooks use the repaired export; pre-repair executed copies are retained
in `exports/pre_repair_notebooks/`. Neural training is owned by CryptEncoding and
was not relaunched as part of this dataset-default migration.

## Spatial lineage fields for conditional models

```bash
python scripts/crypt_morphology/export_lineage_fields.py
```

This adds `lineage_fields_v1` beside `radial_v1` in the repaired export. It stores
one baseline field per accepted crypt family in its native radial chart, with
12 equal-cap-area radial bins, 96 azimuthal bins and eight lineage-probability
channels. Four subpixels per bin reduce territory-edge aliasing. The cell graph's
Voronoi owners are mapped through original cell indices and the saved smoothed
patch barycentric maps. Unassigned is an observed lineage, not missing data.
Graph, ownership, source-cap and radial checksums plus projection/filling audits
are retained. A nonempty output is immutable; use a new `--output` to re-export.

CryptEncoding owns training-only angular alignment, channel standardization,
48-bin azimuthal resampling and field conditioning. Its script is
`../CryptEncoding/scripts/prepare_lineage_fields.py`. Baseline fields remain fixed
across technical boundary variants. Global cell-count fractions retain original
HKS membership, whereas surface territories may cross that boundary. The native
field itself is independent of the train/validation split; its later alignment
uses only the frozen training reference.

## Expanded morphology, covariance and timing

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python scripts/crypt_morphology/analyze_shape_descriptors.py --stage all
```

This measures 20 exploratory shape descriptors on all accepted repaired baseline
radial fits from 20250929/20251201, day >=3.5. It does not require cell conditions
and does not include technical boundary variants. The default output is
`exports/expanded_shape_repaired_v1`, inspected by
`notebooks/crypt_morphology/10_expanded_shape_descriptors.ipynb`. Use `--output`
for a different configuration, `--limit` for a pilot, or `--stage plot` to refresh
figures without recomputing geometry. Matching complete runs are reused.

`measurements.csv` retains all attempted crypts and partial results. The primary
`covariance.csv`, `pearson.csv` and `spearman.csv` use the same common complete
cases. Pairwise covariance/counts and per-dataset rank correlations are also
saved. `audit.csv` and `profiles.csv` disclose virtual-opening-closure involvement
and failed sections. `settings.json` records coordinate conventions, CPU/thread
settings and code hashes; `source_fingerprints.csv` records radial input hashes.
`timings.csv` separates loading, decoding and shared measurement stages.

The coordinate is s=0 deep and s=1 opening, using opening-normal projected depth.
Widths use opening-parallel sections and bending is a centroid-trajectory proxy.
The study includes synthetic examples and a fixed 12-case mesh-resolution check;
surface roughness currently has material resolution dependence. No model is
trained and the existing five-descriptor registry is unchanged.

## Elliptical unevenness checks

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python scripts/crypt_morphology/check_elliptical_unevenness.py
```

This checks the position-based cross-sectional ellipse residual on synthetic
controls and the same 2,242 accepted repaired baseline radial fits. Every crypt is
measured at 24×96 and 48×192; 64 predetermined cases also use 96×384. Synthetic
shapes additionally use 12×48. No source mesh, representation or model is changed.
Tables, per-section exclusion/coverage audits, fingerprints, timings and selected
visual examples go to `exports/elliptical_unevenness_repaired_v1`.

Use `notebooks/crypt_morphology/11_elliptical_unevenness.ipynb` for the executed
figures and interpretation. `--limit` and `--third-resolution-cases` allow a pilot;
choose a new `--output` when changing settings. The prior descriptor study is read
only to correlate with the selected nine quantities. Missing scores from low
section coverage remain missing and do not cause a source blacklist.

## Active learning conditions: minimum count and bottom-region composition

```bash
python scripts/crypt_morphology/export_depth_conditions.py
```

Run after the repaired radial, original cell-condition and cell-spatial exports.
The default destination is
`NicoleData/CryptCaps/degree_16_smoothed_repaired/conditions_depth75_v1`.
It retains whole-crypt counts, computes lineage composition from cells with
opening-normal depth s <= 0.75, and marks crypts with fewer than ten whole-crypt
cells or no bottom-region cells as ineligible. The baseline mask/conditions are
shared by all cut variants. `cell_depths.csv` records each projected cell and its
inclusion; `depth_audit.csv` records the fitted frame and source hashes.

This is the active condition source for all CryptEncoding experiment defaults.
`conditions_v1` and `cell_spatial_v1` remain immutable raw membership sources.
The existing shape-only geometry benchmark notebooks are historical full-mesh
cohort studies and do not train encoders or provide model condition inputs.
