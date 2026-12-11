# Bcat surface analysis

Six notebooks collect the Bcat work for A06_25, A06_31 and A06_61. Use the
**SphericalHarmonics** kernel. Each notebook finds the project root automatically,
including when launched from this subfolder.

| Notebook | Contents |
| --- | --- |
| [01 · Raw data and mesh alignment](01_raw_data_and_alignment.ipynb) | TIFF metadata, Bcat/DAPI slice viewers, supplied organoid labels, and mesh intersections for alignment checks. |
| [02 · Surface projection](02_surface_projection.ipynb) | Cached inward-normal profiles, interactive depth selection, and the preferred fixed **3–5 µm mean** exports for all three organoids. |
| [03 · Nuclei alignment and projection comparison](03_projection_method_comparison.ipynb) | Toggle normal-based versus distance-based Bcat projection while keeping projected nuclei fixed; both fields use the same local-contrast settings and display scale. |
| [04 · Local background and contrast preparation](04_local_contrast_preparation.ipynb) | Continuous gain above the estimated local background, linked inspection controls, diagnostics and exports; optional local binarization at the end. |
| [05 · Cell polygons and projected nuclei](05_cell_boundary_fitting.ipynb) | Straight-edge fitting and split/merge polygons with projected nuclei colored by distance; 14 default views. Slow anomaly refinement is optional and disabled by default. |
| [06 · Depth-based corrections to nucleus projections](06_nucleus_depth_correction.ipynb) | Independent, lightweight experiment: follow local Bcat texture across cached depth layers and compare original/corrected nuclei on the processed field. Permissive defaults allow shifts up to 5 µm. No polygon inputs. |

The workflow is **01 → 02 → 04 → 03 → 05**. Notebook 05 now reuses notebook
03's nucleus-projection caches for its overlay. The method-comparison views in
03 remain optional for interpretation. Notebook 03 consumes notebook 04's
processed normal field and prepares the corresponding distance-based field.
Notebook 05 exposes the initialization, straight-edge fit and topology changes
separately, without applying Voronoi fallback. Existing caches allow notebook 04 to run directly; run notebook 02 first if the fixed-band caches are missing.
Live controls need a running kernel.

The preferred settings remain fixed 3–5 µm inward-normal mean intensity,
followed by continuous local contrast gain. Projection and contrast viewers retain
the original per-organoid display limits. Notebook 04 applies gain above the
estimated background while preserving values at or below it, and exports both
original and adjusted intensities. Its optional binary comparison uses the original
means and does not change gain results.

Notebook 03 reuses the graph pipeline's nuclei projection on the original mesh,
then maps the assigned vertices exactly into the subdivided Bcat mesh. It loads
the continuous `equalized` field exported by notebook 04. Nuclei use the matching
20250929 cell table and configured coordinates. The default 20 µm cutoff matches
the graph pipeline's 2 normalized units; rejected nuclei are reported in the
summary and exports. Set `MAX_PROJECTION_DISTANCE_UM=None` to inspect all nuclei.
Point colors report the distance to the final assigned vertex, including any
duplicate-resolution shift, with one shared distance scale across organoids.

In notebook 03, the method toggle changes **Bcat**, keeping nuclei positions and
distance colors fixed. Both methods use mean intensity over 3–5 µm. The distance
method assigns raw voxels to their nearest Bcat mesh vertex; its own local
background is estimated using notebook 04's settings and the same target contrast.
The widget preserves camera, point size and visibility. Standalone HTMLs also
include method buttons. The normal view exactly reuses notebook 04's result.

Raw data, meshes, numerical implementations, and existing export directories are
retained. In particular:

- `exports/bcat_surface_projection/`: reusable normal profiles and layer viewers.
- `exports/bcat_fixed_band_projection/`: the shared means produced by notebook 02.
- `exports/bcat_contrast_equalization/`: continuous fields and viewers from notebook 04.
- `exports/bcat_nuclei_alignment/`: projected nuclei, source identities, distance summaries and HTML overlays from the original alignment workflow, now retained in notebook 03.
- `exports/bcat_boundary_fitting/`: preserved first-attempt mesh-label fitting and Voronoi-hybrid exports.
- `exports/bcat_polygon_fitting/`: preserved two-stage Bcat-only fitting, exact shared surface curves, junction cycles, side counts, split/merge decisions and standalone 14-stage viewers.
- `exports/bcat_anomaly_refinement/`: preserved optional three-stage Bcat fitting, local anomaly diagnostics, weak-edge/junction candidates, corrections and standalone 20-stage viewers.
- `exports/bcat_nucleus_drift/`: small correction arrays and per-nucleus decisions from notebook 06; no duplicated volume or mesh caches.
- `exports/bcat_polygon_nuclei/`: current polygon stages with fixed projected nuclei, projection-distance colors, overlay controls and provenance.
- `exports/bcat_projection_alignment/`: distance-based means, matched contrast processing, and the nucleus-overlay comparisons from notebook 03.
- `exports/bcat_projection_comparison/`: voxel/normal atlas comparisons.
- `exports/bcat_signal_{normal,voxel}_projection/`: earlier signal-start experiments.
- `exports/bcat_local_binarization/`: local statistics and optional binary exports.

Large duplicate mesh figures are optional in notebook 04; its organoid dropdown
and exported HTMLs cover all three organs. Notebook 05 also uses one linked
viewer; duplicate final meshes are optional.
Physical depths still use the provisional voxel calibration discussed in notebook 01.

## Earlier notebooks

The seven original notebooks, **including saved outputs**, are preserved byte for
byte in [the pre-consolidation ZIP archive](../../exports/bcat_notebook_archive/2026-12-11_before_consolidation.zip).
The [consolidation manifest](../../exports/bcat_notebook_archive/consolidation_manifest.json)
records checksums and the mapping below. These are local artifacts in the ignored
`exports/` folder; they are not included in Git.

| Former notebook | Current location |
| --- | --- |
| `inspect_bcat_field.ipynb` | 01 |
| `project_bcat_to_surface.ipynb` | 02 |
| `compare_bcat_projection_methods.ipynb` | Archive; notebook 03 now compares Bcat fields with fixed nuclei |
| `project_bcat_signal_started_normals.ipynb` | Archive |
| `project_bcat_signal_started_voxels.ipynb` | Archive |
| `binarize_bcat_surface.ipynb` | Fixed-band generation in 02; optional threshold widget and selection export in 04 |
| `equalize_bcat_surface_contrast.ipynb` | 04 |

The full parameter-editing and recomputation workflows for the superseded
signal-start experiments remain in the archived originals; their numerical APIs
remain in `organograph.projection.normal_signal` and `organograph.projection.voxel`.
To reproduce those earlier runs, extract the relevant original from the ZIP into
the project and select the SphericalHarmonics kernel.

Before replacing notebook 03's atlas/patch content with the nuclei-alignment
workflow, both that notebook and notebook 05 were preserved with their outputs in
[this additional archive](../../exports/bcat_notebook_archive/2026-12-11_before_alignment_comparison.zip).
The old atlas and signal-start reference sections can be recovered from the archive.
The original alignment-only notebook 05 was also preserved before fitting in
[its own archive](../../exports/bcat_notebook_archive/2026-12-11_before_boundary_fitting.zip).

## Straight polygons and local topology fitting

Notebook 05 reuses the unchanged 3–5 µm normal mean and continuous contrast gain.
Its first stage keeps the initial cell connectivity and optimizes shared junction
positions. Edges have only two adjustable endpoints: each is a straight line in
an injective local tangent chart, lifted exactly through the original mesh
triangles. These curves accommodate surface curvature; they are local normal
sections rather than exact global geodesics. Displayed lines have a tiny offset
for visibility, while numerical exports remain on the mesh.

The second stage proposes splitting high-degree/oversized patches and merging
weak subdivisions beside small or low-degree patches. It updates all incident
cell cycles, counts true junction-to-junction sides, and compares locally refitted
explanations. New split children must have 5–7 sides and broad plausible areas;
changes cannot push an already compliant neighbour outside that interval.
Unsupported added boundaries carry a cost. Visible surrounding structure and
raw signal quality are required, and unresolved cases remain visible.

Use viewer stages **8 → 9 → 10 → 11** to compare the previous mesh-label fit,
straight edges before endpoint fitting, the fitted straight network, and the
split/merge result. Stages 12–14 expose side counts, added/removed edges and
remaining problematic polygons. Controls preserve the camera across all three
organoids. The first code cell exposes all three sets of fitting parameters; run all
cells in SphericalHarmonics. Full numerical stages and standalone HTML viewers
are now exported under `exports/bcat_polygon_nuclei/`; previous results remain in `exports/bcat_polygon_fitting/` and `exports/bcat_anomaly_refinement/`.

There is **no Voronoi replacement or nucleus-guided fitting** in the current notebook.
Projected nuclei are displayed on all stages as an overlay; assignment to patches is deferred.
The prior hybrid API and exports are retained for the eventual fallback stage.
The previous notebook and saved outputs are preserved in
[the archive before straight-edge fitting](../../exports/bcat_notebook_archive/2026-12-11_before_straight_polygon_fitting.zip).

These are provisional Bcat patches, not nucleus-associated cells. The exported
`tangent_area_um2` is an approximate projected area used only by the shape prior,
not a measured curved surface area. Exact region clipping and cell-area
measurements are deferred until the network fit is satisfactory. Confidence is
not calibrated, the search is local, and chart/geometry or side-count failures
are reported instead of hidden by fallback geometry.


## Local anomaly review

The third fitting stage is **disabled by default** (`RUN_ANOMALY_REFINEMENT=False`).
The user has sidelined it because nearby wrong edges can require coordinated
changes and the current search is slow. It remains available as an experiment.
When enabled, it uses three inspection triggers: an edge at least 1.8×
the median of its surrounding edges and longer than all of them; a cell at least
1.6× its neighbours' median area; or a polygon aspect ratio at least 2.2.
Neighbour area comparisons require three neighbours. Aspect ratios use the
area moments of the filled tangent polygon, so adding collinear corners does
not change the estimate. These are geometric review cues, not error labels.

The search ranks possible weak junctions along and beside existing edges, then
tests short dividers at off-centre positions. Replacing a suspect edge through
merge-and-resplit is tried before adding cells. Candidate junctions can start up
to 2.4 µm from the old edge, allowing a missed bend to reappear. Both children
must have 5–7 sides; compliant neighbours must remain compliant. Every accepted
hypothesis must show an interior ridge above its immediate flanking background,
adequate raw signal quality, and junction-arm evidence. Bright endpoints are
excluded from the ridge test. Large or elongated cells without supported
internal structure are retained.

Use **11 → 15–17 → 18–20**: prior result, flagged edges/cells, fitted candidates,
refined result, changed boundaries, and remaining anomalies. Candidate view 17
collects tested alternatives across rounds; overlapping lines there do not form
a simultaneous network. The first code cell exposes thresholds and search
limits. Tables separate the evidence/base-model and local-shape score changes.
Counts of flagged cells can rise when neighbourhoods change; they are not an
accuracy measure. The search remains bounded and some targets are deferred.

Exports retain `final_*` for the previous split/merge stage and `refined_*` for
the third-stage result. Anomaly CSVs include before/after local ratios, every
screened site pair, decisions and deferred targets. A separate NPZ links fitted
candidate curves to proposal IDs. The earlier notebook, including its outputs,
is preserved in [the archive before local review](../../exports/bcat_notebook_archive/2026-12-11_before_local_anomaly_refinement.zip).

The earlier all-three run **with optional refinement enabled** takes about ten minutes; the added review stage takes
about 73/209/173 seconds for A06_25/31/61. It accepts 12/45/34 local corrections
(1/9/6 splits and 11/36/28 reconnections). These are model decisions, not verified
biological corrections. The summary and remaining-anomaly view retain the cases
that still need inspection.


## Projected nuclei on the polygon fit

Notebook 05 now opens at stage **11 · After split/merge proposals**, with nuclei
at the exact mesh vertices assigned in notebook 03. Point colors show the
physical distance from each original nucleus to its assigned vertex, including
any duplicate-resolution move. The common distance scale is **0–20 µm** for
these data; it is computed across all three organoids. Nuclei rejected by the
existing projection are excluded and counted in the summary (0/14/25 for
A06_25/31/61; 349/1028/930 points are displayed).

Use **Show projected nuclei** and **Point size** to control the overlay. Camera,
point size and visibility persist across stages and organoids. Hover a point
for its cell ID, assigned vertex and distance. The Bcat display limits remain
unchanged. Standalone HTMLs include the same overlay controls. Mesh identity,
source-field identity and point distances are checked before display.

The default run skips anomaly refinement and offers stages 1–14. Setting
`RUN_ANOMALY_REFINEMENT=True` restores the experiment and stages 15–20. Nuclei
are not assigned to Bcat patches or used to change boundaries yet. Existing
refinement outputs remain available, and the previous notebook with outputs is
saved in [the archive before adding the overlay](../../exports/bcat_notebook_archive/2026-12-11_before_polygon_nuclei_overlay.zip).

With refinement disabled, the full notebook currently executes in about **2½ minutes** for all three organoids.


## Lightweight nucleus depth correction

Notebook **06** is independent of polygon fitting. It uses the existing 0–20 µm
normal-profile cache and notebook 03's nucleus projections. It estimates local
translations of the local Bcat texture from each nucleus's estimated depth to
the 3–5 µm band, with background subtraction and normalized correlation.
Nothing is fitted to polygon centers or boundaries. The measured 3D nuclei and
original projection arrays are preserved.

The defaults have been relaxed: corrections can reach **5 µm**, with at most
**2 µm per depth step** and a 0.5 µm search grid. The former blanket exclusion
below 6 µm is removed: track from either side of the target, except within
0.5 µm of its 4 µm center. Individual folded/compressed samples are masked;
a few bad triangles no longer veto a whole neighbourhood. Matching requires
60% valid overlap in the actual patch, rather than 90% coverage of the entire
expanded search window. Depth bands are clipped to cached observations.

Correlation ≥0.4, peak margin ≥0.002, relative texture ≥0.015, return-path error
≤1.5 µm, patch-size sensitivity ≤2 µm and tangent residual ≤5 µm replace the
stricter checks. The extra improvement-over-zero gate is disabled. Duplicate-
resolved positions can be corrected; the near-collision radius is reduced to
0.4 µm. All thresholds are exposed in the notebook's first code cell. Invalid
surface positions and missing observations still cannot produce a correction.
Corrected points lie on the original mesh triangles without vertex snapping.

The single viewer offers **Original**, **Corrected**, and **Both + shifts**.
In the combined view, open markers identify original positions of moved nuclei
and magenta paths show applied shifts. Point colors retain original projection
distance, with one 0–20 µm scale. Hover for decisions and match diagnostics.
Scores are not calibrated confidence estimates; the local texture may represent
more than one cell, so biological improvements still need visual assessment.

The permissive all-three run takes about **30 seconds**, including notebook
setup; correction calculations take about **27 seconds** total. It accepts
**256/654/480** shifts for A06_25/31/61 (previously 8/44/24), with median shifts
1.12/1.12/1.00 µm and maximum shifts 4.72/4.96/4.96 µm. These are exploratory
proposals, not verified improvements in cell alignment. Most unchanged nuclei
have negligible estimated drift or are within 0.5 µm of the target depth.

Results are cached, and HTML export is off by default. The notebook reads no
TIFFs, performs no polygon fitting, and runs only focused identity/unchanged-point/
displacement checks. Three focused tests pass, including shallow transport,
corrections beyond the old 2 µm cap, partial geometry masking and blank/missing
signal abstention. No broad fitting test suite is run.
