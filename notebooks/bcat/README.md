# Bcat surface analysis

Thirteen notebooks collect the Bcat work for A06_25, A06_31 and A06_61. Use the
**SphericalHarmonics** kernel. Each notebook finds the project root automatically,
including when launched from this subfolder.

| Notebook | Contents |
| --- | --- |
| [01 · Raw data and mesh alignment](01_raw_data_and_alignment.ipynb) | TIFF metadata, Bcat/DAPI slice viewers, supplied organoid labels, and mesh intersections for alignment checks. |
| [02 · Surface projection](02_surface_projection.ipynb) | Cached inward-normal profiles, interactive depth selection, and the preferred fixed **3–5 µm mean** exports for all three organoids. |
| [03 · Nuclei alignment and projection comparison](03_projection_method_comparison.ipynb) | Toggle normal-based versus distance-based Bcat projection while keeping projected nuclei fixed; both fields use the same local-contrast settings and display scale. |
| [04 · Local background and contrast preparation](04_local_contrast_preparation.ipynb) | Continuous gain above the estimated local background, linked inspection controls, diagnostics and exports; optional local binarization at the end. |
| [05 · Cell polygons and projected nuclei](05_cell_boundary_fitting.ipynb) | Straight-edge fitting and split/merge polygons with projected nuclei colored by distance; 14 default views. Slow anomaly refinement is optional and disabled by default. |
| [06 · Depth-based corrections to nucleus projections](06_nucleus_depth_correction.ipynb) | Follow local Bcat texture toward the **2–4 µm** band, with 1 µm depth steps and a maximum correction of 10 µm. Compare original/corrected nuclei independently of polygon fitting. |
| [07 · Nucleus assignments and local patch refinement](07_nucleus_patch_assignment.ipynb) | Compare raw and corrected projections, lock safe assignments, split large conflicts and review empty fragments in seven Plotly stages. |
| [08 · Inspect short chains of nucleus reassignments](08_nucleus_assignment_cascades.ipynb) | Inspect proposed assignments across up to two shared edges on fixed Bcat polygons, starting just before notebook 07 changes boundaries. |
| [09 · Adaptive Bcat projection](09_adaptive_bcat_projection.ipynb) | Compare a fixed 3–5 µm mean, local contrast selection and ridge-guided selection using linked 3D views, a vertex depth inspector and area-weighted summaries. |
| [10 · Following tilted membranes](10_membrane_tracking.ipynb) | Compare straight and tracked projections for ridge-guided and fixed depths, inspect raw TIFF sections and export per-step XYZ directions. |
| [11 · Optimizing membrane projections](11_projection_optimization.ipynb) | Compare 57 settings and five controls, inspect gaps and isolated fragments on linked meshes, and review leave-one-organoid-out results. |
| [12 · Projecting nuclei along tracked membranes](12_membrane_nucleus_projection.ipynb) | Compare the original and texture-based nuclei with translation and affine fits using shallow tracks or successive layers. Inspect shifts and fixed polygon crossings on linked meshes. |
| [13 · Following nuclei through the cell interior](13_nucleus_path_refinement.ipynb) | Inspect five cumulative corrections to the layered affine projection with linked meshes, local Bcat sections, per-nucleus trajectories and stage comparisons. |

The workflow is **01 → 02 → 04 → 03 → 05**. Notebook 05 now reuses notebook
03's nucleus-projection caches for its overlay. The method-comparison views in
03 remain optional for interpretation. Notebook 03 consumes notebook 04's
processed normal field and prepares the corresponding distance-based field.
Notebook 05 exposes the initialization, straight-edge fit and topology changes
separately, without applying Voronoi fallback. Existing caches allow notebook 04 to run directly; run notebook 02 first if the fixed-band caches are missing.
Live controls need a running kernel.

For nucleus-guided refinement, run **06 → 07** after the polygon caches from 05
are available. Notebook 07 reuses both caches and does not rerun the global fit.

Notebook **09** is a separate experiment using only the normal profiles from
02 and the reference processing from 04. Run all cells for the live controls.
Choose an organoid and two fields, then click a surface vertex or enter its
ID in the depth inspector. The adaptive methods compare 2 µm bands with
starts from 1 to 6 µm, smooth the selected depths along the mesh and fall back
to the fixed mean where support is poor. The confidence scale is heuristic.
The [high-z preview of A06_31](../../exports/bcat_adaptive_projection/A06_31_high_z.png)
shows the fixed and ridge-guided results at the same intensity limits.

Notebook **10** opens with **Ridge · straight** beside **Ridge · tracked**.
Both use the exact start from 09 at each vertex. Optical flow aligns four
0.5 µm layers to the first layer. If tracking fails, the original ridge mean
is retained. Where 09 had to fall back to 3–5 µm, tracking is skipped.
The viewer distinguishes these two fallback cases and also offers the fixed
3–5 µm methods. Set `USE_RIDGE = False` for the fixed-only workflow using
the raw Bcat and label TIFFs and the caches from 02 and 04.
Click either mesh or enter a vertex ID to see a section through its track.
The [ridge example on A06_31](../../exports/bcat_ridge_tracking/day4p5_A06_31_section.png)
shows a deliberately bright, tilted membrane. Direction vectors follow the
trajectory inward. Estimated membrane normals have arbitrary sign and are
only supplied where there is local evidence for a bright line.

Notebook **11** compares notebook 10 with tracking before depth selection,
spatially coherent motion, reliable partial tracks and adaptive integration
thickness. Run all cells for the live controls. **Best pooled** uses a 4.8 µm
tracking patch. **Held-out choice** selects settings using the other two
organoids. The image metrics estimate boundary quality, with no polygon or
nucleus input. They cannot establish segmentation accuracy. **Show all trials**
exposes the full parameter search. The [change plot](../../exports/bcat_projection_study/changes.png)
shows the individual organoids against the notebook 10 reference.

For a cold run, prepare 02, 04, 09 and 10 first and make sure the raw TIFFs
are available. From the repository root in SphericalHarmonics, run
`python scripts/run_bcat_projection_study.py --workers 3` or set
`REBUILD = True` in notebook 11. The script reuses existing motion and
score caches. The default cached notebook needs only the finished models,
tables, manifest and the reference meshes in the notebook 10 exports.

Notebook **12** uses the pooled 4.8 µm tracking patch from 11. Keep the 11
flow and path caches, the normal profiles from 02, and the 03, 05 and 06
exports. Run all cells for the live [A06_31 comparison](../../exports/bcat_nucleus_motion/A06_31_comparison.png).
Pick a method on each side, choose **Different patch** and turn on
**05 polygons** to examine crossings. Click a nucleus to see all six results.
The [change plot](../../exports/bcat_nucleus_motion/changes.png) and
[comparison table](../../exports/bcat_nucleus_motion/comparison.csv) show
per-organoid results. The fixed polygons only enter evaluation and display.
Notebook 12 leaves the assignments and input data for 07 and 08 unchanged.

Notebook **13** starts from the saved layered affine positions in 12. It uses
the original Bcat and organoid-label TIFFs for extended motion and local
sections. Run all cells for the [paired viewer](../../exports/bcat_nucleus_paths/A06_31_comparison.png).
Pick a marker to see [its local sections](../../exports/bcat_nucleus_paths/A06_31_section.png)
and trajectory. Compare stages 3 and 4 to examine changes due to path
scoring. Choose **Right bright only** to review newly introduced overlaps
and **Pair under 1 µm** to inspect possible collisions. The
[stage totals](../../exports/bcat_nucleus_paths/pooled.csv) and
[per-organoid changes](../../exports/bcat_nucleus_paths/changes.png)
use the same 05 polygons throughout. Projection changes are experimental
and do not alter the assignments in 07 and 08.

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
- `exports/bcat_nucleus_assignment/` holds the earlier corrected-only assignments and standalone viewers.
- `exports/bcat_nucleus_refinement/` holds notebook 07's current paired runs, coordinate tables, proposals, snapshots, [summary](../../exports/bcat_nucleus_refinement/summary.csv) and [shape edits](../../exports/bcat_nucleus_refinement/shape_edits.csv).
- `exports/bcat_nucleus_cascades/` holds notebook 08's separate [vacancy audit](../../exports/bcat_nucleus_cascades/vacancies.csv), [proposed movements](../../exports/bcat_nucleus_cascades/proposed_moves.csv), candidate decisions, settings and distance sensitivity.
- `exports/bcat_adaptive_projection/` holds notebook 09's [manifest and cache locations](../../exports/bcat_adaptive_projection/manifest.json), [summary](../../exports/bcat_adaptive_projection/summary.csv) and [starting depth distributions](../../exports/bcat_adaptive_projection/starting_depths.png).
- `exports/bcat_ridge_tracking/` holds notebook 10's [ridge manifest and direction caches](../../exports/bcat_ridge_tracking/manifest.json), [summary](../../exports/bcat_ridge_tracking/summary.csv), raw sections and [paired view](../../exports/bcat_ridge_tracking/A06_31_comparison.png).
- `exports/bcat_membrane_tracking/` holds notebook 10's [fixed manifest and direction caches](../../exports/bcat_membrane_tracking/manifest.json), [summary](../../exports/bcat_membrane_tracking/summary.csv), raw sections and [paired view](../../exports/bcat_membrane_tracking/A06_31_comparison.png).
- `exports/bcat_projection_study/` holds notebook 11's [manifest](../../exports/bcat_projection_study/manifest.json), [all measurements](../../exports/bcat_projection_study/metrics.csv), [ranking](../../exports/bcat_projection_study/leaderboard.csv), [held-out changes](../../exports/bcat_projection_study/held_out_changes.csv), 186 mesh fields and trajectory files for the principal comparisons. The `flow`, `tracks` and `candidates` folders contain reusable intermediate arrays.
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
the 2–4 µm band, with background subtraction and normalized correlation.
Nothing is fitted to polygon centers or boundaries. The measured 3D nuclei and
original projection arrays are preserved.

The user's selected notebook settings allow corrections up to **10 µm**, with
**1 µm depth steps**, at most **1 µm translation per step**, and a 0.5 µm search
grid. The former blanket exclusion
below 6 µm is removed: track from either side of the target, except within
0.5 µm of its 3 µm center. Individual folded/compressed samples are masked;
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

The current 2–4 µm run takes about **41 seconds**, including notebook setup,
and accepts **260/595/356** shifts for A06_25/31/61. These are exploratory
proposals, not verified improvements in cell alignment. The displayed Bcat field
and fitted polygons continue to use **3–5 µm**; the correction band is deliberately
different, as requested.

Results are cached, and HTML export is off by default. The notebook reads no
TIFFs, performs no polygon fitting, and runs only focused identity/unchanged-point/
displacement checks. Three focused tests pass, including shallow transport,
corrections beyond the old 2 µm cap, partial geometry masking and blank/missing
signal abstention. No broad fitting test suite is run.

## Nucleus assignments and local patch refinement

Notebook **07** checks membership against the fitted boundary curves. A safe
patch has valid 5–7-sided geometry, supported/observed edges, and exactly one
non-deep nucleus at least 0.5 µm inside. Its assignment and boundary stay fixed.
New junctions may subdivide a fixed shared boundary without moving the curve.

Depth priority uses the original nucleus-to-projected-vertex distance. The default
"very deep" threshold is **1.75× the median depth of six surface-nearest nuclei**,
adjustable in the first code cell. In each crowded patch, all ordinary nuclei
are considered for reassignment. The matcher reserves one of them for the
source patch and decides who stays jointly with the neighboring assignments.
It prefers a resident near the center and within 3 µm of the shallowest
candidate. A different resident can stay when it improves the joint match.
The maximum entry distance into a neighbor is **5 µm along the surface**.
The corrected run can also return to the original projection. Original,
corrected and matched coordinates remain separately available.

Use **Nuclei** to switch between independent **Raw** and **Corrected** runs.
The raw run uses the projected vertices throughout initial assignment and
routing. Both runs can assign a nucleus a short distance into a neighbor.
The original search considers straight dividers and small unlocked boundary
shifts, up to 30 changes in two rounds. Neither run uses Voronoi fallback.

For remaining conflicts involving ordinary nuclei, the extra shape review tests
more divider positions in patches at least 1.6 times the median neighboring
area or with aspect ratio ≥1.9. A weaker but observed Bcat ridge, improved shape
score, valid child areas and 5–7 sides are required. A deep extra in an occupied
patch stays in the measurements and cannot fill another patch or force a split.
**Show ignored deep extras** displays those nuclei as purple diamonds.

An empty patch can merge into an occupied neighbor if its area is at most 55%
of the local median, or 80% for an elongated or under-five-sided fragment.
A weak observed edge, improved shape score, valid 5–7-sided geometry, unchanged
nucleus membership and intact locks are required. The area and aspect diagnostics
use local tangent polygons. Both extra searches are controlled by `shape_review`.

Stage 1 shows initial occupancy. Stage 5 isolates unresolved cases. Stage 6
shows all changes and stage 7 highlights additional dividers in green and
removed fragment boundaries in pink. Hover over the squares for shape details.
The following counts use the [saved paired runs](../../exports/bcat_nucleus_refinement/assignment_summary.png).

| Organoid | Input | Assigned | Unresolved | Ignored deep extras | Empty patches | Extra splits | Merges |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A06_25 | Corrected | 323 | 4 | 22 | 41 | 0 | 0 |
| A06_25 | Raw | 327 | 3 | 19 | 41 | 1 | 0 |
| A06_31 | Corrected | 876 | 58 | 94 | 62 | 2 | 2 |
| A06_31 | Raw | 862 | 68 | 98 | 79 | 1 | 2 |
| A06_61 | Corrected | 821 | 47 | 62 | 44 | 6 | 0 |
| A06_61 | Raw | 826 | 43 | 61 | 42 | 8 | 0 |

Unresolved counts exclude ignored deep extras and 0/14/25 rejected surface
projections. Both runs began with 341 empty patches across the three organoids.
The corrected run ends with 147 empty patches and the raw run with 162.
The previous 3 µm runs with a fixed choice of resident left 193 and 202.
The results measure consistency with this assignment procedure. Biological
accuracy needs independent validation.

## Inspecting assignment cascades

Notebook **08** uses notebook 07's saved `assigned` snapshot and notebook 05's
original polygons. It searches from every unassigned patch across one or two
shared edges. In a chain A → B → C, B's resident enters vacant C and A's
ordinary extra enters B. The keeper in A stays put. Safe locks and deep nuclei
cannot move. Patches containing only deep nuclei are excluded as destinations
by default. Compatible routes maximize the number of vacancies filled, then
minimize the sum of squared travel distances. This experiment leaves notebook
07 and all of its outputs unchanged.

Use **Selected** and the arrows to inspect each proposal. Switch between
**Before**, **Overlay** and **After** to examine the middle assignment.
**Whole organoid** shows all compatible changes together. The **Max µm**
slider sets the maximum new surface travel per nucleus. The saved results
use **5 µm for each move** and include 2/10/9 corrected and 3/11/7 raw
two-edge proposals for A06_25/31/61. These are counts at step 4, before any patch refinement
or final distribution of deep nuclei. The widget only previews changes.

## Using the interactive mesh in VS Code

On the Linux workstation with VS Code 1.150.0 from Snap, the default graphics
backend failed during ANGLE initialization. Resetting the GPU cache did not
restore WebGL. **Save all work and quit every VS Code window** before starting
**Visual Studio Code (WebGL)** from the application menu. The equivalent command
from a system terminal in the project root is

```bash
code --use-angle=gl-egl .
```

Open notebook 07 in VS Code and run it with `FORCE_RECOMPUTE = False` to restore
the live controls using the saved assignments. This backend enabled WebGL and
WebGL2 on the integrated AMD GPU in an isolated VS Code webview. The full
[A06_31 test render](../../exports/bcat_nucleus_assignment/day4p5_A06_31_vscode_egl.png)
shows the saved mesh after a camera rotation. The standard launcher uses its
original settings, so use the WebGL launcher when starting a new session.

To export the current seven stages for each organoid and projection separately,
set `WRITE_HTML=True` in notebook 07. The six standalone files in
`exports/bcat_nucleus_refinement/` then work offline in a WebGL-enabled browser.
The [earlier standalone viewers](../../exports/bcat_nucleus_assignment/browser_viewers.html)
and [static preview](../../exports/bcat_nucleus_assignment/day4p5_A06_31_assignment_preview.png)
retain the previous corrected-only results.
