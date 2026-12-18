# Bcat surface analysis

These notebooks collect the Bcat work for A06_25, A06_31 and A06_61. Use the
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
| [14–20 · Fitting cell boundaries and matching nuclei](14_17_joint_cell_fitting.ipynb) | Compare the initial and joint fits, automatic dividers, elongated pairs and last-pass moves to empty neighbors. |
| [21 · Apical mesh and projection](21_apical_mesh_and_projection.ipynb) | Inspect lumen cleanup, raw sections and apical Bcat with distance-colored nuclei. This optional branch performs no fitting or assignment. |
| [22 · Recover crypt lumens and track apical Bcat](22_recover_crypts_and_track_apical_bcat.ipynb) | Compare corrected and original masks and straight and trajectory-based projections. Inspect detected crypts, inferred tubes, support and selected depth. |
| [23 · Follow lateral membranes from nuclei to the apical surface](23_apical_nucleus_tracking.ipynb) | Compare five projection methods in 3D, filter neck nuclei and inspect raw Bcat along individual paths. |
| [24 · Track lateral membranes from both sides](24_bidirectional_membrane_tracking.ipynb) | Compare dense apical Bcat, guidance from both walls, depth selection and filtering. Inspect membrane round trips, new nucleus routes and the previous results. |
| [25 · Adaptive apical Bcat and mesh alignment](25_adaptive_apical_refinement.ipynb) | Compare all eight combinations of adaptive integration, joint trajectory fitting and apical mesh alignment. Inspect individual Bcat paths, synthetic controls and crypt necks. |
| [26 · Following nuclei from crowded crypt necks into the villus](26_apical_nucleus_routes.ipynb) | Compare alternative 3D routes, inspect coverage and trajectory checks, and review nucleus changes on local Bcat maps and raw TIFF sections. |
| [27 · Apical polygons and nucleus occupancy](27_apical_polygon_fitting.ipynb) | Fit shared Bcat boundaries before considering nuclei. Inspect direct hits, empty and crowded patches, and an optional shared-edge preview. |
| [28 · Apical refinement and basal matching](28_apical_refinement_and_basal_matching.ipynb) | Review new dividers, compare basal assignments to stage 20 and inspect raw Bcat through possible layer pairs. |
| [29 · Nucleus registration, deep projections and 3D Bcat conflicts](29_nucleus_registration_and_3d_conflicts.ipynb) | Compare coordinate frames, track nuclei past the primary cutoff, inspect 3D membrane evidence and review gained and lost assignments by cell ID. |
| [30 · Per-organoid registration and local polygon reconstruction](30_local_reconstruction_and_validation.ipynb) | Check independent XYZ translations, compare local fits against basal Bcat, inspect weak dividers and vacancies, and test recovery of synthetic errors. |
| [31 · Following membranes through the tissue](31_tissue_wall_tracking_and_joint_review.ipynb) | Rotate the two surfaces around a candidate wall, inspect raw cross sections and compare global layer pairs, joint polygon fits and vacancy diagnoses. |
| [32 · Refitting basal polygons in saddle regions](32_saddle_patch_refinement.ipynb) | Compare the 14 requested A06_31 patches, shared junction refits, provisional splits, four Bcat depth bands and 3D wall traces. |
| [33 · Curvature and the first basal polygons](33_curvature_aware_polygon_fitting.ipynb) | Compare compression models, watershed stages and straight shared sides. Inspect hidden, attenuated and displaced edges. |
| [34 · Following a lateral membrane through the tissue](34_lateral_membrane_tracking.ipynb) | Rotate the two endpoints, see the raw Bcat section and compare trajectories in both directions. Includes reserved pairs and omitted depth planes. |
| [35 · Basal boundaries and nucleus assignments](35_curvature_assignment_review.ipynb) | Inspect all three organoids in Plotly, compare fits at the same location and check assignments, alternative dividers, vacant patches and layer flags. |
| [36 · Bcat detail on basal and apical surfaces](36_bcat_signal_both_surfaces.ipynb) | Compare direct TIFF resampling, direction and depth diagnostics, regularized sharpening and short gap repair in a rotatable mesh and paired local views. |
| [37 · Smoother apical surfaces and patch area](37_smooth_apical_surface_and_area.ipynb) | Rotate the original lumen and three smoother geometries, compare actual cross-sections, and inspect Bcat and the sensitivity of individual patch areas. |
| [38 · Dense Bcat refit and assignment](38_dense_bcat_refit_and_assignment.ipynb) | Compare shared polygon boundaries, depth-colored nuclei and stage-specific conflicts on the basal and smoothed apical surfaces. |
| [39 · Fitting basal polygons to membrane ridges](39_basal_membrane_contours.ipynb) | Compare local gain, shared junctions, curved sides and replacement dividers before assignment. Includes all listed notebook 38 locations, first-pass matching and [study notes](CONTOUR_STUDY.md). |
| [40 · Repairing basal edges](40_basal_edge_repairs.ipynb) | Inspect the 90 reported sites from notebook 39. Compare curved splits, removal of weak dividers, joint alignment and a second review of dim membranes. [Case table](../../exports/bcat_contours/repairs.csv) and [study notes](EDGE_REPAIR_STUDY.md). |
| [41 · Apical contours and final nucleus assignment](41_apical_contours_and_final_assignment.ipynb) | Compare independent apical fits and the common map. Trace pair exclusions, neighbor exchanges, splits, mergers and artificial positions. Includes speed and replay checks. |
| [42 · Shared 3D cells](42_shared_3d_cells.ipynb) | Rotate cells and neighbors, inspect raw Bcat along walls, review height and area sensitivity, and extract a closed triangle mesh. [Research log and reproduction guide](CELL_RECONSTRUCTION.md). |
| [43 · Missing nuclei and the apical fit](43_clustered_vacancies_and_apical_comparison.ipynb) | Latest closed 3D cells. Review high-Z clusters, mergers across weak edges and the independent versus shared apical outlines at the same locations. |
| [44 · Apical polygons and basal correspondence](44_apical_polygons_and_matching.ipynb) | Compare four apical fields, independent fits, staged matches, fixed and flexible neighbors, and provisional identities. Inspect the restored basal separator at A06_31 B1175. [Study notes and reproduction](APICAL_MATCHING.md). |
| [45 · Interior Bcat and layer evidence](45_interior_bcat_and_layer_evidence.ipynb) | Rotate the flexible fit and internal sheet samples, inspect measured nuclei and raw sections, and compare crowded projections. [Study notes](INTERIOR_BCAT.md) and [flagged nuclei](../../exports/bcat_interior/flagged_nuclei.csv). |

For the [new fitting study](REFIT_STUDY.md), run the first two code cells in
notebook 38. Switch **Fit** at a fixed location or choose **Whole surface**.
The registration table shows the translation used for each organoid. The
assignment change table links every gained and lost basal match to a viewing
location. The archived notebook 35 fits remain available for comparison.

For the **apical geometry comparison**, start at patch 803 in A06_31, then
look at 518. **Smooth** uses a 1.3 µm biharmonic filter with local normal
offset compensation. **Light** is a useful check on sensitive patches.
The exported meshes and tables are under `exports/bcat_area/day4p5_A06_*/`.
The Bcat view carries the previously measured field by vertex ID. It leaves
the original tracks, polygons and assignments in place. Regenerate with
`PYTHONPATH=src:scripts OPENBLAS_NUM_THREADS=1 python scripts/run_bcat_area.py`
from the project root using the existing notebook 36 data and apical fits.

For the [signal study](SIGNAL_STUDY.md), start with **Original sampling** and
**Two subdivisions**. Then compare **Two subdivisions** with **Guarded + continuity**.
Use **Signed change** to see where the extra filter acted. The patch controls
select existing locations. This experiment leaves all fitted polygons unchanged.

For the [curvature study](CURVATURE_STUDY.md), start with **Preserved assignments**
in notebook 35. Switch to **Checked + aligned** for the experimental reconstruction.
Use **Review** in section 2 to inspect both gains and counterexamples. A **31 patch**
is a reference location. Numbers can change when a network is rebuilt.
The saved nucleus comparisons use **registration ON**. Add (−2.4, −2.4, 0) µm
to measured XYZ in A06_25 and (−2, −2, 0) µm in A06_31 and A06_61.
These are separate estimates. For unshifted assignment runs use `--mode off`.
The original notebook 31 networks remain intact.

Notebook 32 uses notebook 31's A06_31 registration **(−2, −2, 0) µm**.
Set `MODE = 'off'` to disable the translation and check the patch IDs in
that coordinate frame. The API and command line default to off. This local
experiment leaves notebook 31 intact. Start with the
[two provisional splits](../../exports/bcat_saddle_review/day4p5_A06_31/01dc0095d42de7/supported.png)
and the [four geometry previews](../../exports/bcat_saddle_review/day4p5_A06_31/01dc0095d42de7/preview.png).
The preview stage leaves ownership unchanged relative to the supported splits.
For the other eight patches compare the [first](../../exports/bcat_saddle_review/day4p5_A06_31/01dc0095d42de7/perimeters_1.png)
and [second](../../exports/bcat_saddle_review/day4p5_A06_31/01dc0095d42de7/perimeters_2.png)
groups of junction refits. Run all cells for the live mesh and volume viewers.

Notebook 31 opens with **per-organoid coordinate correction enabled**. Set
`MODE = 'off'` before the first cell to use unshifted measurements. The two
viewers compare the notebook 30 fit with the joint review and show individual
candidate walls in 3D. A colored strip marks the path being evaluated, including
weak sections. Keep possible and conflicting pairs available for lineage review.
The [saved comparison](../../exports/bcat_tissue_review/study_3465b9f40cb69e/summary.csv)
and [vacancy gallery](../../exports/bcat_tissue_review/study_3465b9f40cb69e/vacancy_examples.png)
use the automatic frame. Running `scripts/run_bcat_tissue_review.py` from the
project environment defaults to unshifted measurements. Use `--mode auto --checks 4`
to reproduce the automatic study with its hidden-edge checks.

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

## Per-organoid calibration and local edits · notebook 30

**The viewer starts on automatic registration.** It estimates each
translation from Bcat alone. It checks consistency across spatial octants
and improvement on held-out nuclei. Failed checks issue a warning and
retain original coordinates. The header shows the selected translation
in XYZ microns. The comparison also includes the old manual trial for
these three images only. No shift is assumed for future acquisitions.

Run the first two code cells in SphericalHarmonics. Choose **off** for
the original coordinates or set both `INCLUDE_AUTOMATIC` and
`INCLUDE_MANUAL` to `False` to exclude translated fits entirely.
All modes retain the deep tracking and 3D review from notebook 29.
Choose a case under **Whole organoid** and switch stages for a fixed view.
Use cell IDs to compare registration modes. Patch numbers can change.

The local review fits alternative junctions and straight edges with the
outer perimeter fixed. It retains existing owners and all source nuclei.
Layer links that were reconsidered are marked in `pairs.csv`. The vacancy
review checks short transfers, replacement dividers and fragment merges.
Possible missing detections remain vacant. The synthetic checks use
copies of the pre-edit fit, with no change to the original images or tables.

After preparing the inputs to notebook 29, run any of the following from
the project root. Registration defaults to off. Manual mode requires
an explicit organoid and translation.

```bash
python scripts/run_bcat_local_review.py --mode off
python scripts/run_bcat_local_review.py --mode auto --tests 15
python scripts/run_bcat_local_review.py --mode manual --organoid day4p5_A06_25 --offset-xyz-um -2.18 -2.18 0
```

In `exports/bcat_local_review/`, `comparison_*/studies.json` links to
per-mode results. `identities.csv` tracks assignments by source cell,
and `fixed_boundaries.csv` compares registration on a common set of
stage 14 polygons. Study folders include settings, the final assignments,
all edit decisions, and where applicable, `spatial_blocks.csv` and
`validation.csv`. Stage folders retain the 3D polygon networks.

## Experimental coordinate correction and conflict review · notebook 29

**The notebook opens on a translated fit.** It adds **(−2.18, −2.18, 0) µm**
to each measured nucleus in XYZ order for these three crops. The origin of
this offset is unverified. Keep it off on new datasets until calibrated.
The mesh, images, source measurements and notebook 28 exports stay unchanged.

Run the first two code cells for the basal viewer. Uncheck **Translate
measured XYZ** to use the original coordinates. Set
`INCLUDE_TRANSLATED_TRIAL = False` before running to omit the trial entirely.
Each setting selects a complete fit with its own basal and apical paths.
Patch numbers can change across fits. Compare cell IDs using **No flags**
and **Pairs + gained** or **Pairs + lost**. All three switches off reproduce
notebook 28.

- **Track beyond 20 µm** follows nuclei excluded from the primary fit. They
  retain their IDs and can claim only a remaining vacant interior after review.
- **3D Bcat review** compares lateral walls with membranes separating layers
  on raw sections. It tests straight dividers and neighboring vacancies.
  Pair flags remain provisional, even when the section favors a stack.
- The raw slice viewer compares known positions on Bcat and DAPI. DAPI plays
  no role in fitting, and the pipeline never generates additional nuclei.

All corrections default to **off** in the Python API and command line.
After preparing stages 14–20 and notebooks 26–28, reproduce the eight comparisons
from the project root with

```bash
python scripts/run_bcat_registration.py --compare --offset-xyz-um -2.18 -2.18 0
```

For a single run, omit `--compare` and independently enable
`--offset-xyz-um X Y Z`, `--track-deep` and `--use-volume` as needed.
Under `exports/bcat_registration/`, each `comparison_*/` contains
`summary.csv`, `assignment_changes.csv` and `runs.json` linking to the
`run_*/` folders. Each run records settings in `manifest.json` and stores
measured, offset and image coordinates in `nuclei.csv`. The notebook also
exports `cutoff_cases.csv`, and the translated comparison adds the spatial
scan and reverse-shift control under `registration/`.

## Cross-surface review · notebook 28

Run the first two code cells of [28](28_apical_refinement_and_basal_matching.ipynb)
in **SphericalHarmonics** for the [final basal assignments](../../exports/bcat_two_surfaces/default/day4p5_A06_31/basal_pairs.png).
Pink links likely layer pairs and cyan links possible pairs. Click a
circle or diamond to [inspect both members](../../exports/bcat_two_surfaces/default/day4p5_A06_31/basal_pair_6013_6124.png).
Circles mark basal-facing nuclei, diamonds their apical-facing partners.
White rims indicate unassigned nuclei. Orange borders mark vacant patches.
White borders mark patches containing multiple projected nuclei. Toggle
the two outlines independently and hover over an edge for projected and
assigned counts on either side. Filtering markers leaves these counts unchanged.

The third code cell switches between surfaces. Toggle **Before** at the
same camera angle. In **New walls**, cyan indicates local ridge support
and orange indicates an inferred divider.
The fourth code cell shows the original review examples, all apical edits,
individual basal recoveries and raw Bcat cross-sections through layer
candidates. Try [patch 805](../../exports/bcat_two_surfaces/default/day4p5_A06_61/patch_805.png)
and [a candidate pair](../../exports/bcat_two_surfaces/default/day4p5_A06_31/pair_915.png).

`scripts/run_bcat_two_surfaces.py` starts with direct notebook 27
containment and the unchanged stage 20 basal results. It checks possible
stacks in 3D before revisiting crowded apical polygons, then evaluates
basal conflicts with the original and revised apical evidence. The list
of 27 original patch IDs is used for [review](../../exports/bcat_two_surfaces/default/reviewed_patches.csv)
after fitting. A complete split means exactly one projected occupant in
each child. This is a geometric check and does not establish cell identity.

The [manifest](../../exports/bcat_two_surfaces/default/manifest.json)
locates both versions of each network. The [basal nucleus table](../../exports/bcat_two_surfaces/default/basal_nuclei.csv)
retains original assignments and depth flags alongside provisional changes.
The `Basal sole occupant` method accepts a unique projection in an unclaimed
basal polygon even with weak apical support. It preserves the projection
and excludes both members of any selected layer pair.
In the [layer evidence table](../../exports/bcat_two_surfaces/default/apical_pairs.csv),
`best` selects disjoint pairs, and `likely` additionally requires broad
Bcat support and separation from competing partners. Review the raw
sections before using these flags. No cells are combined or dropped.

## Apical polygon fitting and direct occupancy · notebook 27

Run the first three code cells of [27](27_apical_polygon_fitting.ipynb) in
**SphericalHarmonics**. Rotate the Bcat mesh, click a nucleus or pick an
empty patch in the close-up selector. Cyan marks empty patches, pink marks
multiple occupancy and white marks a side shared by the two. The large
white-rimmed nuclei have no unique hit. Static views are available for
[A06_25](../../exports/bcat_apical_polygons/default/day4p5_A06_25/occupancy.png),
[A06_31](../../exports/bcat_apical_polygons/default/day4p5_A06_31/occupancy.png)
and [A06_61](../../exports/bcat_apical_polygons/default/day4p5_A06_61/occupancy.png).

`scripts/run_bcat_apical_polygons.py` uses notebook 25's jointly tracked
mean on the original apical surface and notebook 26's fixed endpoints.
It fits polygons from Bcat and geometry alone, with the polygon fitter's
length scales halved. The initial display uses notebook 26's filtered map.
The **Fitting evidence** view shows the normalized field used in the fit.

The [summary](../../exports/bcat_apical_polygons/default/summary.csv),
[nuclei](../../exports/bcat_apical_polygons/default/nuclei.csv) and
[patches](../../exports/bcat_apical_polygons/default/patches.csv) use
organoid-local patch IDs. The [manifest](../../exports/bcat_apical_polygons/default/manifest.json)
locates the fitted curves, geometry, rejected patches and source metadata.
A patch ID of −1 means no unique hit. Occupancy −1 means an invalid fit.
Each valid patch retains all its direct occupants, including flagged nuclei.

**Edge preview** changes labels only for isolated double-to-empty pairs
with one nucleus within 0.45 µm of their shared side and the other at
least 0.90 µm away. The original columns are `patch_id` and `occupancy`.
The alternative columns are `preview_patch` and `preview_occupancy`.
The optional comparison reads basal stage 20 by cell ID and source row.
No basal assignments are updated.

## Competing apical nucleus routes · notebook 26

Run the first two code cells of [26](26_apical_nucleus_routes.ipynb) in
**SphericalHarmonics**. Start with **A06_31**, turn on **Overlay 24** and
**Uncovered**, and alternate with **Compare with 24**. The third cell
links a click on a nucleus to its before and after Bcat neighborhood or
raw TIFF sections. Review **Shifts over 4 µm** in particular.

The [A06_31 mesh](../../exports/bcat_apical_routes/default/day4p5_A06_31/mesh.png)
and the largest shift in each region can also be inspected without WebGL
in [crypt 1](../../exports/bcat_apical_routes/default/day4p5_A06_31/comparison_1.png),
[crypt 2](../../exports/bcat_apical_routes/default/day4p5_A06_31/comparison_2.png),
[crypt 3](../../exports/bcat_apical_routes/default/day4p5_A06_31/comparison_3.png)
and [crypt 4](../../exports/bcat_apical_routes/default/day4p5_A06_31/comparison_4.png).
The comparison uses the original mesh, notebook 24 nucleus paths and
notebook 25 joint tracking. All specimens use the same settings. Branch
labels define reporting regions only. Distances to persistent Bcat minima
measure coverage and cannot establish individual cell identities.

The [manifest](../../exports/bcat_apical_routes/default/manifest.json)
locates the route arrays. See [measurements by region](../../exports/bcat_apical_routes/default/summary.csv)
and [per-nucleus changes](../../exports/bcat_apical_routes/default/nuclei.csv).
Run `PYTHONPATH=src python scripts/run_bcat_apical_routes.py` from the root
with the 24 and 25 default artifacts, or run the synthetic controls
with `PYTHONPATH=src python scripts/check_bcat_apical_routes.py`.

## Adaptive apical projection · notebook 25

Run the first two code cells of [25](25_adaptive_apical_refinement.ipynb)
in **SphericalHarmonics**. Choose **2 · Joint tracking** and alternate with
**Compare with 24** on an A06_61 neck. Inspect **1 + 2 + 3 · Combined**
and the width and shift maps. The third code cell links a click on a wall
path to two raw TIFF sections. The registered nucleus markers retain the
original notebook 24 cell IDs, triangle coordinates and distance colors.

The [manifest](../../exports/bcat_refinement/default/manifest.json) links
the new 5,000-vertex apical meshes, paths and projection arrays.
The [stage comparison](../../exports/bcat_refinement/default/metrics.csv)
covers all eight combinations before and after ridge filtering. See also
[band widths](../../exports/bcat_refinement/default/bands.csv),
[edge agreement across layers](../../exports/bcat_refinement/default/agreement.csv),
[mesh checks](../../exports/bcat_refinement/default/geometry.csv) and
[the hidden interval test](../../exports/bcat_refinement/default/wall.csv).
Joint tracking improves agreement between depths. The combined map loses
some continuity, so compare it with notebook 24 before using the results
for assignment. These tests use image features as proxies for true boundaries.

| Sample | Notebook 24 | Joint tracking | All three |
| --- | --- | --- | --- |
| A06_25 | [Control](../../exports/bcat_refinement/default/day4p5_A06_25/baseline.png) | [Tracking](../../exports/bcat_refinement/default/day4p5_A06_25/joint.png) | [Combined](../../exports/bcat_refinement/default/day4p5_A06_25/combined.png) |
| A06_31 | [Control](../../exports/bcat_refinement/default/day4p5_A06_31/baseline.png) | [Tracking](../../exports/bcat_refinement/default/day4p5_A06_31/joint.png) | [Combined](../../exports/bcat_refinement/default/day4p5_A06_31/combined.png) |
| A06_61 | [Control](../../exports/bcat_refinement/default/day4p5_A06_61/baseline.png) | [Tracking](../../exports/bcat_refinement/default/day4p5_A06_61/joint.png) | [Combined](../../exports/bcat_refinement/default/day4p5_A06_61/combined.png) |

Run `PYTHONPATH=src python scripts/run_bcat_refinement.py` from the project
root with the notebook 24 default cache and the source TIFFs available.
The synthetic controls in `scripts/check_bcat_refinement.py` also run in
the notebook. Earlier meshes, masks, paths and assignments stay unchanged.

## Bidirectional membrane tracking · notebook 24

Run the first two code cells of [24](24_bidirectional_membrane_tracking.ipynb)
in **SphericalHarmonics**. The first view shows the filtered Bcat field.
Click **Compare with 22** to switch in place, or compare **05b** and **05c**
to hold the depth interval fixed and vary basal guidance. **05d** applies
the optional residual alignment. Pick **Crypt necks** or **All nuclei** to
show nuclei. **Overlay 23** marks the previous positions in cyan. Run the
next two code cells and click a round trip or nucleus to see raw sections.

| Sample | Original field | Filtered field | Traces | Raw sections |
| --- | --- | --- | --- | --- |
| A06_25 | [Before](../../exports/bcat_lateral/day4p5_A06_25/138e70c7eb4ce2/506135b1fbc3b0/ce97692f35da7b/reference.png) | [After](../../exports/bcat_lateral/day4p5_A06_25/138e70c7eb4ce2/506135b1fbc3b0/ce97692f35da7b/filtered.png) | [Round trips](../../exports/bcat_lateral/day4p5_A06_25/138e70c7eb4ce2/506135b1fbc3b0/ce97692f35da7b/paths.png) | [Nucleus](../../exports/bcat_lateral/day4p5_A06_25/138e70c7eb4ce2/506135b1fbc3b0/ce97692f35da7b/sections.png) |
| A06_31 | [Before](../../exports/bcat_lateral/day4p5_A06_31/4cee0d477c5e6c/df48d1ff7cba29/ce97692f35da7b/reference.png) | [After](../../exports/bcat_lateral/day4p5_A06_31/4cee0d477c5e6c/df48d1ff7cba29/ce97692f35da7b/filtered.png) | [Round trips](../../exports/bcat_lateral/day4p5_A06_31/4cee0d477c5e6c/df48d1ff7cba29/ce97692f35da7b/paths.png) | [Nucleus](../../exports/bcat_lateral/day4p5_A06_31/4cee0d477c5e6c/df48d1ff7cba29/ce97692f35da7b/sections.png) |
| A06_61 | [Before](../../exports/bcat_lateral/day4p5_A06_61/26a119a7bd9efc/5a8f578ccebe0b/ce97692f35da7b/reference.png) | [After](../../exports/bcat_lateral/day4p5_A06_61/26a119a7bd9efc/5a8f578ccebe0b/ce97692f35da7b/filtered.png) | [Round trips](../../exports/bcat_lateral/day4p5_A06_61/26a119a7bd9efc/5a8f578ccebe0b/ce97692f35da7b/paths.png) | [Nucleus](../../exports/bcat_lateral/day4p5_A06_61/26a119a7bd9efc/5a8f578ccebe0b/ce97692f35da7b/sections.png) |

The input artifacts come from 11, 12, 22 and 23. The 5,000-vertex geometry
and earlier assignments stay unchanged. New samples evaluate the apical part
of the raw TIFF, with 79,970 sites across the mesh. The directional estimates
use Bcat from both sides. The filtered view and the raw band means are stored
separately. The nucleus selector uses the unfiltered coherent band.

See the [default manifest](../../exports/bcat_lateral/default/manifest.json)
and [stronger tensor trial](../../exports/bcat_lateral/strong/manifest.json).
Use `python scripts/run_bcat_lateral.py` to reproduce the default numerical
run and `python scripts/check_bcat_lateral.py` for the synthetic controls.
The notebook includes [surface metrics](../../exports/bcat_lateral/default/surface.csv),
[neck checks](../../exports/bcat_lateral/default/necks.csv),
[layer agreement](../../exports/bcat_lateral/default/alignment.csv),
[round trips](../../exports/bcat_lateral/default/cycles.csv) and
[nucleus comparisons](../../exports/bcat_lateral/default/nuclei.csv).
The fitted signal is more fragmented in some regions. In particular,
check the narrow inferred tubes and newly close pairs before considering
any use for basal assignment.

## Optional apical nucleus tracking · notebook 23

Run the first three code cells of [23](23_apical_nucleus_tracking.ipynb) in
**SphericalHarmonics**. Select **Crypt necks** and **Overlay closest**, then
click a nucleus to inspect the two raw Bcat sections. Compare **Independent
paths** with **Tracked + tie-break** to see how much the result depends on the
optional preference for separate endpoints. The neck group uses the original
basal crypt maps and stays fixed between methods. A06_25 has no detected crypt.

The [comparison table](../../exports/bcat_apical_nuclei/comparison.csv) includes
both 1 and 2 µm crowding counts. Changes in brightness and crowding are
diagnostics of the fit. There are no independent apical cell labels here.
Inspect the inferred tubes and unresolved pairs before using these projections
for assignments. The current workflow leaves all assignments unchanged.

| Organoid | Projected endpoints | Raw sections |
| --- | --- | --- |
| A06_25 | [All](../../exports/bcat_apical_nuclei/day4p5_A06_25/52a9f0bf71f229/comparison.png) | [5667](../../exports/bcat_apical_nuclei/day4p5_A06_25/52a9f0bf71f229/example.png) |
| A06_31 | [Necks](../../exports/bcat_apical_nuclei/day4p5_A06_31/a79771d8d08a39/comparison.png) | [6677](../../exports/bcat_apical_nuclei/day4p5_A06_31/a79771d8d08a39/example.png) |
| A06_61 | [Necks](../../exports/bcat_apical_nuclei/day4p5_A06_61/fdbc88bfb45d85/comparison.png) | [13738](../../exports/bcat_apical_nuclei/day4p5_A06_61/fdbc88bfb45d85/example.png) |

Run `python scripts/run_bcat_apical_nuclei.py` to refresh the numeric
results. The [manifest](../../exports/bcat_apical_nuclei/manifest.json) links
the repaired inputs, parameters and per-organoid folders with `paths.npz`
and `nuclei.csv`. The previews above show the default run.

## Optional crypt recovery and apical tracking · notebook 22

Run the first two code cells of [22](22_recover_crypts_and_track_apical_bcat.ipynb)
in **SphericalHarmonics**. This branch uses the original 03/04 inputs, the
existing HKS crypt results under `crypt_segmentations_mesh`, both fluorescence
channels, and notebook 11's pooled tracking parameters. Run all cells to inspect
the curved sections, original label versus final mesh, and projection metrics.
The corrected masks are separate TIFFs. Nothing feeds into the basal assignments.

**Show basal mesh** toggles the registered outer surface. The **Opacity**
slider starts at 20%. Both meshes stay in the same frame when you toggle
the overlay. Choose **Hide nuclei** to inspect the contours and Bcat.
See the [A06_61 overlay](../../exports/bcat_apical_repair/day4p5_A06_61/9b330da74c08f4/basal_overlay.png).

**Mask provenance** shows the supplied lumen, image-derived additions and
inferred tubes. The HKS axes identify three uncovered crypt bulbs. A local
comparison against surrounding Bcat and DAPI estimates their interiors.
The shortest path between separated components penalizes high fluorescence
and proximity to the outer wall. Narrow sections can require reinforcement
before smoothing. Tubes have a nominal radius of 1.8 µm. Their paths and
radius are estimates, especially the two long connections in A06_31.

| Organoid | Mesh provenance | Longitudinal sections | Bcat |
| --- | --- | --- | --- |
| A06_25 | [Original](../../exports/bcat_apical_repair/day4p5_A06_25/e3611af211f3d8/provenance.png) | No missing crypt detected | [Tracked](../../exports/bcat_apical_repair/day4p5_A06_25/e3611af211f3d8/tracked.png) |
| A06_31 | [Two recovered](../../exports/bcat_apical_repair/day4p5_A06_31/e72a20a5746229/provenance.png) | [Crypt 1](../../exports/bcat_apical_repair/day4p5_A06_31/e72a20a5746229/crypt_1.png), [crypt 2](../../exports/bcat_apical_repair/day4p5_A06_31/e72a20a5746229/crypt_2.png) | [Tracked](../../exports/bcat_apical_repair/day4p5_A06_31/e72a20a5746229/tracked.png) |
| A06_61 | [One recovered](../../exports/bcat_apical_repair/day4p5_A06_61/9b330da74c08f4/provenance.png) | [Crypt 0](../../exports/bcat_apical_repair/day4p5_A06_61/9b330da74c08f4/crypt_0.png) | [Tracked](../../exports/bcat_apical_repair/day4p5_A06_61/9b330da74c08f4/tracked.png) |

Compare **Tracked ridges** and **Straight · matched depths** to isolate motion
at the same start and effective width. The apical search favors starts close
to the lumen, testing 0.5–4 µm and widths of 1, 2 and 4 µm. The straight
fallback is 1–3 µm. **Straight · slider** and **Original mask · straight**
use the same adjustable band. Tracked raw contrast increased on all three
organoids compared with the fixed band while the continuity measure declined.
Inspect both before using apical evidence for any fit.

Run `python scripts/run_bcat_apical_repair.py` for fresh or cached results.
See the [manifest](../../exports/bcat_apical_repair/manifest.json),
[measurements](../../exports/bcat_apical_repair/metrics.csv) and
[geometry checks](../../exports/bcat_apical_repair/summary.csv).
Each result directory includes the restored `corrected_tissue.tif`, an
`apical.ply`, `repair.npz` with provenance and centerlines, the same exports
as 21 and the selected tracking data. `run(inputs=...)` accepts calibrated
records matching `sources()` for additional organoids.

## Optional apical inspection · notebook 21

Run the first two code cells of [21](21_apical_mesh_and_projection.ipynb)
using **SphericalHarmonics**. The mesh code uses VTK and libigl, tested
with 9.5.1 and 2.6.1 respectively. This branch uses paths and calibration from
04 and the original measured nuclei from 03. It is independent of polygon
fitting and basal assignments. Run all cells for Bcat/DAPI sections with
the supplied label in amber and the cleaned mesh in dashed cyan.
See the initial views of [A06_25](../../exports/bcat_apical/day4p5_A06_25/2aa88097faf3b1/preview.png),
[A06_31](../../exports/bcat_apical/day4p5_A06_31/0a09dc4c865aa3/preview.png) and
[A06_61](../../exports/bcat_apical/day4p5_A06_61/51ced0ba6b7a7d/preview.png).

The largest enclosed background component defines the lumen. On a
0.5 µm grid apply a 1 µm opening and 0.85 µm Gaussian smoothing, retain
a single closed surface and simplify to 5,000 vertices. One subdivision
provides 19,994 fluorescence sampling sites on the same triangles.
The straight normal points from the lumen into tissue. The initial mean
covers 1–3 µm, adjustable between 0 and 8 µm. **Processed** uses local
contrast gain. **Base mesh only** shows the field at the 5,000 vertices.

The closest surface point is saved for every nucleus. **Nearby nuclei**
hides points projected farther than 30 µm and nuclei inside the lumen.
The cutoff only affects display. **Review only** and **Show paths** expose
these cases. See the [A06_31](../../exports/bcat_apical/day4p5_A06_31/0a09dc4c865aa3/long_projections.png)
and [A06_61](../../exports/bcat_apical/day4p5_A06_61/51ced0ba6b7a7d/long_projections.png)
sections where apparent lumen regions lack an inner mask contour.
Check these omissions before using apical evidence for any assignment.

Run `python scripts/run_bcat_apical.py` to regenerate caches. The
[manifest](../../exports/bcat_apical/manifest.json) links the PLY, nucleus CSV,
profiles, mesh coordinates, settings and quality checks for each organoid.
See the [summary](../../exports/bcat_apical/summary.csv) for mask distances
and coverage. The inputs to `run(inputs=...)` may also be supplied directly.
See `sources()` for the expected fields. New nucleus NPZs need
`nuclei_xyz` in µm, `cell_id` and `source_row`.

## Joint fit and review · stages 14–20

The [joint notebook](14_17_joint_cell_fitting.ipynb) uses the pooled tracked
projection from 11 and the independent final positions from 13. Run all cells
to restore both Plotly widgets. Run the first two code cells to refresh
the **Defects** view. It uses notebook 07's Bcat renderer with the
optimized field and the stage 20 results.
Red outlines mark crowded patches, amber outlines mark vacancies, and
shared edges alternate colors. Hover over an amber square for patch details.
Large white-rimmed circles are unassigned nuclei. Color shows projection
depth in µm. Uncheck **Include depth flags** to omit possible second-layer
nuclei from the display and crowding count. Switch to **All assignments**
or **Bcat only** at the same angle.

The comparison opens at **A06_61, nucleus 13646** with **Reviewed IDs**.
Stages 17 and 19 show the combined effect of both automatic split passes.
Orange lines mark added dividers. **Still crowded**, **Other splits** and
**Weak dividers** use the same two checkpoints. The [69-page review](../../exports/bcat_joint_fit/19_reviewed_splits.pdf)
covers both rounds of examples. Set `WRITE_REVIEW_PDF = True` to regenerate it.
The [review table](../../exports/bcat_joint_fit/19_split_review.csv) includes
the occupancy of every child. Both rounds of examples informed tuning.
The [pooled ID list](reviewed_splits.json) is read only after fitting.

Stage 18 tests straight walls with stage 17 nucleus positions fixed.
Typical area comes from nearby singletons. An unusually large or
elongated patch can justify a dim wall. Both children need distinct
projections. The pass rechecks crowded children and preserves depth flags.
**Elongated pairs** compares stages 18 and 19. Stage 19 rechecks all
remaining pairs with at least one unflagged nucleus, using area relative
to neighbors, aspect ratio, separation, child compactness and Bcat
evidence. The [18 additional dividers](../../exports/bcat_joint_fit/19_elongated_splits.csv)
include the six recent examples. Across both passes, all 67 distinct
reviewed parents split. Of these, 54 have exactly one nucleus per child
and 13 still have a crowded child. Another 75 parents outside the list
split. Check the dim dividers carefully before using their adjacency.

**Vacancy moves** and **Flagged moves** switch to stages 19 and 20.
Orange borders mark the destinations in order of increasing clearance.
Stage 20 considers only unmatched extras and directly adjacent patches
containing no projections. It maximizes unflagged placements first, then
total placements. It keeps existing assignments and depth flags, limits
surface travel to 5 µm and favors interior endpoints away from bright
Bcat. The [41 comparisons](../../exports/bcat_joint_fit/20_review.pdf)
cover the stage 19 dividers and [23 moves](../../exports/bcat_joint_fit/20_vacancy_moves.csv).
Seventeen moves have a depth flag and remain provisional.

For the earlier experiment, select A06_61, nucleus 13610 in **Shown nuclei**.
Compare **14 · Initial polygons** with **14b · Early splits** to inspect
the [two missing dividers in patches 542 and 602](../../exports/bcat_joint_fit/A06_61_13610_splits.png).
Orange lines highlight the recovered dividers. Choose **Early splits** below
the meshes to browse the [accepted walls](../../exports/bcat_joint_fit/early_splits.csv).
The new pass uses fixed, unflagged nucleus projections and can test two
adjacent splits together before matching or locking any patches.
The controls reuse saved checkpoints. To isolate later boundary changes choose
**16 · Joint fit** and **17 · Topology**, then **Edited patches** and
**Accepted edits**. Use **Previous** and **Next** to browse the
[local views](../../exports/bcat_joint_fit/A06_31_edit.png).
Click a nucleus to follow its ID across all stages. **Face case**
orients the camera along the local outward normal.

**Possible second layer** shows the full review set. **Flagged and assigned**
isolates provisional matches in the right panel. The default threshold is
1.75 times the local median depth. A gold diamond can be either assigned or
unmatched. Every record retains its source row, cell ID and 3D position,
including the 39 rows without a valid projection. No lineage decision is made.

The [stage summary](../../exports/bcat_joint_fit/stages.png),
[per-organoid results](../../exports/bcat_joint_fit/comparison.csv),
[depth review](../../exports/bcat_joint_fit/review_depth.csv) and
[accepted edits](../../exports/bcat_joint_fit/accepted_edits.csv) are in
`exports/bcat_joint_fit/`. Use the [stage 20 manifest](../../exports/bcat_joint_fit/20_manifest.json)
to locate polygons, per-nucleus assignments, adjacency tables and logs.
Each record has a `folder` for stages 14–17, a `crowding_folder` for 18 and a
`review_folder` for 19–20. Stage 20 uses the fixed stage 19 network. New
moves have a path and travel score in place of a volumetric assignment cost.
The [stage 18 metrics](../../exports/bcat_joint_fit/18_comparison.csv)
are separate from the earlier stages.
The notebook leaves 05, 07, 08 and the downstream graph preprocessing unchanged.
The fit does not fill missing measurements with Voronoi polygons.

From the project root, `python scripts/run_bcat_review.py` runs the default
fit through stage 20, reusing cached stages. Use `python scripts/run_bcat_crowding.py`
to stop at stage 18. For stages 14–17 alone use
`python scripts/run_bcat_joint_fit.py`. Add `--organoid day4p5_A06_31` to that
command to process just one specimen.
`--force` repeats matching and optimization while reusing the initial
polygons and microscopy evidence. `python scripts/check_bcat_joint_fit.py`
checks the three saved runs and compares the first straight-edge fit
with and without its added shape penalty.

## Earlier projection and contrast defaults

The preferred settings in notebooks 02–05 remain fixed 3–5 µm inward-normal mean intensity,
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
