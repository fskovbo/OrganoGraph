# Final cell reconstruction

The latest **surface** study is [44 · Apical polygons and basal correspondence](44_apical_polygons_and_matching.ipynb). It separates basal patches 1175 and 1309 in A06_31 and evaluates alternative apical contact graphs. See [the study notes](APICAL_MATCHING.md) before comparing areas.

Open [43 · Missing nuclei and the apical fit](43_clustered_vacancies_and_apical_comparison.ipynb) for the latest **closed 3D cells**. For the earlier study, see [41 · Apical contours and assignment](41_apical_contours_and_final_assignment.ipynb) and [42 · Shared 3D cells](42_shared_3d_cells.ipynb). Run the widget cells again to use the controls. All three notebooks contain static examples.

The primary export is `exports/bcat_cells_clustered/day4p5_A06_*/reconstruction/`. Use the pair of specimen name and basal patch ID as a geometry key. Use the original `cell_id` for lineage. Artificial IDs have no measured counterpart. The three-dimensional fit assumes that every basal cell reaches the lumen with the same cyclic neighbors and degree. Real rearrangements or cells in multiple layers cannot be represented by this model.

## 18 December 2026 · Clustered vacancies and apical review

[Notebook 43](43_clustered_vacancies_and_apical_comparison.ipynb) opens the updated fit and compares both apical networks at fixed camera positions. The latest output root is `exports/bcat_cells_clustered/`. Notebooks 41 and 42 keep the preceding study for comparison. The reproduction commands below run the revised policy on a fresh output root.

### Basal decision

After matching, subdivision and the existing conservative mergers, freeze all remaining vacancies. Measure Z at the same interior basal center used for a candidate synthetic endpoint. For these specimens Z increases toward the poorly imaged pole. Use the 75th percentile over **all** patches of each organoid. Only vacancies at or above the cutoff can connect to one another. Keep components of at least three sharing sides. These are engineering choices for this dataset. The rule does not measure local nuclear channel quality. In `monolayer.VacancyPolicy`, set `direction=-1` for the other Z convention. Set `quantile` and `cluster` to change the two cutoffs. Pass the policy to `run_cell_assignment.finalize` before rebuilding the 3D results.

| Specimen | Z cutoff (µm) | Previous artificial | Surviving clusters | Absorbed | Strong sides removed | Final cells |
| --- | ---: | ---: | --- | ---: | ---: | ---: |
| A06_25 | 64.35 | 34 | 19 | 15 | 5 | 356 |
| A06_31 | 67.83 | 60 | 34 and 6 | 20 | 5 | 974 |
| A06_61 | 49.75 | 15 | 5 | 10 | 1 | 887 |

All six combinations of quantiles 0.70, 0.75 and 0.80 with minimum sizes three and four give the same 64 IDs. At 0.75, allowing pairs adds two artificial nuclei in A06_25. This stability check covers only these three acquisitions.

Process other vacancies by increasing relative area. Consider each shared side with a measured neighbor. Compare the core of the curved edge to 1 µm flanks at 18 sites, using the existing local contrast measure. Combine this support (50%), fraction covered (17%), complement of the longest observed break (13%) and fraction near a parallel ridge (20%). Discount missing samples toward 0.6. Lower scores favor deletion. Penalize excess perimeter, area, side count and repeated expansion of a neighbor. Require a valid union with the measured endpoint still inside. Suppress both redundant junctions and preserve the original curved exterior. An impossible union raises an error and cannot trigger imputation.

For each specimen see `assignment/balanced/vacancies.csv` for eligibility, `vacancy_edges.csv` in the same folder for alternatives and the chosen neighbor, and `final/settings.json` for settings. In `reconstruction/cells.csv`, `absorbed` counts added patches and `strong_merge` flags a removed edge with evidence at least 0.50. All expansions trigger assignment review. Strong removals also trigger area review. They remain uncertain even when every cell has a unique ID.

A06_25 patch 453 had weak interior support. By contrast, 209 in A06_25 and 811 in A06_31 each lost a side scoring about 0.8. Those may be genuine isolated missed nuclei. A06_31 patches 724 and 1232 both join 291 across weak sides, yielding an unusually large union. No patch IDs enter the rule.

### Apical comparison

The independent network can split, merge and refit junctions on the apical signal. The 3D model instead maps the whole basal contact graph onto the lumen. It uses tracked points, ridges and compatible independent sides as soft targets. Preserving every contact and preventing folds can force long, narrow polygons. Even where neighbors agree, a regularized surface deformation has less freedom than fitting each side directly. The subsequent lateral fit holds both caps fixed.

| Specimen | Independent patches | Independent F-score | Previous shared | Revised shared | Median best overlap (IoU) |
| --- | ---: | ---: | ---: | ---: | ---: |
| A06_25 | 309 | 0.548 | 0.311 | 0.315 | 0.360 |
| A06_31 | 832 | 0.653 | 0.364 | 0.365 | 0.373 |
| A06_61 | 789 | 0.681 | 0.440 | 0.441 | 0.456 |

All scores use the same apical ridge detector and 0.35 µm tolerance with a parallelism check. They measure agreement with the image used for fitting. The independent graph is incomplete in places, and neither its patch count nor its adjacency provides ground truth. These comparisons cannot isolate the effect of topology alone.

Among 2,638 shared edges where both endpoints of the contact had reciprocal polygon matches with IoU ≥ 0.35, 518 linked polygons that were separate in the independent fit. Of the 2,120 matching contacts, another 518 had less than 10% of their apical length aligned with a ridge. Raising the IoU requirement to 0.50 leaves 203 disagreements in 1,481 comparisons and 232 weak edges among the remaining 1,278. The two failure modes persist at the stricter threshold.

Near A06_31 patch 244, one mapped side extends 34 µm along a narrow neck. Shape index exceeds 7 for 144 of 974 cells in this organoid. Those cells have a median 7.4% of apical perimeter near aligned ridges, compared with 26.4% for the rest. A06_61 patch 64 illustrates a similar failure with a clearer transverse ridge, while 165 fits well. The next useful control would allow direct apical edge motion under fixed adjacency, followed by local contact changes only with supporting through-depth evidence. The 3D exports here retain the shared graph.

### Verification

Reused the independent fit, calibration maps, shuffle controls and pre-imputation network. Repeated the new final assignment in a separate directory and obtained identical network arrays, decisions and tables. Recomputed the shared map, all 11 sensitivity variants, walls, 3D positions and exports. A06_61 resumed at the wall stage after interruption. All 2,217 volumes are closed, with no detected mesh intersections. The new basal graph is the old graph after contracting the selected sides. Every new area equals the sum of its constituents to within 5 × 10⁻¹³ µm². All 2,346 measured IDs, original and registered positions, basal endpoints, assignments, pair exclusions and roles are unchanged. Of these, 2,153 are active. All 64 synthetic points are inside their cells. Of the active measured nuclei, 79 lie outside the corresponding 3D volume. The review flags cover 1,433 apical areas and 472 heights. These volumes are provisional for comparing cell areas.

## Research log, 17 December 2026

### Starting data

The reference is the checked basal fit of notebook 40. The independent apical starting point is the smoothed lumen and straight network of notebook 38 after two rounds of shared junction motion. Previous results remain intact. All coordinates in tables and review geometry are XYZ in µm. Apical optimization uses two fitting units per µm internally.

**Registration ON.** Each specimen inherits its own independently estimated translation from notebook 38. A06_25 adds (−2.4, −2.4, 0) µm and A06_31 and A06_61 each add (−2, −2, 0) µm to measured positions. These are stored calibration results for these three specimens only. Registration affects reference trajectories and the assisted basal fits upstream. Source rows, unmodified measured positions and calibrated positions are preserved.

Of 2,346 measured nuclei, the previous cross-surface review identified eight disjoint likely layer pairs. They include two deeper partners without an individual depth flag. Fourteen other nuclei without a reliable basal projection were deferred in notebook 40. All 14 have measured projection distances above 20 µm on the earlier tissue review and an earlier depth flag. The final workflow retains these records for audit. No DAPI detections are introduced.

### Assignment experiments

The fixed motion cloud contains candidates from independent 3D tracking, scored for displacement, passage through basal signal and through-tissue support. The candidate search uses a 5 µm surface path limit. An excess point can start a cascade through occupied cells. Every step has its own cost. The sparse minimum-cost solution gives higher priority to ordinary nuclei and preserves occupied cells. Layer partners are identified by their source IDs before matching. Only the deeper partner leaves the active set. A general depth flag alone cannot determine a pair.

### Motion, subdivision and consolidation

A no-motion control covers 2,108 of the 2,263 basal patches after pair exclusions. The eight shuffling controls in `assignment/sweep` vary the movement penalty, maximum offset, depth preference, direct access to a second neighbor and signal barrier. A more permissive setting fills 2,164, but makes 86 moves. After topology review, that setting moves 88 points by 207 µm in aggregate with a summed signal penalty of 122. The sensitive alternative moves 56 by 110 µm with penalty 73. Using the full penalty for distance to a provisional 3D column reduces travel but loses measured assignments. I use a weaker 0.32 weight for that distance, while retaining the path and wall costs. The independent guidance field is fitted before ownership and is frozen at this step.

I inspected the original, moderate and permissive fits around A06_31 patches 705, 1239, 153, 518, 1169, 432, 49, 67, 113 and 1267, A06_61 patches 68, 655, 799 and 633 and A06_25 patches 348, 319 and 177. The new border through 67 crosses a dark interior. At 177 there is weak evidence along only part of the cut. Patch 799 would require a costly exchange. These observations motivated requiring at least 48% sampled support plus a shape, strength and exchange cost check. Weak fragment mergers at A06_61 68 and A06_31 1239 look more convincing. Some accepted edits still have poor local image evidence, particularly near the crowded A06_31 1169. No IDs are used in scoring. The pre-edit ownership agreement across nine variants is a sensitivity statistic, not a probability. Synthetic points do not influence any image or topology decision.

### Computation and checks

The optional fused trilinear projection sampler and vectorized original were run on both sides at all three dense levels using the actual TIFFs. The 7,294,220 sites agree exactly with each other, including finite masks. Warm sampling alone took 1.58 s versus 9.88 s using three Numba threads. Projection trajectory estimation, preprocessing, compilation and file IO are outside these times. For fitting, the patch chart is reused, the path scan is parallelized across independent candidates and graph updates only modify incident cycles. Timing the six-stage apical guard run including inspections and checkpoints gave about 394 s before and 280 s after. Replaying all five basal stages from notebook 39 and reloading the same checkpoints at the same boundaries gave identical floating point segments, triangle IDs and edge incidence on all three organoids. Omitting the reload in a pilot changed the A06_25 spline by less than 10⁻⁹ µm. Runs overlap other jobs and are indicative wall times.

### Common surface chart

Separately parameterizing the two surfaces gave large shifts between corresponding crypts and even failed to give a positive spherical map on the two complex lumens. Matching the two maps by equal area alone gave some heights above 70 µm. The outer mesh now supplies a conformalized spherical reference. Lateral tracks from the lumen continue to the basal mesh, then a constrained elastic fit with a barrier on signed face area untangles these correspondences. Compensating for chart compression lowered the 90th percentile distance to these guides from 2.84 to 1.75 µm on A06_31 and from 6.02 to 1.42 µm on A06_61. These are training residuals. The sweep retains weaker and stronger guides. Each sheet must have positive orientation everywhere and total spherical area 4π. The shared seams are exactly intersected with both measured meshes and the cut triangles labelled by connectivity. Each cap must have the prescribed oriented neighbors and a single connected patch per basal ID. The total area and enclosed volume must match each input sheet to relative tolerance 10⁻¹⁰.

### Independent apical fitting

Notebook 38's smoothed lumen and direct projections remain separate from the topology-constrained cells. In order A06_25, A06_31, A06_61 the initial directional ridge F scores are 0.488, 0.615 and 0.651. The guarded basal settings plus spline give 0.539, 0.646 and 0.678. The faint rerun lowers those numbers to 0.538, 0.635 and 0.670. Stricter edit thresholds followed by a more flexible spline give 0.548, 0.653 and 0.682. The simpler spline-only control gives 0.532, 0.645 and 0.677. Guarded edits do yield more one-nucleus independent apical patches. This study prioritizes the independent membrane match. In the retained flexible fit, 164, 493 and 503 apical patches contain one projected nucleus. These projections are diagnostic. Only the cells traced from the basal topology have the one-to-one assignment. The initial incomplete charts, including the boundary of the A06_31 lumen subdivision, are protected throughout.

The score is the harmonic mean of the fraction of line length near a parallel ridge and the fraction of weighted ridge observations near parallel linework. The tolerances are 0.35 µm on the lumen and 0.50 µm on the basal surface, with a 30° direction tolerance. The ridge signal and the fitted signal are related. This score measures consistency, not accuracy against a traced reference. I inspected the strongest, median and weakest accepted replacements in all three specimens. In A06_25 265 and A06_61 152 the spline moves the lines onto bright arms. The A06_31 145 view remains poorly constrained even after adjustment.

### Map experiments and stability

The four initial calibrations were followed by area pressure, measured-ridge, independent-contour, tracked landmark, combined, coarse, fine and physically rescaled surface deformations. Each trial writes its rays, per-patch areas and a summary in `map/`. On the most detailed mesh an early local update could silently stall near the determinant limit. Propagating the limit over three neighboring rings and rejecting unsuccessful steps fixed that failure. Imposing a stronger physical area penalty reduced extreme compressed caps but increased oblique entries and reduced support in raw tissue sections. A stronger initial trajectory prior followed by 12 moderate tangential corrections gave high direct lateral contrast with little loss of apical agreement. The selected `strong_fit12` uses oriented ridge samples, soft independent apical contours and measured apical landmarks. Errors relative to fitted landmarks are in-sample.

The shared apical network must preserve the basal graph. It can neither reproduce all independent apical polygons nor change neighbors mid-tissue. The initial 8-map range deliberately includes an uncorrected and a pressure-only map as stress tests. An area span above 30% of its median, weak apical support below 0.12 or an extreme area triggers review. Extreme means below 2 µm² or outside 0.33 to 2.5 times the neighboring median. Height review uses a straight-height span above 1.5 µm, within-rim SD above 2.5 µm or lateral contrast below 0.08. All these thresholds are inspection aids. None is a confidence interval.

### Straight and curved walls

The straight model joins corresponding seam points. Starting with quadratic bows, I tested two and three deformation modes, several spatial scales, shift and search limits, and optimization to 4, 6, 8 or 10 iterations. These fits use raw TIFF samples at seven depth fractions between 0.16 and 0.84. Measurements at the six intervening fractions use the signed difference of the center from the mean of two flanks 1 µm away, divided by their local mean with a noise floor, clipped to ±1. These samples are spatially correlated. They help compare methods, they do not supply independent validation labels.

With a provisional soft map, mean interleaved contrast rose from 0.061 straight to 0.133 with a quadratic bend and 0.177 with three modes. Carrying shifts unchanged from one material midpoint to the entire column created real intersections. Even straight paths sometimes escaped through an oblique basal face. I added a short entry correction, opened pinched wedges between colliding walls, then interpolated the displacement field in physical neighborhoods at each depth. All shared edges and junctions move together. Near measured nuclei a small additional bend is allowed, with lower weights for moved or depth-flagged points. An exploratory matching control found no complete beneficial exchange involving contradictory positions that kept the same measured coverage and required agreement of both straight and curved containment. Do not equate basal ownership with physical containment.

CGAL checks every exported triangle, including contact with the two caps, using overlapping spatial slabs. On a collision, reduce displacement smoothly around the implicated columns, then recheck globally. I tested three settings including a finer 0.82 µm lattice. The latter initially raised contrast but required retreat on too many walls and lost to the 1.05 µm model on all three organoids. The first fully checked model is `walls/strong_fit12/local`. The refined map below uses the same wall policy. In A06_31 the local fit went from 1,530 intersecting face pairs to zero. This retained 94.7% of the requested motion on average. All 2,262 exported cells have positive signed volume, paired oriented edges and spherical Euler characteristic. Volume closure errors are below 4 × 10⁻¹⁰ µm³ per organoid.

I inspected 3D views of ordinary and extreme cases. A06_31 15 and A06_25 194 have convincing profiles. A06_31 648 twists through a very small apical footprint. A06_25 268 is an unusually large imputed cell. A06_61 68 has a highly oblique entrance. In raw transverse sections the bow on A06_61 edge 540 follows a membrane better than the chord. A06_31 edge 2175 and A06_25 edge 596 miss visible signal. These remain review cases.


### Refining the common apical map

Inspection of the two independently segmented surfaces showed severe compression at A06_31 648 and A06_61 68. Many distinct longitudinal boundaries run close together on the narrow reconstructed lumen. A fit can pass the geometric checks and still be biologically implausible.

1. I tested pulling the apical endpoint using three raw cross sections at 56%, 71% and 86% depth. Increasing the weight on these sections raised mean straight-wall contrast at four other depths from 0.030 to 0.056. After bending, the advantage shrank to 0.133 versus 0.138. The strongest setting hurt apical directional agreement, which fell from 0.320 to 0.227. Weak guidance on a finer mesh recovered agreement but still produced severely elongated patches. This led to the next experiment.
2. I measured area and perimeter on the cut surface at every iteration and used the first variation of the shape index to balance line tension with pressure from both neighboring cells. Applying a strong force to nearly every patch reduced shape outliers at a cost in image support. With a gradual onset at 4.8 and saturation above 6.6, the 90th percentile of the index on A06_31 improved from 9.70 to 8.23 while ridge agreement rose from 0.317 to 0.332. The corresponding change on A06_61 was 7.79 to 7.22 and 0.384 to 0.404. A06_25 also improved, from 5.17 to 4.93 and 0.258 to 0.287. These trials use the same settings on all specimens.
3. I restarted from `strong_fit12` on a finer mesh. Each transported footprint and independent apical patch nominate their highest-overlap counterpart. When two reciprocal matches with overlap above 0.28 share an edge in both graphs, the method offers six corresponding points along that side as soft constraints. The median mismatch must be at most 1.65 µm. This gave 193, 710 and 896 matched edges respectively. A proportional penalty handles uncertain matches. Unmatched sides remain free. The fine step keeps weak cross-section guidance and a shape penalty starting at 4.75.
4. Across all three specimens, 444 footprints in the first common map overlapped an independent patch by more than 60% intersection over union. The finer pass without edge matches gave 536. The selected `linked10` gave 593. Quadrupling the weight gave 646 but directly optimizes that agreement, shifted the fit farther from the projected landmarks and changed average directional ridge agreement by less than 0.001. I kept the intermediate weight. Counts here use one quadrature point per cut triangle. The exported diagnostic uses four. This is a consistency comparison with a related fit.

I compared 80 map checkpoints per specimen. The directional scores of the shared apical outlines rose from 0.258, 0.317 and 0.384 to 0.311, 0.364 and 0.440. The number of caps with shape index above 7 fell from 302 to 244. One tradeoff is that 71 apical caps now have area below 2 µm², compared with 60 in the first map. Topology is preserved even in those cases. The final overlay follows the upper bright arm of A06_31 15 and the left corner of A06_61 913 more closely. The narrow stems around 648 and 68 remain unreliable. The direct apical fit is often much more convincing at those sites. I did not force the two segmentations to agree there.

### Geometric validation and diminishing returns

A very short but valid segment on A06_25 was merged with its endpoint by the original welding tolerance. I added a local scale check and a synthetic near-corner test. A06_61 had six triangle intersections within a single oblique wall after the usual wedge opening. Simply reducing the entrance correction left the fold. A small rotation of the bowed part of that side through the tissue cleared all six. This changes neither rim nor either triple line. An additional replay on A06_31 showed that handling a secondary self-fold before its adjacent wedge could change the starting wall by 0.07 µm. Opening the wedge first already removed the self-fold. The final implementation therefore tries the twist only after adjoining sides are separated. A global check must then succeed.

The final registration uses `walls/linked10/local`. The first common map remains available in `reconstruction_strong_fit12_local`. The image and nucleus stages are exploratory until collisions have been removed. The verified model retains 99.8%, 94.1% and 95.3% of the requested motion on average. Interleaved raw contrast increases from 0.062 to 0.208, 0.055 to 0.188 and 0.089 to 0.251. The mean advantage over the first fully verified curved model is only 0.003. A06_31 edge 1067 and A06_61 edge 540 show useful bends. A06_25 edge 596, A06_31 edge 2175 and A06_61 edge 2174 show why good mean performance does not ensure accurate local fits. Further gains here appear limited by the assumed common graph, the lumen reconstruction and weak image evidence. There is no independent manual 3D ground truth.

### Final nucleus policy

Across the three specimens shuffling recovers 43 additional measured assignments above the 2,108 residents. Two supported cuts in A06_31 recover two more. One weak divider in A06_31 and two in A06_61 are removed. A06_25 has no accepted topology changes. Final measured coverage is 2,153 with 55 moved basal endpoints. Measured XYZ positions remain unchanged by these moves. All eight likely pairs retain the basal-nearer member. Each excluded deeper partner is linked to its retained partner, including the pairs at A06_31 1027 and A06_61 68 whose retained measurements lie outside their respective volumes.

Of 193 excluded measurements, eight are partners, 14 lack a usable basal projection, 132 are depth-flagged excess points and 39 are other unresolved excesses. The last two groups are not confirmed second-layer cells. A further 51 retained measurements have a depth warning. For 109 remaining vacancies, the algorithm assigns artificial surface points with interior clearance, estimates depth from the median of nine nearby retained measurements without depth flags and clips it to 15–65% of the chord. The straight candidate was inside for 105. The other four used an interpolated rim center. All 109 passed the winding test. Artificial points supply no evidence for a boundary, a measured lineage or the 3D wall fit.

### Final measurements

| Specimen | Cells | Measured | Imputed | Excluded | Moved | Pairs | Measured outside | Median height, µm | Median apical area, µm² | Review height | Review area |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A06_25 | 371 | 337 | 34 | 12 | 9 | 0 | 8 | 20.23 | 20.17 | 59 | 225 |
| A06_31 | 994 | 934 | 60 | 108 | 40 | 5 | 50 | 22.32 | 14.01 | 313 | 697 |
| A06_61 | 897 | 882 | 15 | 73 | 6 | 3 | 21 | 21.96 | 14.04 | 119 | 549 |

Every active basal endpoint lies inside exactly one assigned basal patch. Of 2,153 measured nuclei, 79 are outside the corresponding final volume. The audit also records the 3D cell that actually contains each measurement. Of these discrepancies, 52 have a lateral clearance below −1.5 µm. The straight model had 133 outside. The independent image adjustment alone had 140. Adding the nearby nuclear positions reduced this to 68 before the geometric safeguards. The final count of 79 includes 17 depth-flagged and 14 moved measurements. They may overlap. The original XYZ positions are never adjusted to force inclusion.

The reported height averages the arc lengths of the perimeter trajectories weighted by the local length of the wall across 11 levels. It may exceed the through-center distance. The area is measured on the clipped apical sheet. The earlier smoothing and any reconstructed crypt regions are taken as given. Their errors are outside the sensitivity study.

I expanded the stress test to 11 registrations. The median relative area spans are 25.2%, 32.7% and 30.3%. Among the four more similar refined fits they are 8.5%, 10.1% and 9.7%. Median straight-height spans across all 11 are 0.126, 0.176 and 0.131 µm. The refined subset has shared priors and likely understates uncertainty. I kept the original conservative thresholds and also flag shape index above 7 for area review. Of 2,262 cells, 791 have no area warning, 1,771 have no height warning and 747 have none of the area, height and assignment flags. In the 775 area-unflagged cells with a direct apical projection, that projection lands in the highest-overlap independent patch 75.4% of the time. This falls to 58.5% among 1,343 flagged cells with a valid comparison. Median IoU is 0.554 versus 0.310. These are review priorities, not validated probabilities. Excluding all flagged cells would preferentially remove difficult regions.

### File guide

All paths below are relative to `exports/bcat_cells/day4p5_A06_*/`. This is a local study. The large files stay outside git.

| Location | Use |
| --- | --- |
| `reconstruction/cells.csv` | One row per final cell. Includes side count, perimeter, clipped areas, height definitions, volume, physical inclusion, independent overlap and separate review flags. |
| `reconstruction/audit.csv` | Every original and every artificial point. Filter on `active` for ownership. Keep `role`, `partner_id`, `disposition`, `source_row` and `artificial` for lineage review. `nuclei.csv` contains only active rows. |
| `reconstruction/edges.csv` | One row per side, both owners, lengths at each rim, ridge support and straight and curved contrast. |
| `reconstruction/basal.npz`, `apical.npz`, `walls.npz` | Clipped shells and shared wall coordinates. The cap faces use zero-based indices. `inspect_cells.Tissue(name).complex().compact(patch_id)` extracts a single closed outward-oriented triangle mesh. |
| `reconstruction/checks.json` | Selected policies, closure, collision count and volume conservation. |
| `apical/*`, `assignment/*`, `final/` | Independent contours, edit proposals including rejections, shuffle controls and chosen basal geometry before wall fitting. |
| `map/`, `sensitivity/`, `walls/` | Surface correspondences and scores, per-cell alternative estimates, wall trials and collision checks. Early controls using the original chart limiter are retained in `archive/early_limiter/`. The provisional `softmix12` wall pilot used that earlier chart. |
| `benchmark/`, `projection_timings.csv` | Geometry replay, candidate build and matching times, measured sampler comparisons. |

In the audit, `measured_x/y/z` are the unmodified coordinates. `nucleus_x/y/z` are image-frame positions after specimen-specific registration, or estimates for artificial rows. `ref_x/y/z` are the unassigned basal projections. `previous_x/y/z` are the notebook 40 outputs. `x/y/z` are the chosen basal endpoints. `apical_x/y/z` are their transported endpoints. The optional `shuffle_axis_gap_um` is distance to the initial provisional straight column during matching. The final `wall_clearance_um` is the signed distance to the nearest lateral wall. A negative patch ID represents missing ownership. `physical_3d_patch` is separate from `assigned_patch`.

### Reproduce the selected protocol

Use the SphericalHarmonics environment with NumPy, pandas, SciPy, libigl with CGAL, tifffile, Numba, Matplotlib, Plotly and ipywidgets. Start in the OrganoGraph project root. Notebook 40 and its upstream geometry, registered nucleus tracks, raw volumes, Bcat fields and independent apical starting fit must be available. The runner is specific to those checkpoint formats. No specimen or patch ID enters a fitted parameter. For a new specimen, generate those inputs first, with its own registration. The upstream `off` mode must be used consistently if registration is disabled. This runner expects the registered notebook 40 inputs and prints the translation for each specimen.

```bash
export PYTHONPATH=src:scripts
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=3
python scripts/run_cell_pipeline.py day4p5_A06_25 day4p5_A06_31 day4p5_A06_61 --out exports/cell_repeat
python scripts/benchmark_cell_fit.py verify exports/cell_repeat
```

Choose a fresh output directory. With unchanged inputs, add `--resume` to the first command to continue from its timing checkpoints after an interruption. This reproduces the selected fit with nine pre-edit match controls and the 11-map sensitivity study. It skips unrelated alternatives and repeated topology optimization. The inspection notebooks target the fuller local study, including the trials. The individual runners below expose the other stages. For exploratory reruns, keep the same output root across commands via `ORGANOGRAPH_CELL_OUTPUT` and preserve the original study. Each stage takes the specimen name as the next argument.

| Runner in `scripts/` | Stages in order |
| --- | --- |
| `run_cell_apical.py` | `signal`, `spline`, `guard`, `repeat`, `selective`, `strict`, `flexible`, `firm` |
| `run_cell_shape.py` | `calibrate` before assignment |
| `run_cell_assignment.py` | `survey`, `all`, `final` |
| `run_cell_shape.py` | `align`, `more`, `fine`, `soft`, `physical`, `adjust`, `lateral`, `hybrid`, `shape`, `select`, `linked` |
| `run_cell_walls.py` | `trial`, `extended` |
| `run_cell_reconstruction.py` | `guard`, `controls`, `refine`, `safe`, `local`, `tuned` on the first common map, then `compare` with `--run select14` and `--run linked10` |
| `export_cell_reconstruction.py` | `overlap`, `sensitivity`, `export` with `--run strong_fit12` and finally `export` with the default refined map |
| `benchmark_cell_fit.py` | Without arguments for both projection samplers on all specimens. Use `replay`, `matching` or `registration` followed by the specimen name for other comparisons. |

### Reproducibility and timing

I rebuilt the selected path into `exports/bcat_cells_replay/` from notebook 40 on all three organoids. The A06_25 replay was interrupted twice. It now resumes at completed stages using `timings.json`. The two archived map variants predated the local determinant limiter fix. Recomputing both with the current limiter gave identical sensitivity results across all 11 maps. The final A06_31 replay uses the corrected wedge-first order. The earlier order is retained in the replay's `archive/twist_first/`. The final comparison passed exactly on the independent and basal lines, cap and wall arrays, cell and edge measurements, active positions, complete audits and geometric checks for all three specimens.

Elapsed time summed over recorded replay stages was roughly 197, 350 and 388 seconds on this workstation. The runs overlapped and some steps were restarted. A06_25 includes a repeated five-second map. These timings include the stress tests and geometry validation, starting at existing notebook 40 checkpoints. They exclude the earlier acquisition-to-projection work. Candidate indexing took 1.24, 1.90 and 1.80 seconds. Changing costs and solving on that same geometry took 4, 18 and 13 milliseconds per solve. For three cost settings the index reuse makes the build and match part about three times faster. The projection sampler alone was 6.26 times faster. The fitting benchmark and its scope are described above. No single speedup applies to the whole analysis.

The targeted regression suite passed 296 tests in the organoid-gnn environment. The two optional Numba traversal tests skipped there passed under SphericalHarmonics, together with the other eight signal tests and all ten new reconstruction tests. These cover nonuniform quadrature, layer identity, cascades, near-corner cuts, extraction of oriented cell meshes, closed volumes and deliberate intersections. Both notebooks executed with the SphericalHarmonics kernel and contain static figures. I exercised the live controls from Python across all three specimens. Rendering inside a particular VS Code webview was not tested.

For new organoids, I would review the narrowest lumen segments, excluded pair identities, synthetic fractions and consistency with the independent apical fit before using cell-level area ratios. All three specimens contributed to parameter selection. The controls show repeatability and cross-specimen consistency, with no external validation set.
