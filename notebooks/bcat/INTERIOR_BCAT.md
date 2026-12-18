# Interior Bcat and evidence for cell layers

## 18 December 2026 · What to inspect

Open [notebook 45](45_interior_bcat_and_layer_evidence.ipynb) in SphericalHarmonics. Run the setup cell and each viewer. [The review table](../../exports/bcat_interior/flagged_nuclei.csv) lists 68 measured nuclei with a candidate layer, a related sheet crossing or a possible early ending. The study leaves every [notebook 44](APICAL_MATCHING.md) polygon, measurement, exclusion, previous partner and assignment intact. No new areas, heights or volumes were inferred.

**Start at A06_61 A116.** Three independent projections reach that polygon. Only nucleus 13212 remains active in the basal assignment. The registered depth of 13212 is 1.89 µm and that of 13246 is 12.21 µm. An interior sheet separates them in both orthogonal raw sections. The two grids also link this region to a possible pairing of 13076 with 13246, and to the crossing on 13318's track. The latter remains unpaired. This is a useful test of several nuclei sharing one local interface. The connected samples do not establish that each cell ends at the sheet.

Other informative cases include A06_25 nuclei 5674 and 5664, A06_31 nuclei 6519 and 6535, the taper near A06_31 5855, and the lateral ridge between 5562 and 5532 projected to A06_25 A8. At 5855 a narrow continuation remains plausible. At A06_31 6379 a slanted membrane is clear in one section and difficult to interpret in the perpendicular view. A single section is insufficient.

## Findings

| Organoid | Measured nuclei | Crowded accepted polygons | Priority polygons | Possible layer pairs | Stronger subset | Possible ends alone | Other regional crossings |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A06_25 | 349 | 41 | 18 | 4 | 1 | 10 | 0 |
| A06_31 | 1,042 | 129 | 76 | 9 | 3 | 9 | 1 |
| A06_61 | 955 | 141 | 85 | 9 | 1 | 4 | 1 |

The 22 pairs involve 43 distinct nuclei. There are also 23 possible early endings outside those pairs, 13 toward the apical side and 10 toward the basal side. A06_31 5959 and A06_61 13318 intersect a connected region with a candidate pair but have no inferred partner. The review queue includes 47 active and 21 previously excluded nuclei. The previous eight deeper partners all occur among the candidates. Seven retain the previous partner as one of their possibilities. This is a comparison with an earlier heuristic, not independent validation.

### Crowding

The dots in notebook 44 are independently tracked projections of all measured nuclei. The flexible matching table allocates at most one basal ID to an apical outline. Of the 179 priority polygons, 78 have only one projected nucleus active in the basal assignment. Another 101 contain multiple active projections. Only **six** contain a nucleus with a new layer or possible ending flag. In 17 we can trace a continuous lateral ridge close to the apical surface. That suggests checking trajectories or the outline. It gives no license to split these polygons automatically.

Across the 179 polygons there are 259 unordered pairs of projections. For 100 pairs there was too little evaluable separation near the apical surface to test the divider. Per-pair and per-polygon counts differ when more than two nuclei project to a polygon. After requiring the same continuous run to reach the apical region, the number of polygons with a persistent divider fell from 23 to 17. This more conservative count is used throughout notebook 45.

### Tracking experiments

Nucleus positions use the previous translations in image XYZ, respectively (−2.4, −2.4, 0), (−2, −2, 0) and (−2, −2, 0) µm. The code checks the shifts separately against each recorded transform and the archived track origins. No additional shift is applied.

Each column joins the original basal projection to the registered nucleus and continues along the earlier apical path. For 14 absent basal projections a closest surface point supplies the diagnostic reference. These rows have `basal_fallback` set. A dynamic program searches a transverse disk of radius 2.5 µm at 0.45 µm depth steps. It keeps the nucleus fixed, penalizes abrupt moves and bright crossings, and rewards support from opposing walls. The references at the two surfaces remain fixed. A separate wider search can leave the column.

I compared stiff, balanced and wider searches. I withheld every other depth from the new tracking cost and evaluated central contrast against opposing sides at other radii and angles. The balanced path improved this measure on all three organoids. The wider search improved it further but made larger lateral moves and could enter a neighboring cell. The full path uses the balanced penalties and all depths. The wide path supplies a second check when looking for an internal sheet.

| Organoid | Priority contrast, previous → balanced | 95th percentile movement (µm) | Mean continuous lateral ridge, previous → full (µm) |
| --- | ---: | ---: | ---: |
| A06_25 | 0.054 → 0.137 | 0.98 | 5.54 → 6.67 |
| A06_31 | 0.084 → 0.163 | 1.08 | 3.54 → 4.43 |
| A06_61 | 0.117 → 0.204 | 1.07 | 5.22 → 6.17 |

The contrast score divides the excess of opposing flank intensity over central intensity by central intensity with a floor of 600 and clips to [−1, 2]. The same saved reference and raw TIFF contribute to fitting and evaluation. The numbers measure image consistency. They cannot establish biological accuracy.

### What raises a flag

* **Priority crowding.** The point lands in an accepted polygon containing multiple measured projections with regularity ≥ 0.52, boundary coverage ≥ 0.70, local support ≥ 0.40, ridge fraction ≥ 0.35 and relative area ≤ 1.7. Priority adds orientations and extra search proposals. Occupancy, previous depth flags and active status do not count as evidence for layers.
* **Transverse sheet.** Search peaks on multiple tracks, between staggered nuclei, in narrowing sections and where an alternative path encounters a barrier. Estimate an unconstrained normal from raw 3D gradients. Fit a small plane and check it on additional rays at several radii against the brighter of its two flanks. Compare the normal with the local depth field derived from the tissue geometry. Exclude the outer 3 µm at either mesh and crossings within 1.9 µm of a measured nucleus. A second search covers the reconstructed tissue on 0.9 µm grids offset by 0.45 µm in XYZ. Connect nearby compatible samples and record which grids support each detection.
* **Possible layer.** A sheet separates two measured nuclei whose depth ordering reverses from basal to apical. Both offsets, axial spacing and bracketing are checked. The crossing must also be reproduced away from the single line or by another route with a barrier. A single nucleus can be in more than one candidate pair.
* **Stronger pair.** Require closer axial alignment, broad ring support, overlap with both routes, corroboration and a rise of at least 0.18 in the minimum attainable peak Bcat cost. This cost searches a cylinder of radius 5 µm in both directions from each nucleus. The endpoint can move within the cylinder. It is a discrete local test. A route outside that cylinder remains possible.
* **Possible ending.** A path must face a barrier at least 3.5 µm from either surface, together with a reproduced sheet or significant contraction of at least four opposing wall diameters. Wall ridges are tracked in 16 directions. End-only counts exclude nuclei with a candidate layer partner. A process thinner than the image resolution could continue.
* **Lateral divider.** Compare two tracks on common depth planes, restricting their separation to 1.65–9 µm. Trace a Bcat ridge between them. Require one run of at least 4 µm with ≥ 1.8 µm of supported samples in the last 5 µm of shared depth. One weak section may be bridged and contributes no length. A divider is a tracking diagnostic.

A synthetic sheet spanning an entire section exposed a flaw in the original in-plane background estimate. Including nearby depths prevents a uniformly bright sheet from disappearing. The original control tables are under `single_plane_control/`. This change kept the pair count at 22 and changed the number of possible ends from 21 to 23. With stricter angle, contrast and barrier thresholds, 12 pairs and 13 end-only nuclei were flagged. All five stronger pairs remained in that category. Twelve of the standard end-only IDs also appear under the strict settings. Permissive thresholds yielded 22 pairs and 33 end-only nuclei. These settings are shared across specimens. There are no ground-truth layer or termination labels.

## Reproduction

In SphericalHarmonics, use the notebook 44 exports, archived projections, corrected tissue masks and original Bcat TIFFs. From the repository root run

```bash
export PYTHONPATH=src:scripts
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=3
python scripts/run_bcat_interior.py day4p5_A06_25 day4p5_A06_31 day4p5_A06_61
```

All derived files are under `exports/bcat_interior/`. The three-specimen command also produces `flagged_nuclei.csv`. Within each specimen use `cell_id` for lineage, `apical_id` for the independent polygon, `assigned_patch` for the existing basal assignment and `event` for a row of `events.csv`. Event and sheet numbers are local to the specimen. Coordinates in the short review table denote the tested interface.

* `flags.csv` retains all measured IDs. `pairs.csv` and `regions.csv` preserve competing partners and regional associations. `polygons.csv` gives projected and active counts.
* `paths.npz`, `walls.npz`, `taper.npz` and the two `*_escape.npz` files retain the physical tracks and search evidence.
* `grid.csv`, `replicate.csv`, `sheet_samples.csv`, `events.csv`, `dividers.csv` and `dividers.npz` include the detections and comparison controls.
* `scores.csv` and `sensitivity.csv` record the numerical comparisons.

The complete study reproduced all specimen tables and numerical arrays in a fresh directory. The checks also compared original assignments, partners, exclusions, registration and trajectory anchors. Notebook 45 ran end to end. Both surface modes, the raw section controls and all 21 sheet groups were exercised. The targeted suite passed 254 tests plus six subtests. The two optional skips passed separately in SphericalHarmonics.
