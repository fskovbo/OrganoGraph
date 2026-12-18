# Apical polygons and basal correspondence

## 18 December 2026 · Surface study

[Notebook 44](44_apical_polygons_and_matching.ipynb) contains the executed comparisons. Run the setup and viewer cells for interactive inspection. Start at A06_61 B64, keep the camera fixed, and switch between **Fixed neighbors** and **Flexible neighbors**. The first preserves every basal contact. The second keeps the accepted apical contours fixed and permits different neighbors. Use the latter to inspect Bcat alignment. The earlier [closed 3D cells](CELL_RECONSTRUCTION.md) still belong to notebook 43. The new surface assignments have no corresponding reconstruction of the lateral walls, volumes or heights.

### Basal separator

A06_31 B1175 and B1309 occupied 34.85 and 35.67 µm² before merging. Their 0.78 µm common side had continuous profile support. Joining them gave a shape index of 5.33. The new run defers a proposed union if every viable separator has evidence ≥ 0.50, the smaller area exceeds 35% of the larger one, the contact is shorter than 0.30 times the square root of the smaller area and the union has shape index ≥ 5. This rule uses no patch IDs. It changed one of 45 earlier decisions.

B1175 keeps measured nucleus 6363. B1309 stays vacant under the high-Z cluster policy. The 2,218 basal polygons include 2,153 measured nuclei, 64 artificial markers and one vacancy. The original exclusion and lineage records remain intact. The optional narrow-contact rule is enabled in the notebook 44 runner. Earlier runs retain their own policy.

### Signal and independent fitting

I held the tracked projection, smooth apical mesh and measured sample mask fixed. Local gain uses repeatability in the two depth halves. The focused variant narrows ridges using their transverse flanks and supports continuity along the membrane. The added signal is bounded between −0.13 and +0.22. Multiplying the adjustment by 1.65 with wider bounds gave the narrowest peaks but more high spikes and more shifts in the central maximum. Gain alone changed very little.

| Organoid | Previous width → focused (µm) | Previous prominence → focused | Stronger width (µm) | Previous → focused off-center fraction |
| --- | --- | --- | --- | --- |
| A06_25 | 1.099 → 0.934 | 0.717 → 0.892 | 0.857 | 0.034 → 0.081 |
| A06_31 | 1.023 → 0.864 | 0.719 → 0.910 | 0.801 | 0.036 → 0.070 |
| A06_61 | 1.006 → 0.856 | 0.763 → 0.959 | 0.800 | 0.035 → 0.066 |

Widths and prominences are medians at the original peaks. Narrower peaks alone cannot establish that the membranes are more accurately located. Use **Previous** and **Focused** with the same outlines to check shifts.

I reused the basal fitting routines from notebooks 39 and 40, scaling distances for the smaller cells. The sequence includes curvature-aware initialization, regularized straight sides, junction alignment, adjacent pair re-cuts, size checks, neighbor exchanges, arcs, split and merge proposals, and joint splines. I kept the rims of omitted folds fixed. The second faint-edge search added 77 candidates and reduced ridge agreement in each specimen. I selected the first joint spline pass (`regular`).

| Organoid | Candidates | First spline F | Faint retry F | Accepted | Withheld | Accepted area |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A06_25 | 295 | 0.555 | 0.545 | 199 | 96 | 55.0% |
| A06_31 | 794 | 0.652 | 0.637 | 629 | 165 | 64.9% |
| A06_61 | 742 | 0.687 | 0.678 | 618 | 124 | 77.7% |

The independent screen requires 4–8 sides, shape index P/√A ≤ 5.05, area ≥ 3.2 µm² and 0.28–2.7 times the local reference. Minimum ridge fraction, support, coverage and observation are 0.20, 0.25, 0.43 and 0.75. The fraction of weak sides must be below 0.45. The screen withheld 385 candidates. Their first failed checks were size (11), geometry (125), weak signal (202) or incomplete boundaries (47). Omitted charts are listed separately. Later guidance may estimate a footprint in these gaps. It never upgrades it to an independently measured outline.

### Matching experiment

The prior is the specimen-specific map from the earlier reconstruction, retraced with the revised basal graph. Fractional overlap is estimated by sampling four subtriangles per transported triangle. Pair scores use overlap, distance, tracked nucleus, shape, area and local contacts. Artificial positions supply no measured nuclear evidence. Each of four one-to-one assignment rounds locks the strongest available matches at progressively lower regularity thresholds of 0.70, 0.52, 0.32 and 0. The solver can leave a pair open and considers alternative uses of a basal ID in later rounds.

**Fixed neighbors.** The warp preserves the full basal graph and uses compatible apical outlines as soft targets. The more regular remaining basal shapes guide the last two passes. I compared larger moves, stronger regularization and short ridge-driven moves. The selected `ridge` run limits each update to 0.10 and uses 93, 280 and 319 apical targets. It retains all basal contacts. This leaves 235 polygons with P/√A above 7, mostly in A06_31 and A06_61.

**Flexible neighbors.** Greedy locking gave 1,316 direct matches. Reserving alternatives raised this to 1,346. Giving every usable tracked nucleus an extra vote gave 1,342 and increased the number of matches with overlap below 0.10. The selected `adaptive` variant discounts the center distance of very stretched transported shapes only where actual overlap supports a candidate. It uses the extra containment vote for stretched shapes and excludes second-layer flags from that vote. This gave 1,367 direct matches. Of these, 199 depend on the weighting scheme. The review flag also covers weak overlaps, large displacements, uncertain contacts, artificial and vacant patches, irregular shapes and all guided estimates.

**All IDs · provisional.** A fifth assignment round retains all four earlier rounds and pairs every remaining accepted polygon to a free basal ID. The cost balances distance, tracked position and overlap. Of the 79 extra pairs, 60 have zero sampled overlap and 58 have centers over 5 µm apart. A06_25 A11 is 19.8 µm from B191 with a distant track. A06_31 A466 is 24.6 µm from B1109 but the tracked nucleus is only 0.72 µm from the fitted center. The image alone cannot adjudicate those identities. This comparison gives 1,446 pairs and 650 guided estimates. Every fifth-round pair remains provisional.

**Gaps.** Within each remaining connected region, regular basal polygons reserve cores first. Rotated, area-scaled basal contours and geodesic distances guide growth with a cost for crossing high Bcat. The final fronts are interpolated inside triangles. All independently accepted polygons keep their original areas, including the unpaired ones. I compared radial growth, a shape prior, area balancing and recentering. With the same 1,346 anchors, adding recentering and slightly increasing shape weight reduced the count with P/√A above 5.05 from 116 to 78. When there is insufficient free area for a core, the solver records the missing basal ID.

| Organoid | Basal | Direct | Guided | Basal without area | Accepted without ID | Transport F | Fixed F | Flexible F |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A06_25 | 356 | 186 | 152 | 18 | 13 | 0.315 | 0.316 | 0.483 |
| A06_31 | 975 | 580 | 339 | 56 | 49 | 0.365 | 0.370 | 0.586 |
| A06_61 | 887 | 601 | 218 | 68 | 17 | 0.441 | 0.448 | 0.651 |

F is the harmonic mean of aligned outline length fraction and weighted ridge coverage. It uses the original apical peak set, 0.35 µm tolerance and a 30° parallelism criterion. The displayed flexible score includes well-supported outlines with unknown identities. These are image consistency measures on the three specimens used to develop the method. There are no independent ground-truth labels. In particular, 4,224 of 6,005 contacts between assigned flexible regions occur on the basal side. For 1,919 of 2,076 assigned regions, at least one contact differs, including missing neighbors. This discrepancy can reflect errors in identity, fit or mapping. It is unsafe to infer the biological frequency of neighbor exchanges from it.

Of 2,076 assigned regions, 1,167 carry a review flag, including all 709 inferred regions. A06_61 B64 follows a clear transverse ridge. A06_31 B244/A338 has appreciable overlap despite a large center separation. A06_61 B903 is the sole flexible estimate above shape index 7. Check the contours, tracks and identities together before using areas.

### Reproduction and checks

Use the SphericalHarmonics environment with the existing refit fields, contour checkpoints, nucleus tracks, and notebook 43 assignment and map files. From the repository root run

```bash
export PYTHONPATH=src:scripts
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=3
python scripts/run_apical_matching.py day4p5_A06_25 day4p5_A06_31 day4p5_A06_61 --controls
```

Omit `--controls` to skip extra warp and gap-growth variants. The runner resumes cached contour stages and rewrites matching outputs. Archive the study directory before testing changed contour parameters with a fresh run.

Outputs are under `exports/bcat_apical_match/day4p5_A06_*/`.

* `signal_scores.csv`, `signal.npz` and the individual contour directories retain the intermediate fits.
* `basal/vacancy_edges.csv`, `basal/patches.csv`, `basal/audit.csv` record separator decisions, vacancy and lineage.
* `match/apical.csv` records acceptance, matched ID and round for both strategies. `match/exhaustive.csv` includes the provisional fifth round.
* `ridge/`, `adaptive/` and `exhaustive/` hold the fixed, recommended flexible and all-ID results. Inspect `cells.csv`, `caps.npz` and `review.csv`. The latter scores every visible border. The diagnostic `score.csv` scores only borders between assigned regions. For flexible results see also `unresolved.csv`, `observed_only.npz`, `locked.csv` and `seeds.csv`.

The audits checked positive triangle areas, total surface area, on-surface boundaries, preserved accepted areas, unique IDs, connectivity and Euler characteristic. Every assigned region passed the connectivity and disk checks in the three displayed solutions. Fixed-neighbor contacts were checked at every pass. The targeted suite passed 246 tests plus six subtests. Both optional skips passed in SphericalHarmonics. Notebook 44 executed end to end and the viewer controls were exercised separately.
