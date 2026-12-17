# Dense Bcat refit and assignment

[Notebook 38](38_dense_bcat_refit_and_assignment.ipynb) opens the saved results. Choose a surface and a fit, then switch between the full organoid and local views. A location number always refers to a notebook 36 camera. Patch IDs change across fits. The primary key for comparing nuclei is the combination of organoid, measured cell ID and source row.

## Basal results

The comparison uses the registered **Checked + aligned** fit from notebook 35. Agreement is the harmonic mean of boundary length close to raw ridge sites and ridge weight close to a boundary. Sampling steps are at most 0.15 µm. Ridge sites come from the twice-subdivided projection **before** sharpening. Weights multiply directional support by 0.25 + 0.75 × depth persistence. Basal tolerance is 0.75 µm. Apical tolerance is 0.50 µm. The earlier curvature study used a different ridge reference and tolerance.

| Sample | Basal agreement | Assigned | Vacant | Multiple inside | Unmatched without a depth flag |
|---|---:|---:|---:|---:|---:|
| A06_25 | 0.8384 → 0.8385 | 340 → 343 | 35 → 28 | 9 → 6 | 3 → 1 |
| A06_31 | 0.7895 → 0.8003 | 934 → 939 | 41 → 29 | 98 → 93 | 27 → 26 |
| A06_61 | 0.8561 → 0.8611 | 879 → 878 | 17 → 22 | 67 → 69 | 14 → 12 |

Of 2,346 measured nuclei, 26 gained an assignment and 19 lost one. All IDs, source rows, depth flags and eight likely two-layer pairs survive. There are no synthetic nuclei or DAPI-based additions. A vacancy refers to the assigned owner and multiple occupancy counts the points actually inside. This distinction matters where an unassigned deep nucleus is visible. The 5 µm movement bound was retained. The largest displacement from a finite independent basal projection was 4.95 µm. The 14 initially deferred rows have no finite starting projection and were checked separately against the tissue volume.

**Registration was enabled for these results.** The stored specimen-specific XYZ translations in µm are (−2.4, −2.4, 0) for A06_25, (−2, −2, 0) for A06_31 and (−2, −2, 0) for A06_61. The offsets are estimated independently and added only to measured coordinates. The registration decision is held constant across the comparisons. The runner defaults to off.

## Experiments on 2026-12-17

1. **Projection and initialization.** Kept the basal trajectories and curvature calibration. Recomputed the apical sampling paths and TIFF intensities on the smoothed lumen. Repeated the apical membrane and nucleus tracking using the new physical coordinates, with the original 3D direction field and per-vertex depth intervals as priors. Confirmed each final path begins at the registered nucleus and ends on the new surface. Tested five initializer settings per side. The graph takes 55% of the original site value and 45% of a local area-weighted average of the subdivided field. Continuous side scores then interpolate directly inside the 16 child triangles of each parent. Raw quality stays separate from enhanced contrast.
2. **Shared polygon fitting.** Fitted straight sides and topology before using nuclei. Retained the curvature-dependent shape prior, recomputed wall paths toward the new lumen, fitted two rounds of transverse profiles, and surveyed internal dividers using the corrected surface and the earlier narrow depth bands. A two-sided basal basin was combined through its less supported interface. One annular apical region encircled a crypt neck. Surrounding labels were extended intrinsically with extra cost on bright signal. No missing intensity was filled. Alternate chart orientations rescued some steep folds. Twelve ambiguous patches on A06_31 were withheld and the 28 sides of the resulting opening were held fixed. One additional apical patch in A06_25 has no reliable containment chart.
3. **Basal assignment.** Reused the independent measured 3D basal path priors, then rebuilt the motion candidates and their membrane crossing costs. Repeated pre-assignment splitting, matching, locks, joint motion and topology, crowded and elongated splits, and last-pass vacancy moves. Two combined trials reached stage 20 on every organoid. The open trial accepts additional minima and uses a narrower 0.19 µm strip half-width with 17 samples. The verified trial requires seed corroboration, uses the earlier 0.25 µm strip and 13 samples, lowers the assignment margin from 1 to 0.82 µm and permits lower-gain splits. The trials bundle parameters. Select the lower count of ordinary unmatched nuclei, breaking ties by better pre-sharpening ridge agreement and then fewer vacancies. This chose verified seeds for A06_25 and A06_31 and open seeds for A06_61. No hand-picked locations enter selection.
4. **Cross-surface and volume review.** Repeated the layer, conflict, vacancy and local reconstruction checks for both basal trials. Retested the selected trial with a stricter apical rule. A candidate needs the existing supported-ridge test plus positive contrast in both unsharpened depth halves. Each half must have at least 80% valid samples, a rise above 0.02 at 35% of the 15 positions and a clipped mean rise above 0.012 against flanks 0.65 µm away. This reduced the split count from 38/103/98 to 14/61/56. Replaying all downstream reviews left basal geometry, positions and assignments identical in the three comparisons. That permits reuse of the final basal profile fit after checking the arrays, cycles, edge tables, positions and assignments. The exported apical IDs and pair tables come from the stricter review.
5. **Final alignment.** Compared two owner-preserving passes with a finer three-pass fit. The latter changed overall agreement by less than 0.001 for the selected networks. Two passes are the default. In the open-seed fit, disabling sharpening for just the final alignment also changed agreement by less than 0.001. Any improvement over notebook 35 reflects the whole refit. It cannot be attributed to deblurring alone.

## Apical tradeoff

| Sample | Previous → current unlocated nuclei | Previous → current multiple patches | Direct agreement | Allow shape alone | Require both depth halves |
|---|---:|---:|---:|---:|---:|
| A06_25 | 4 → 3 | 57 → 69 | 0.6426 | 0.6209 | 0.6363 |
| A06_31 | 69 → 28 | 156 → 176 | 0.7519 | 0.7254 | 0.7391 |
| A06_61 | 21 → 6 | 153 → 162 | 0.7793 | 0.7573 | 0.7683 |

The smooth-surface refit locates more endpoints while leaving more multi-occupied patches. Direct containment has the highest ridge agreement, with more unresolved crowding. The two-band policy gives a compromise. A hit is an endpoint in one polygon. It does not establish that the biological cell was tracked correctly. The old and new lumens have different geometry, so ridge scores in this table compare only fits on the new surface. Paired basal and apical area estimates are still premature.


## Visual checks and limits

- A06_25 location 169 now has a flatter boundary closer to the upper ridge.
- At A06_31 location 706, the new division separates the central pair. Part of the divider has weak support and the lower pair is unresolved. Locations 485 and 872 show a mix of improved and displaced lines. The cluster at 859 still spans an ambiguous, curved ridge.
- At A06_61 location 588 an edge still runs across a dim interior. A neighboring empty patch has weak support on part of its rim. Location 219 also has an uncertain junction. These areas remain useful counterexamples.
- At apical A06_31 location 466 the shape-only trial draws an extra diagonal through a dim interior. The two-band test withholds it. Crowding can be a better description of uncertainty than a confident split.

## Robustness checks

The change in agreement depends on the distance tolerance and the surface region. At 0.50, 0.75 and 0.95 µm the changes for A06_25 are +0.14, +0.01 and −0.09 percentage points. For A06_31 they are +2.19, +1.08 and +0.73 points. For A06_61 they are +1.31, +0.50 and +0.25 points. Where confidence in directional blur is at least 0.5, agreement at 0.75 µm changes by −0.65, +1.29 and +0.64 points respectively.

The saddle comparison uses Gaussian curvature below −0.001 µm⁻² and the nearest original mesh vertex. The narrower profiles reduce the minimum clearance and flank distances along the compressed principal direction according to the calibrated local stretch. The previous-owner control starts from the earlier final assignments, reruns the wall trajectories to the smoothed lumen and aligns the original shared edges against dense corrected Bcat. All previous owners and containment IDs were checked.

| Sample | Previous saddle | Refit with previous owners | Rebuilt | Rebuilt with narrow profiles |
|---|---:|---:|---:|---:|
| A06_25 | 0.5676 | 0.5643 | 0.5998 | 0.6010 |
| A06_31 | 0.8503 | 0.8482 | 0.8329 | 0.8330 |
| A06_61 | 0.8673 | 0.8662 | 0.8645 | 0.8643 |

Narrow profiles did little for A06_31. Keeping the old network recovered most of the lost local agreement. Inspect the previous-owner alternative before relying on saddle contours. A next experiment could test competing sets of shared edges inside a small neighborhood with its exterior held fixed. No sample-specific exceptions were applied. These are exploratory fits to three specimens. The same images informed parameter choices and scoring, so the scores cannot establish cell identity, true boundary accuracy or performance on new specimens.

## Reproduction and artifacts

Use the SphericalHarmonics environment from the project root. This experiment uses the upstream TIFFs and cached geometry, motion, calibration, registration and trajectory products of the previous notebooks. In particular it expects the registered path priors of notebook 35, the basal samples of notebook 36 and the smooth lumen of notebook 37. The command below selects per-specimen automatic registration explicitly. Omit the option for a separate off run. The report and notebook read the automatic study.

```bash
export PYTHONPATH=src:scripts
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=2
python scripts/run_bcat_refit.py run day4p5_A06_25 day4p5_A06_31 day4p5_A06_61 --registration auto
python scripts/inspect_bcat_refit.py
```

The runner resumes named experimental checkpoints. To change the input files or the parameters of an existing variant, use a fresh output directory or move the corresponding trial aside before recomputing. Run specimens serially on memory-limited machines. The refit reads TIFF data, while the review notebook uses the small saved tables and mesh arrays.

- `exports/bcat_refit/comparison.csv`, `audit.csv`, `assignment_changes.csv` and `sensitivity.csv` contain the stage and robustness checks.
- Each `exports/bcat_refit/day4p5_A06_*/selection_auto.json` records registration, the selected network and its export path. The corresponding `paired.json` links to the cross-surface, volume and tissue intermediates.
- `basal/*/auto/` contains the assignments and proposal histories. A suffix of `+ridge` identifies the more conservative apical policy. A `_closed` or `_repaired` suffix identifies a connectivity repair.
- `apical/routes_auto/` retains the trajectory comparisons. The smoothed surface, dense projection and direction trials are in the parent directory. The apical fit records `omitted.csv` and reports unavailable cells separately from vacancies.
- Basal polygon areas in the review tables are tangent-plane estimates. Apical areas use face-center quadrature on the smoothed surface. Do not divide one by the other as a measurement of physical area ratio.

