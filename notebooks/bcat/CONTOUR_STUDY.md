# Basal membrane contours · 17 December 2026

[Notebook 39](39_basal_membrane_contours.ipynb) starts on the recommended **fine / ends_arc** fit. The corrected Bcat field, physical surface and calibration are from notebooks 33 and 36. Notebook 38 is the reference for the user’s patch IDs and registered candidate projections. Its original results remain intact. The new basal fitter has no nucleus positions, occupancy term, apical labels or patch-specific exceptions. It uses the same policy for all three specimens.

## Reading the comparison

The images behind both fits use identical color limits. The local gain can be toggled back to the notebook 38 field for display. Switching backgrounds leaves the contours fixed. The old geometry provides camera positions only. Within each view, a pair is centered on its old shared side, a group on the union of its interfaces, and a single patch on the length-weighted center of its perimeter. The [A06_31](../../exports/bcat_contours/day4p5_A06_31/views.pdf) and [A06_61](../../exports/bcat_contours/day4p5_A06_61/views.pdf) atlases include the original location labels. Every figure uses a connected front-facing portion of the mesh.

The 86 distinct supplied groups include 398. Seven were disconnected in the saved final fit. These have separate cameras for each connected subset, identified by the suffix after the dot. They are excluded from the pooled requested regions. The A06_31 groups are 455/708, 650/764, 555/816/135 and 339/936/829. The A06_61 groups are 581/344/879, 484/295/581 and 717/833/448. The separate view of the largest gap in the projections is a diagnostic.

**Agreement with visible signal.** Use the peaks detected before sharpening, with depth persistence and support weights from notebook 36. Sample the physical contour at intervals of at most 0.15 µm, weighting by length. For each contour point check the nearest peak. For each peak check the nearest contour point. The aligned score is the harmonic mean of the two hit fractions. A hit requires distance ≤0.50 µm and an absolute dot product below 0.5 between the segment tangent and the peak’s transverse axis, approximately a 30° tolerance. Distances use XYZ. A nearby fold or junction can confuse this measure. Shorter distances alone can reward a line crossing the ridge. The additional directional check reduces that problem.

| Region | 38 final | 39 initial | Parallel offset, 38 → 39 | Transverse, 38 → 39 |
| --- | ---: | ---: | ---: | ---: |
| A06_25, whole | 69.7% | 73.4% | 9.16 → 7.56% | 3.11 → 2.85% |
| A06_31, whole | 64.1% | 71.0% | 10.01 → 8.47% | 3.31 → 2.82% |
| A06_61, whole | 72.4% | 76.4% | 7.49 → 6.63% | 3.41 → 3.23% |
| A06_31, connected requested regions | 50.7% | 69.3% | 9.83 → 8.46% | 4.26 → 2.91% |
| A06_61, connected requested regions | 56.2% | 69.8% | 8.33 → 8.14% | 3.83 → 3.27% |

Parallel offset is the fraction of line length 0.5–1.5 µm from a nearby parallel ridge. Transverse is the fraction within 0.5 µm of a ridge and over 60° from its direction. These are proxies. A junction and a mistaken crossing can produce the same reading. The combined requested regions use 5 µm balls around interfaces and 8 µm around single patches. Overlaps count once. Outside those regions, aligned scores rose from 65.4 to 71.2% on A06_31 and 74.0 to 77.1% on A06_61. A06_25 was a comparison specimen with no submitted examples. Its ridge agreement increased overall, but length farther than 1.5 µm from any detected peak rose from 13.9 to 14.1%.

Among individual connected groups with at least 20 reference peaks, scores rose in 42 of 44 A06_31 views and 33 of 33 A06_61 views. Four gains were at most two percentage points. The two decreases were 805/19 and 794/939 in A06_31. The sparse groups 593/173 and 578/887 stay available for visual review. Views overlap and include neighboring edges. An improved neighborhood score cannot certify the highlighted divider. There is no independent test cohort or ground-truth segmentation.

In the final side-by-side views, the central divider at 805/19 still cuts across a dark interior. Moving the upper junction left and the lower one right made it more oblique and the score fell 5.4 percentage points. At 794/939 the upper contour follows the bright bend closely, but the new diagonal below it runs through a weak region and misses a short bright line on its left. That score fell 3.1 points. Both illustrate a limitation of adjusting one divider at a time when the surrounding junctions are also uncertain.

## Experiment log

| Geometry on the fine initialization | A06_25 | A06_31 | A06_61 |
| --- | ---: | ---: | ---: |
| Straight polygons | .6222 | .5750 | .6527 |
| Move shared junctions | .6949 | .6465 | .7232 |
| Fit curves to that connectivity | .7264 | .6849 | .7479 |
| Two pair reviews and curves | .7343 | .6978 | .7578 |
| Fragment and interior review, angle controls and curves | .7293 | .7002 | .7577 |
| Four-cell exchanges and curves | .7298 | .7022 | .7594 |
| Stricter second divider search and curves | .7291 | .7037 | .7625 |
| Further pair review and full ridge score | .7320 | .7079 | .7632 |
| Refit inferred endpoints and draw curves | .7336 | .7101 | .7642 |

Each curved column entry starts from the straight version of that stage. Later topology proposals use the straight network to keep their energy comparisons consistent. The exported final curves are shared and are used for containment. Cell shape and area diagnostics in the fitting tables refer to tangent polygons. They are unsuitable for physical basal-to-apical area ratios.

1. **Weak signal and seeds.** Estimate local spread and agreement of the two depth halves by mesh diffusion at 4 µm. Allow up to 2.5× gain on excess intensity where structure repeats. Preserve unmeasured samples and the original quality for later review. The previous quality floor could veto a seed even after contrast enhancement. In the 15 µm gap view, the permissive notebook 38 watershed produced one seed. Gain alone gave three, repeated structure gave ten, and finer smoothing gave eleven. We tested five seeding policies. The selected one uses 0.54 µm smoothing, 0.085 prominence and 2.7 µm spacing. The sharper alternative produced more tiny fragments and more matched nuclei, with lower whole-surface ridge alignment.
2. **Continuous shape.** Search affine offsets on 19 transverse profiles per side. Compare center intensity to both flanks, penalize displacement and tilt, and solve jointly for shared corner motion. Resample before the next update. Use the existing curvature-adjusted shape prior. The local tangent planes are lifted back to the physical triangles. A cubic normal deflection has two free coefficients, zero displacement at the endpoints, up to 1.3 µm sag and a slope bound of 1 in the recommended fit. The straight alternative remains available. A shape check rejects new acute bends, and crossing or invalid projected regions trigger local rollback.
3. **Wrong connectivity.** The first trials tracked some ridges well while still drawing diagonals through them. Remove a weak divider temporarily and search alternative cuts of the union. Bright slivers consumed early shortlists, so filter by prospective child areas before ranking. Compare all changed sides, including the neighbors. Run a second pass after the surrounding patches change. Merge very small fragments only across weak boundaries. Check interior ridge support on larger polygons. Adjust the angles, then offer four-cell neighbor exchanges. A06_31 had 90 angles below 40° in the fine pair-only trial and 24 at the end. Acute angles remain possible.
4. **Recover missed edges.** After adjustment a supported line could span the whole polygon at 727/802, 641/948 and 869. Retry the divider test even on ordinary-sized patches when the ridge is strong and sustained. Raising the late support cutoff from .42 to .55 retained 2, 9 and 11 splits instead of 7, 19 and 15. The stricter trial avoided a drop on A06_25. A final pair review improved 835/862 but also changed an adjacent edge below 727/802. Inspect that entire region. The extra oblique segment at 641/948 looks credible, while a more vertical segment is uncertain.
5. **Endpoint and peak controls.** Clipping changes in the curve score sometimes flattened a bright peak into a shoulder. The full score modestly improved alignment on all three organoids. A synthetic honeycomb showed that removing one wall straightens two bends on the union perimeter. A new divider constrained to that perimeter can be too long. Refit the two endpoints in tangent coordinates with the other junctions held fixed. This recovered both synthetic corners within 0.1 µm and improved aligned scores by 0.10–0.22 percentage points in the real data. The remaining gains are small compared with the first alignment and connectivity changes.

### Dim region around 398

The nearest projected nucleus is 22.76 µm from the center of the largest gap. Within 15 µm of that point there are now 13 patch centers by mean corner position, compared with four in the 38 final fit. The default unsharpened detector found only 14 peaks there. Repeating the detector at fixed 2× and 3× contrast found 186 and 409 peaks. Their weighted coverage within 0.75 µm rose from 34.6 to 93.5% and from 29.8 to 90.7%, respectively. Boundary length rose from 81.5 to 185.1 µm, which can itself raise coverage. The provisional cells near the unmeasured holes deserve visual review. No nuclei were inserted, removed or inferred from DAPI.

## Matching on frozen contours

**Nucleus registration is ON in the saved matching audit.** Notebook 38 estimated translations separately. The XYZ offsets in µm are (−2.4, −2.4, 0) for A06_25 and (−2, −2, 0) for each other specimen. Run the geometry stage alone to omit registration and matching entirely. The contour fit reads no registered coordinates. The audit reuses the saved candidate points, costs and flags. It uses the existing first-pass matching objective and checks physical containment against the curved sides. This isolates geometry effects while keeping the candidate set fixed.

| Trial | Patches | Assigned | Vacant | Multiple projected nuclei |
| --- | ---: | ---: | ---: | ---: |
| 38 initial, first matching pass | 2,073 | 1,959 | 114 | 287 |
| 39 initial, first matching pass | 2,246 | 2,018 | 228 | 245 |
| 38 after all assignment refinements | 2,239 | 2,160 | 79 | 168 |

All 2,346 rows remain. The extra vacancies need attention. Some are expected in the missing-nucleus region, and some may be oversegmentation. Notebook 39 stops before the later geometry changes, shuffling and apical conflict resolution. Preserve notebook 38 for downstream assignments until the later stages have been evaluated with these curves.

## Reproduction

Use the SphericalHarmonics environment and existing upstream caches from notebooks 33, 36 and 38. Run from the repository root. The full experiment rewrites its own named checkpoints under `exports/bcat_contours`. The two previous studies remain separate.

```bash
export PYTHONPATH=src:scripts
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=4
python scripts/run_bcat_contours.py fit
python scripts/run_bcat_contours.py audit
python scripts/run_bcat_contours.py compare
python scripts/inspect_bcat_contours.py
```

The runner accepts specimen names after the action, such as `day4p5_A06_31`. The inspection script reads the completed three-specimen study. For the additional per-triangle audit, run `python scripts/inspect_bcat_contours.py --check-geometry` in the organoid-gnn environment with libigl. The plotting function `organograph.plotting.contour_review.atlas` writes the printable comparison for an individual sample.

Each specimen folder holds `scores.csv`, `summary.csv`, `locations.csv`, `geometry_check.csv`, `signal.npz` and the registration metadata. The recommended network is in `fine/ends_arc/`. Keep `model.npz` and `curves.npz` together for restoration. The lightweight viewer uses `network.npz`, `edges.csv`, `patches.csv` and `nuclei.csv`. The stage folders retain decisions, arc coefficients and intermediate fits. Notebook 39 reads these products without processing TIFFs.
