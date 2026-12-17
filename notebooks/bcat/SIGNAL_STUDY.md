# Directional Bcat signal study · 17 December 2026

[Notebook 36](36_bcat_signal_both_surfaces.ipynb) shows the six surfaces, matched crops and test results. The largest visible improvement comes from sampling the TIFF more densely. Keep the twice-subdivided signal as a reference and the guarded correction as an optional second field. No fitting, assignment, new trajectory optimization or coordinate offset was applied. All three organoids used the same algorithm with the same physical scales for a given side. No patch IDs enter the detector, restoration or evaluation.

## Measurements

All entries are percentages. Sampling is the reduction in area-weighted absolute interpolation error from the original mesh to two subdivisions. Direction is the reduction in held-out mean absolute log-width error when including local orientation. Broad and narrow give reductions in mean transverse width at fixed peaks in the native images. Area is the fraction changing by more than 0.02 in local intensity. Added blur is the reduction in whole-surface absolute error on a deliberate perturbation after repeating detection.

| Organoid | Side | Sampling | Direction | Broad | Narrow | Area | Added blur |
|---|---|---:|---:|---:|---:|---:|---:|
| A06_25 | basal | 91.17 | 15.07 | 7.15 | 1.73 | 8.65 | 1.42 |
| A06_25 | apical | 92.18 | 11.25 | 3.76 | 1.17 | 2.04 | 1.15 |
| A06_31 | basal | 89.07 | 14.68 | 5.90 | 1.45 | 6.08 | 4.79 |
| A06_31 | apical | 92.07 | 4.43 | 4.61 | 1.03 | 3.39 | 3.08 |
| A06_61 | basal | 89.03 | 18.54 | 6.99 | 1.87 | 9.09 | 5.91 |
| A06_61 | apical | 92.07 | 8.58 | 4.71 | 1.20 | 3.83 | 2.86 |

The sampling and width reductions measure different things. Better interpolation can recover detail in an estimated projection even when the trajectory itself is wrong. A narrower line may still be misplaced. The only known targets here are deliberately perturbed measurements and direct samples along estimated tracks. The same three specimens informed development. Spatial holdouts share the underlying volume, contrast normalization and possibly parts of a wall. Neighboring profiles are correlated. Independent organoids and traced boundaries are needed to measure segmentation accuracy.

## 1 · Sampling

Starting from the saved optimized basal tracks and the apical joint mean used by the apical fitter, replay the band integration at every original sample. Use the corrected tissue label during interpolation. The maximum difference from the saved mean was 0.00098 in raw intensity. The original means are kept verbatim. Each triangle has four children per subdivision. Internal points use the original vertex trajectories and barycentric weights. Align unequal tracks by cumulative integration weight and sample the volume at the blended quadrature positions. Save the two halves separately by cumulative weight. The halves can share a slab. The original geometry is unchanged and old vertices retain their IDs.

Use one random interior probe per original triangle with seed 132. All levels are scored at the same locations, with at least 99.70% common area. The first subdivision already reduces error substantially. The second brings the representation to about 1.15 million basal and 1.28 million apical points per specimen. This sampling density does not change the resolution of the original acquisition. Use the full mesh or local crops to see the second refinement. Local P10 and P90 for display and detection come from the original surface with a minimum contrast span. Neither adjustment changes the stored raw samples. Apical **Original sampling** displays the unfiltered joint mean on this common scale. Older viewers sometimes displayed an additional smoothed preview.

## 2 · Direction and confidence

Trace tangent profiles across adjacent connected faces. Stop at boundaries or steep folds. Estimate ridge direction from opposite bright arms in eight orientations and probe across each ridge at 0.25 µm basal or 0.20 µm apical steps. Measure width at half the prominence above the higher of the two valleys. Test opposing arms, the depth halves and central signal separately. A short gap candidate has strong arms and a locally weak center. The count is in sample sites, so a single interruption may contribute several sites.

Fit log width against a constant and the cosine and sine of twice the transverse angle. Bring directions into the same local tangent frame by rotating neighboring surface normals, then interpolate orientation tensors. The estimate is independent of polygon aspect ratio. Confidence accounts for angular coverage, effective sample size, residual, directional strength and agreement between depth halves. Broad and narrow groups require confidence above 0.35 and a transverse angle within 30° of the predicted maximum or minimum width axis.

Withhold about a quarter of spatial blocks, 4 µm basal and 2.5 µm apical, with seed 42. Check graph radii 8, 12, 16 µm basal and 4.5, 6.5, 8.5 µm apical. Direction improves prediction over the direction-independent estimate at every tested scale. Use the middle radii for a common setting. Local prediction also beat a fitted projected-Z model on all six surfaces. A 50/50 blend had small, inconsistent effects. Within confident regions with absolute normal Z component below 0.85, 90–97% of eligible basal area and 72–82% of eligible apical area had the broad direction within 30° of projected Z. Voxel spacing is 0.218 × 0.218 × 0.600 µm in XYZ. This association is compatible with directional acquisition effects. It cannot identify motion or a unique optical blur kernel.

## 3 · Correction and refinement log

1. **Ridge center.** Estimated excess variance from broadening over the local narrow width, capped the Gaussian standard deviation at 0.50 µm basal or 0.40 µm apical, and inverted only part of the blur. The frequency response penalizes second differences of the update and preserves constants. Compared mild, medium and strong inverses with a direction-independent width control. The latter sharpened narrow profiles more than broad ones. Strong inversion could increase error when supplied 1.4 times the true scale of a mild simulated smear. The first local support rule brightened centers almost exclusively. Signed maps showed little reduction on the shoulders.
2. **Full broad axis.** Applied the inverse along the estimated broad direction with nearby line support and agreement between depth halves. This reduced the shoulders as well. A positive cap that depends on direct local support eliminated increases above 0.10 at sites with support below 0.10 in the selected results. A separate continuity test requires opposed bright arms in both halves and evidence of a ridge in at least one half at the center. It never uses its own output to extend a line. Where both would brighten a dip, use the larger increase.
3. **Fine smoothing trial.** Estimated the local direction of least variation and tried reducing short ripples in the measured intensities. It improved the along-line fluctuation score but increased whole-surface error by approximately 5–12% on the extra blur test in combination with the inverse filter. Kept this trial in the viewer, disabled in the selected branch.
4. **Damping the update.** Smoothed the proposed sharpening increment along supported arms, without spreading the correction to inactive sites. Suppressed gap repair on already bright lines except at large relative drops. A brightness-only taper lost many real attenuations in the controlled test. This combination reduced fluctuation increases from 11–16% on average by side to 4–8% across the six surfaces. Fluctuation is the absolute difference from the mean of the two samples one step away along a ridge. The selected correction still has this cost. The brightest sample moved by at least two steps in fewer than 0.1% of all originally selected profiles on each surface. This is a local peak check over five samples. It does not measure changes to fitted vertices.

### Deliberate degradations

- Added Gaussian blur with a maximum standard deviation of 0.40 µm basal and 0.32 µm apical, scaled by the length of the projected X axis. Repeated direction estimation on the altered field with no axis hint. On regions with absolute normal X below 0.6 and initial width ratio below 1.17, 95–96% of the eligible basal area and 64–76% of apical area recovered an axis within 30° of projected X. Native anisotropy can compete with the added signal. Whole-surface gains were modest, particularly on A06_25.
- Attenuated small disks around isolated bright peaks toward their measured local flank level. Re-estimated direction and arm support locally. Tested the continuity component alone. For attenuation of one depth half, the mean reduction in central error was about 13–14% at the smaller radii (0.22 and 0.176 µm basal and apical) and 6% at the larger ones (0.45 and 0.36 µm). With both halves attenuated, five of 15,412 trials received increases above 0.001, two above 0.02. These were larger basal discs. The controls reuse centers at two radii. A true absent membrane has no guaranteed reconstruction.
- No original site with local intensity below 0.20 crossed 0.46 in the final branch. No missing value became a measurement. The numerical scores reward different properties. Avoid choosing a sharper image solely because the estimated width drops.

## Visual review

The upper regions of A06_31 basal 485 and A06_61 basal 588 and the parallel lines in A06_31 basal 872 benefit most visibly from sampling. The top of 588 still has fine serrations. Some of the possible separators in 706 and 859 remain dim or curved. A06_25 basal 169 has a weak horizontal band. The filter leaves much of it alone. Apical 37 in A06_25 and 48 in A06_61 illustrate the narrow red center and blue shoulders in the signed maps. The narrow sheet at A06_31 apical 803 contains a broad bright spot whose interpretation remains uncertain. At apical 166 and 422 the continuity gain acts on short segments amid bright junctions. Inspect both depth halves and dense sampling before relying on such connections.

## Reproduce and inspect

Use the SphericalHarmonics environment at the repository root. Generation uses NumPy, SciPy, pandas, tifffile and Numba alongside the existing project environment. The optional `bcat-signal` extra adds Numba. Opening the cached viewer needs no Numba or TIFF access. The generation script reads the existing projection caches, registered volumes, tissue masks and trajectory data. The inspection step also reads the notebook 31 reference and original apical patch locations. Re-running a phase replaces that phase's artifacts in this study.

```bash
export PYTHONPATH=src:scripts NUMBA_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
for phase in project profiles estimate correct challenge inspect stress
do
    python scripts/run_bcat_signal.py "$phase" || exit 1
done
python -m unittest discover -s tests -p test_bcat_signal.py
```

Use `--names day4p5_A06_31 --sides apical` for one surface. The optional `evaluate_stress` phase reuses the saved synthetic detector results. All outputs live under `exports/bcat_signal/day4p5_A06_*/{basal,apical}/` and take about 3.7 GiB together, outside version control.

- `source.json`, `level0.npz` through `level2.npz`, `probes.npz` and `sampling.csv` record inputs, geometry, raw means and checks. The `signal` columns are full mean and the two depth halves.
- `contrast.npz`, `profiles.npz`, `width_model.npz`, `direction.npz`, `fringes.npz`, `local.npz` and `locations.npz` retain the diagnostics and bookmarks. `orientation.csv` and `width_check.csv` report spatial checks.
- Use `level2.npz` for XYZ and triangle order. `corrected.npz` contains the selected estimate in original intensity units as `mean` and in normalized units as `images`. Other keys are additive increments to `contrast.npz['images'][:,0]`. `selected` is the net update, `regularized` is sharpening alone, and `bridge` is the independent continuity proposal. The existing polygon pipeline reads none of these.
- `measured.npz`, `curves.npz` and `corrections.csv` contain native profile summaries. Whole-surface columns in the CSV repeat across orientation groups. `challenge.csv`, `stress.npz` and `stress.csv` document the controlled comparisons.

The next fitting experiment can sample both dense fields at identical locations on existing mesh triangles. Evaluate whether they improve boundary positions relative to held-out membrane evidence before changing the fitting defaults.
