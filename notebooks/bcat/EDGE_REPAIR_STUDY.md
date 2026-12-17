# Basal edges after notebook 39

[Notebook 40](40_basal_edge_repairs.ipynb) opens at A06_31, 303/984. Run the first two code cells for the live comparison. For a printable review, see [A06_31](../../exports/bcat_contours/day4p5_A06_31/40/views.pdf) and [A06_61](../../exports/bcat_contours/day4p5_A06_61/40/views.pdf). Each row shows the same Bcat image alone, with the old fit and with the new fit. Orange marks the disputed reference side or perimeter. The [case table](../../exports/bcat_contours/repairs.csv) contains one row per reported location.

## Why the earlier fit stopped

I replayed the last straight split and pair passes from notebook 39. Both reproduced the saved cycles and junctions on A06_31 and A06_61 to within 0.0000001 µm. The table records the last relevant decisions. An earlier error can also contribute. Subsequent endpoint adjustment and curve fitting in notebook 39 could move an edge but could no longer change its neighbors.

| Last decision in 39 | Missing | Extra | Placement |
| --- | ---: | ---: | ---: |
| No straight cut reached 0.55 support | 30 | | |
| Area and side count excluded the patch | 2 | | |
| Patch already changed or created later | 3 | | |
| No candidate cut reached evaluation | 3 | 4 | |
| No valid improvement above 0.90 | | 10 | 22 |
| Pair or neighbor locked after another edit | | 4 | 3 |
| No finite geometry score | | 1 | 1 |
| Existing support or very short side | | 2 | 1 |
| Edge created during the last pair review | | 1 | 1 |
| **Total with identifiable geometry** | **38** | **22** | **28** |

A06_31 575/211 has only 211 in the reference. Its image and neighborhood are included, without inferring the other ID. A06_31 924 is scored separately as a region.

Three problems recurred.

* A straight line through a bend could put much of the candidate in the dark interior. Some patches had only one or two admissible chords. The old search also excluded adjacent sides. In A06_61, 97 had no candidate at all, 523 failed the size and degree test, and 910 and 828 were skipped once neighboring edits changed them.
* Every flagged extra pair held one projected occupant in total. The late pair pass could replace a shared side, but removal had only been available in an earlier, restrictive fragment review. Replacing a side is usually an unattractive operation if the correct result is one cell.
* Many local alternatives looked poor because moving two junctions also straightened the surrounding contour. In A06_31 the last review locked 303/984 after another edit. Its elongated union also made the intended diagonal hard to propose. A06_61 392/681 had no finite score in four trials. Simply decreasing the acceptance threshold could not address either case.

## Revised fit

The same parameters apply to every patch. The list of review IDs is confined to the inspection script. The starting network is the dense basal fit from notebook 39, including its shared curves. The new steps run before later assignment refinements.

1. **Interior paths** — Work in a local tangent chart. Sample the perimeter every 0.40 µm or more finely, including 0.30 µm spacing when several points are present. Try straight and gently bowed paths between sampled sites. Compare 18 interior samples to both flanks, reward continuous contrast and penalize imbalance between halves. Check area, perimeter, entry angles, clearance, sheet membership and crossing. Review both children after a split.
2. **Neighboring pairs** — Temporarily remove a weak side and preserve the original outer curves through the old junctions. Compare keeping, joining and dividing the union again. Scale the geometry terms to nearby cell area. Narrow, elongated unions can fit a long diagonal closer to the rim. A degree cost limits implausible topology. A cut across adjacent sides is exceptional and requires two separated projections, high coverage, a compact child and favorable entry angles. Four such cuts were accepted in the first review across all three specimens.
3. **Joint alignment** — Optimize natural cubic splines with a common variable at each junction. The objective rewards a bright center relative to transverse controls and penalizes bending, stretching, displacement and acute junction angles. Lift the paths onto mesh triangles. Revert invalid local changes and verify the resulting network.
4. **Second review** — After alignment, retry pairs and interiors. In this search only, clip intensity at 1.5 and apply a power of 0.64 to expose faint walls. Require sustained contrast for an unseeded split. The final spline fit uses the unchanged notebook 39 field. The power transform is absent from both the displayed field and the scoring reference.

**Nucleus registration is ON.** Each organoid uses its own notebook 38 estimate. The XYZ translations in µm are (−2.4, −2.4, 0) on A06_25 and (−2, −2, 0) on each of A06_31 and A06_61. These are measurements for these specimens only. The recommended fit takes the original registered reference projections before matching. The strongest projection on each side contributes a vote weighted by surface confidence and distance from the candidate. A deep point can help without forcing a cut. A single projected point can support joining fragments. A missing nucleus provides no such vote. The Bcat-only branches omit coordinates during geometry fitting. All comparisons then run the same registered one-to-one matcher with geometry fixed.

## Outcomes at the reported sites

| Measurement | A06_31 | A06_61 | Combined |
| --- | ---: | ---: | ---: |
| Missing-edge groups now spanning at least two patches | 13/15 | 23/23 | 36/38 |
| Extra sides with less than 25% of the original interior retained | 10/10 | 12/12 | 22/22 |
| Higher local alignment around measurable placements | 13/15 | 11/13 | 24/28 |

**Missing walls.** The first review directly split 34 reported interiors. The second review separated A06_61 419 by replacing a neighboring divider and split 825 along a faint arc. The original points were kept fixed for this measurement. A06_31 947 and 692 remain together. At 947 the leading path in both reviews has zero separation vote. At 692 the initial separating path has only 4 of 18 samples with adequate contrast, and the later leading path has little separation. Neither was forced. A06_61 591, 883 and 902 each contained six projected points. These now occupy three, three and four regions respectively. Some of these nuclei may belong to another layer.

**Extra walls.** The first pair review directly removed 21 of the 22 disputed sides. At 850/912, joining 267/850 left a hook around an isolated bright feature. The second review replaced the long detour. The local alignment measure fell by 0.75 percentage points despite the disappearance of that side. Retention uses the old side interior, excluding up to 0.85 µm at either end. It counts length still within 0.5 µm of a parallel side, allowing 30° in direction. Only 57/1074 and 266/542 retained any appreciable trace, 7% and 21%.

**Placement.** The diagonal at A06_31 303/984 and the wall at A06_61 392/681 are useful successes to inspect. The four local score decreases are A06_31 649/621 and 398/662, and A06_61 460/768 and 347/448. The central lines at 218/1069, 649/621 and 258/694 moved very little, with median distances to the new contours of 0.03, 0.06 and 0.09 µm. Two of these neighborhoods improved through changes to other edges. A06_31 924 improved from 51.6% to 60.5% within 15 µm. Short links across faint interiors remain uncertain.

These diagnostics answer different questions. Splitting a group does not certify every child, a new contour may replace a deleted side, and neighborhood improvement cannot certify a particular divider. The case table gives the replayed reason in `gate`. The column `test_on_final_straight_geometry` is a separate retrospective test after nearby junctions moved. `first_edit` and `late_edit` refer to direct decisions for the old patch or corner pair. A blank can reflect an indirect change. `first_change` is the first recommended stage separating a group or reducing retained length below 25%.

## Experiment log

Each score is the harmonic mean of two measures. The first is the fraction of line length within 0.5 µm and 30° of an unsharpened ridge. The second is the fraction of weighted ridge samples recovered by a side within the same tolerances. The input field and scoring peaks are related. These are signal agreement measures, with no independent ground truth. Scoring uses fixed physical neighborhoods of radius 5 µm for edges, 8 µm for patches and 15 µm for the region. Neighboring views overlap.

| Checkpoint | A06_25 | A06_31 | A06_61 | Assigned | Vacant | Multiple |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 39 reference | .7336 | .7101 | .7642 | 2,018 | 228 | 245 |
| Bcat only, splits and pairs | .7390 | .7212 | .7729 | 2,030 | 195 | 236 |
| Same settings with projected points | .7407 | .7180 | .7697 | 2,085 | 165 | 199 |
| Pairs first, looser thresholds | .7395 | .7163 | .7698 | 2,086 | 164 | 197 |
| Flexible splines on the first assisted search | .7844 | .7577 | .8046 | 2,086 | 164 | 201 |
| Stiffer splines on the same search | .7817 | .7556 | .8025 | 2,086 | 164 | 200 |
| Wider cut search and spline fit | .7822 | .7585 | .8048 | 2,087 | 162 | 195 |
| Guarded pairs before alignment | .7416 | .7222 | .7714 | 2,084 | 153 | 198 |
| Joint alignment, `regular` | .7827 | .7584 | .8050 | 2,084 | 153 | 199 |
| Ordinary second review, `repeated` | .7844 | .7586 | .8039 | 2,092 | 154 | 192 |
| Faint wall review and alignment, `checked` | .7837 | .7557 | .8033 | 2,104 | 159 | 183 |

* **First trials.** Bcat alone separated 11 of the 38 original groups and displaced 8 of 22 extra walls under the retention test. Giving the same search access to fixed projections raised those counts to 32 and 17. These examples were selected for occupancy problems, so the improvement should not be extrapolated to all cells. Reversing the order with more permissive thresholds made little difference.
* **Geometry.** The largest gain in whole-surface alignment came from moving junctions and curves together. Broader proposals helped elongated cells but could create acute angles. Guarding the degree cost and jointly fitting the curves brought the A06_31 count of triple junctions with an angle below 40° from 58 before alignment to 31 after, compared with 24 in notebook 39.
* **Additional search.** The ordinary second review separated 35 groups and displaced 21 extra sides. The faint-wall variant also recovered the last extra trace and one more group. The two variants differ in cutoffs as well as contrast. I selected `checked` for the extra recoveries. Relative to `regular`, this costs 0.27 and 0.17 percentage points of alignment on A06_31 and A06_61 and adds six vacancies overall. Across the 38 missing-wall sites, alignment fell in 11 neighborhoods despite the additional separations. Inspect 752 and 366 in particular.
* **Stopping rule.** The final 72-step cap was reached in A06_31 and A06_61. The physical checks reverted 36, 174 and 93 junctions on A06_25, A06_31 and A06_61 respectively. I repeated the last solve from the same `sensitive` networks allowing 160 steps. It converged in 64, 87 and 143 iterations, changing whole-surface alignment by less than 0.01 percentage points in each case. The 99th percentile distance from the longer run's segment midpoints to the nearest saved midpoint was 0, 0.012 and 0.031 µm. This check is in `convergence.csv`. The notebook retains the original capped results.

### Generalization and limitations

A06_25 has no requested sites in this round and improved by 5.0 percentage points overall. Outside the union of identifiable requested regions, alignment rose from 71.8% to 76.0% on A06_31 and 77.9% to 81.6% on A06_61. The same three specimens informed algorithm development. None is a new independent test sample.

The fraction of sides offset 0.5–1.5 µm from a parallel ridge decreased on all three organoids. Transverse proximity increased when including junctions and decreased more than 1 µm from endpoints. The fraction of polygons with five to seven sides fell from 94.1% to 89.5%, 91.6% to 89.0% and 94.2% to 94.0%, respectively. The geometry diagnostics use tangent polygons. Physical areas for comparing basal and apical sides will need integration over the traced surface regions.

All 2,346 rows and second-layer flags were retained. Vacant means no assigned nucleus. Multiple counts patches with more than one projected point, including unmatched points. Matching stays one-to-one. The later assignment and apical conflict stages were left untouched. Use notebook 38 for their previous full results.

## Reproduction and files

Use the existing notebook 39 checkpoints, including `fine/ends_arc/nuclei.csv`, from the project root. With SphericalHarmonics, the following commands reproduce all comparisons one specimen at a time.

```bash
export PYTHONPATH=src:scripts
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=2
python scripts/run_bcat_repairs.py all
python scripts/inspect_bcat_repairs.py --score --replay --atlas --convergence
```

Use `fit` in place of `all` for the recommended branch only, or `signal` for the Bcat-only control. An optional specimen name such as `day4p5_A06_31` follows the action. The inspection script expects the complete study. Run `python scripts/inspect_bcat_repairs.py --check-geometry` in organoid-gnn with libigl for the extra physical checks.

Each `exports/bcat_contours/day4p5_A06_*/40/` contains the summary, individual scores, location history and geometry checks. Keep `checked/model.npz` and `checked/curves.npz` together when restoring the selected fit with `run_bcat_repairs.restore`. The viewer reads the saved segment network, edge and patch tables and matching results. The `guard1`, `guard2` and `sensitive` directories contain proposal decisions. The two requested organoids also have `replay.csv` and `views.pdf`.

All 60 specimen and stage combinations passed the triangle and continuity checks. The matching audit verified containment and uniqueness. The segmentation, tracking and assignment regression suite passed 200 tests with two skips. The executed notebook and the 15 viewer choices on all three organoids were checked.
