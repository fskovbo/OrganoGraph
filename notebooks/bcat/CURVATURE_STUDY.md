# Curvature-aware Bcat fitting and wall tracking

## Findings and inspection guide

Start with [35 · Basal boundaries and nucleus assignments](35_curvature_assignment_review.ipynb).
**Preserved assignments** updates the junctions twice and tests one small bow per shared side. It retains all 2,346 measured nuclei, existing owners, layer flags and connectivity. **Checked + aligned** rebuilds the network, verifies extra dividers against measured projections, reruns the assignments and applies the same two-step update. Use the second view to compare any notebook 31 location with the same physical region in the new networks.

Scores below combine the fraction of boundary length close to Bcat ridges with the fraction of ridge evidence close to a boundary. Higher is better. The original, preserved and checked columns refer to the optimized basal field. Saddle scores use K below −0.001 µm⁻². These are image agreement scores. They cannot certify the identity or true outline of a cell.

| Sample | Original | Preserved | Checked | Saddle original | Saddle preserved | Saddle checked |
|---|---:|---:|---:|---:|---:|---:|
| A06_25 | 0.8969 | 0.9175 | 0.9166 | 0.6487 | 0.6877 | 0.7542 |
| A06_31 | 0.8170 | 0.8452 | 0.8551 | 0.8670 | 0.8851 | 0.9282 |
| A06_61 | 0.8740 | 0.8937 | 0.9032 | 0.8822 | 0.9023 | 0.9393 |

**Recommendation.** Keep the two-step geometry change for existing assignments. Inspect the checked rebuild for narrow saddle cells, particularly A06_31 patches 485, 687 and 872 and A06_61 patch 219. The rebuild changes which nuclei have assignments with no net increase and adds three vacancies. In the small A06_25 saddle stratum, deeper agreement decreases. Additional divisions on a largely absent signal remain unreliable. Leave these alternative topologies available as hypotheses.

Use [33 · Initial fitting](33_curvature_aware_polygon_fitting.ipynb) for the shape prior and simulated mistakes. Use [34 · Lateral Bcat](34_lateral_membrane_tracking.ipynb) to see the raw cross-sections, path alternatives, reverse traces and evidence of failure. On 1,783 reserved edge pairs the new method improved basal-to-apical agreement from 60.1% to 66.4% and reverse agreement from 39.0% to 51.6%. The saddle-specific test uses different edges and asks whether the track follows withheld signal. The last sections of this log give the experiment sequence and output paths.

**Registration is enabled for the saved nucleus comparisons.** Add (−2.4, −2.4, 0) µm in measured XYZ for A06_25 and (−2, −2, 0) µm for A06_31 and A06_61. These are independent prior estimates for the three organoids. Future samples require their own registration decision. See the reproduction section for unshifted runs.

## Scope and reproducibility

Started 16 December 2026 in OrganoGraph at 9bc0974, with the notebook 32 investigation present in the working tree. This is a separate experiment under `exports/bcat_curvature/`. Keep the old workflows and measured inputs intact. The saved studies use the SphericalHarmonics environment with `PYTHONPATH=src:scripts` and one BLAS thread per worker.

### Plan recorded before fitting

1. Measure the stage 14 membrane-only fits and compare directional shape models. Predict the log width ratio on each organoid with coefficients fitted on the other two. Study sensitivity to curvature scale. Keep assignment data out of initialization.
2. Compare directional and ordinary watershed initialization. Measure retained sides and false subdivisions. Evaluate the membrane center objective, joint fitting, slight edge bends and topology changes separately. Include deliberately displaced and hidden edges.
3. Improve basal-to-apical Bcat trajectories, including tests against withheld measurements and competing nearby membranes. Apply only changes with measurable support. Refit and check downstream nucleus assignments and layer information separately.
4. Save full traces and intermediates. Inspect matched examples of good and bad fits. Record rejected approaches as well as improvements. Review by organoid and by curvature, including cells with a single correctly contained projection.

All three available samples and several difficult regions have been inspected before this experiment. Held-out organoids are a check on transfer within these data. The available fits are imperfect references. Agreement with them, signal-based checks on the same TIFF and assignment counts cannot establish biological accuracy. No new DAPI detection, synthetic identities, forced assignments or deletion of deep nuclei. Prior translations, where used for the assignment comparisons, are sample-specific and optional.

### 16:34 UTC · Baseline

The stage 14 initializer uses a 0.65 µm smoothing scale, 3 µm seed separation, weak-interface threshold of 0.30 and a soft lower area limit of 18 µm². Its initial geometry cost includes a penalty for aspect ratios over 1.42. Existing notebook 32 results suggest caution about applying directional geometry uniformly. Estimate the differential of the outward normal by local surface diffusion at 2, 3.5 and 5 µm. Use connected mesh paths throughout. Define curvature strata in µm⁻² with cut points at −0.003, −0.001, 0 and 0.001. The 6.5–8 µm band will be reserved for checking junction and edge movement. Four new narrow samples follow the existing tissue direction field.

### 16:40 UTC · Round 1, calibrating and stress-testing the watershed

The initial networks have 362, 890 and 803 polygons for A06_25, A06_31 and A06_61. The fitted log width ratio uses strong 5–7-sided membrane-only polygons with mean support ≥0.80 on the other two samples. Compared a circular prior, the geometric inward offset at 6 µm, a log response to negative curvature, a tapered offset and a square-root response to −K. Rotation between curvature scales is accounted for in the log ratio. With a fixed 2 µm curvature grouping the best equal-organoid log width error was 0.263 (2 µm, square root). The circular prior scored 0.414 and the simple offset 0.286. Fitted coefficients for the square-root model were 12.63, 12.77 and 12.77 µm. Cap the stretch at 3 and keep the prior soft. A06_25 contributes only five fitted patches below −0.001 µm⁻² at this scale. Small-sample caution is particularly important here.

Construct fixed evaluation sites from the optimized projection and the deeper 6.5–8 µm volume band. A site has normalized intensity ≥0.42 and a rise of at least 0.13 over both flanks at 1.15 µm in one of six orientations. Report length-weighted fraction of edge samples within 0.95 µm of a site and area/contrast-weighted site coverage by that edge set. Their harmonic mean rewards support and recall. Distances are clipped at 3 µm. These scores are proxies. A deeper membrane can be displaced physically. Compare vertex partitions with vertex partitions and continuous polygons with continuous polygons.

The first sweep compared independent spacing, independent diffusion, both with an area adjustment and shape-aware merge protection, and a stronger tapered treatment. On A06_31 the full treatment raised the saddle score from 0.9400 to 0.9471 but doubled the small regions (<12 µm²) from six to twelve. Diffusion alone omitted a degenerate A06_31 basin. A06_61 improved 0.9459 → 0.9539 and A06_25 slipped 0.7115 → 0.7071. As a result, tried a milder metric and two versions requiring that a new seed persist within 1.4 µm of a previous seed or lie in a strong, sufficiently dark basin. The latter check with the square-root prior gave 0.9474 on A06_31 with seven small regions and 0.9520 on A06_61 with two. A06_25 still decreased (0.7010). Carry forward ordinary initialization with adjusted geometry, the guarded and the more permissive initializers. Check whether different topology survives straight-edge fitting before choosing.

Files include `calibration.csv`, per-sample `shape.csv`, `frame_*.npz`, `bands.npz`, `sites.npz`, `watershed.csv` and per-variant `partition.npz`, including seeds and intermediate labels.

### 16:52 UTC · Round 2, shared edge motion and failure review

With the original initialization, changing only the shape energy gave little additional alignment. The guarded initialization lifted the combined saddle score on A06_61 from 0.8978 to 0.9261, but reduced direct single occupancy on A06_31 from 648 to 631 for fixed notebook 31 projections. The open variant created 83 empty regions instead of 66 on A06_31. Continue with the guarded variant, retain the original branch for comparison and measure the actual assignment pipeline later.

Investigated independent junction motion, a sparse joint fit, adaptive profiles with limits from nearby sides, and two mixtures with narrower bands. The first joint implementation could fail during the third flexible step on A06_31. Diagnostics showed that a frozen corner could still conflict with a moving neighbor. Backtracking now extends the frozen ring after unsuccessful halvings, always retaining the original positions on that ring. Verified the failure case on a copy. Calibration-scale changes invalidate old caches in apical preprocessing through a shared source hash. The existing outputs were left in place and the repeated baseline agreed exactly on projected coordinates and assigned patches for all samples. For experiments relying only on baseline tables, now read the frozen manifest directly.

A06_31 adaptive motion increased the whole-surface optimized score from 0.8155 to 0.8430. Adding 35% shallow bands changed it to 0.8387 and raised the deeper score from 0.6879 to 0.7170. Visual comparison on the guarded polygons showed that A06_31 patch 277 benefited at a bright junction, but the oblique interior line remained unmodelled. Patch 350 had evidence of a separate branch and 211 remained ambiguous near the chart limit. In A06_25, patch 128 gained a better upper edge while a lower line in 114 shifted away from the optimized peak. In A06_61, 561 improved at the left junction but the neighboring sides in 261 and 369 shifted toward competing ridges. IDs here refer to the guarded initialization. These are signal-selected extremes.

Displaced 60 disjoint sides per sample on copies and rebuilt their anchors. Of 180, 170 had at least 0.6 µm initial error after mesh validity checks. Median residual against the uncorrupted original was 0.172 µm after two independent steps, 0.195 µm for adaptive joint motion and 0.171 µm after three flexible joint steps. Median movement of untouched references was respectively 0.110, 0.091 and 0.147 µm. The lower residual of the flexible method came with more motion of good sides. The matched clean-versus-corrupted convergence error fell to 0.056 µm on that method. Reuse triangle charts between control copies and run large experiments serially. Running four comparisons with fresh meshes in parallel consumed most available RAM. Two runs were interrupted and resumed after reducing allocations.

### Round 3, following lateral Bcat

Sampled 120 source edges per organoid with putative matching apical edges from the previous independent fits, stratifying by basal curvature and support. This tests a selected subset, not the unknown correspondence of every cell. Starting at the source midpoint, evaluate the other end against its assigned reference side only after tracking. Require closest-segment distance under 1.5 µm and absolute tangent agreement above 0.70. Also fit while omitting every third depth plane and check interleaved rays there. The latter is a signal check within the same volume.

The fixed route started on 312/360 basal sides and matched 169. With more freedom and tilt, held-out rise improved, but 48 paths failed at the first voxel step. Every one was outside the tissue mask at that step and inside within 2 µm along the normal. Retry at half-micron increments with mask and orientation checks. Extend the far endpoint up to 2 µm along the local field to reach the surface. The balanced turning route reached 209 matches from basal starts and 138 in reverse. The fixed route with the same entry and extension reached 204 and 129. Of 70 saddle starts the forward match count rose from 18 to 29. Most of the improvement came from endpoint treatment. Faster turning improved interleaved contrast but reduced endpoint hits. Keep both metrics.

Three anchors per guarded side give 18,423 unlabelled basal-to-apical traces. Omit the deeper validation band from the route objective. Compare motion from local peaks alone, gentle and stronger 3D guidance, then permit a single smooth bow bounded by either 0.32 or 0.62 µm. Store all alternatives separately.

### 17:06 UTC · Round 4, endpoint ambiguity, negative controls and downstream comparison

Compared eight ways of predicting an internal divider after removing the shared edge and both endpoints from 60 well-supported pairs per organoid. The signal remains visible. This is a geometric reconstruction challenge. The wall is absent from the topology only. Count a reconstruction when a legal side is inserted and its disagreement is ≤1.5 µm. Shape alone recovered 84/180, ordinary geometry with signal 157, the directional version 152, and combining depth with the directional prior 152. A stronger ordinary penalty with a weak directional and near-band contribution gave 159 (56, 52, 51). Endpoint brightness bonuses hurt (147). Retain weak directionality in this step.

On all 2,053 guarded polygons after light guidance, derive the score cutoff from the mean 98th percentile on regular, strongly supported controls of each other specimen. In a separate acceptance check require evidence along the chord in more than one shallow band, endpoint agreement and sufficient child area. 95 of the 104 accepted hidden challenges met the distance criterion. This is 95/180 recovery with abstentions. Of 880 approximate controls, 12 crossed the score threshold before the other gates. The final gate explicitly excludes ordinary-sized compact polygons, so it cannot estimate specificity on those controls. Without consulting nuclei the gate inserted 3, 33 and 19 dividers. With fixed reference projections 27 double occupancies became two singles. There were 19 more empty regions. Only one of 55 parents was centered below K = −0.001. Keep these changes in a separate branch, and rerun full downstream assignment including cross-surface arbitration.

Inspected A06_31 basal edges 2027, 724, 1806 and apical 816, 219, 2184. The balanced path on edge 2027 stayed on the oblique wall after 20 µm. Edge 724 had competing dim continuations and a nominal miss despite plausible signal. Edge 1806 traced a strong wall with a 6.4 µm target mismatch. The corresponding reverse route from apical 816 did much better. A06_61 edge 2589 has little interior support along either track. On 2044 the new method turned late near the coat. A06_25 edge 613 improved, while 59 disagreed with the reference despite a plausible trajectory. Endpoint agreement and in-volume support are complementary, imperfect measures.

Instead of choosing the single best path, evaluated forward and backward probabilities over offsets and slopes, combining only locations within 0.8 µm of the strongest mode. Compared three temperatures, suppressing the last two planes of mixed surface signal, then a wider nine-setting trim and temperature sweep. At temperature 0.075, two-plane trimming gave 220/360 and 162/360 matches, up from 209 and 138. Three-plane trimming gave 223 and 161 but lower withheld contrast, larger forward residuals and no additional saddle recoveries. Chose two planes for all samples. Used a new reverse trace from each predicted endpoint to diagnose ambiguity.

Froze this choice before scoring all remaining pairs with neither endpoint edge used in tuning, retaining one pair per distinct apical edge. This reserved set of 1,783 has no K < −0.001 sites because of the saddle-enriched tuning sample. For basal starts, 1,184 matches compared with 1,072 for the fixed route with the same mask entry and extension (162 gains and 50 losses). Reverse 920 vs 696 (257 gains and 33 losses). Withheld contrast 0.293 vs 0.215 and 0.276 vs 0.164, respectively. All three organs improved both ways. Among the 604 forward traces returning within 1 µm, 75.0% matched. Above 3 µm return error only 44.7% did. Among 70 saddle starts in the exploration set, 33 forward, 25 reverse. This is internal validation. The true apical neighbor can change along tissue depth, and the targets themselves can be misidentified.

Full notebook 31 reassignment with light guidance and the new initialization gave 339, 932, 878 matches compared with 340, 933, 880 originally. Numbers of selected pairs were 8, 67, 62 on both branches. Rerunning the layer tests is important because their geometry depends on the basal solution. Next, preserve every membership and test common junction optimization on the reference topology. Add an analytic first derivative of the shape index in the decompressed local frame, reduce volume authority near sharp surface peaks, and veto new near-boundary projections.


### 17:18 UTC · Round 5, measuring failure on actual signal loss and keeping projection membership

Checked the 532 remaining K < −0.001 sides with no selected pair in either correspondence test, including short edges. Matched their count with 532 randomly sampled other sides. Kept the every-third-plane withholding test. Of 532 saddle routes 522 ran at least six steps. Mean fraction of withheld levels with an interleaved contrast above 10% rose from 0.486 to 0.641 (0.324 → 0.440 on A06_25, 0.433 → 0.594 on A06_31, 0.563 → 0.713 on A06_61). Surface contact was almost unchanged (98.1% vs 97.9%). No target partner is implied by these figures.

Attenuated a 1.45 µm half-width stripe along the hidden side toward a local flank background, tapering at the ends. Even the strongest intervention retains the endpoints and can leave parts of the original stripe. Regular ranking recovered 159/180 with unmodified signal, 137/180 at 35% and 93/180 with maximum attenuation. Of the 43 accepted after maximum attenuation, just 21 were within 1.5 µm. For comparison, without attenuation this was 95/104. The alternatives with a preference for a short wall, centered junctions and a long parent span did not solve this ambiguity. This is a material limitation of automatic splitting. Keep a version with a second-stage veto based on the presence of a clear measured projection at least 0.35 µm inside each proposed child. Do not select candidates using IDs.

The full membrane-only split branch retained 339, 936 and 878 assigned at the last stage but 37, 51 and 19 vacancies. Baseline vacancies 34, 39 and 17. On A06_31 and A06_61 the K < −0.001 optimized score reached 0.924 and 0.930 respectively compared with 0.867 and 0.882 for notebook 31. These scores are integrated at ≤0.2 µm along every triangle segment so that extra arc samples receive no inherent advantage. The geometric improvements are not in themselves evidence of improved ownership.

A first late fit changed membership for two A06_25 projections despite a minimum-distance veto. A side can jump over a point between iterations. Validate every changed ring with same-sheet membership, followed by all-patch validation. A06_61 row 526 also exposed this risk with the optional small bends. On such a conflict restore the affected curves and revalidate. The initial identity audit found three discrepant flags early in A06_31. The three nuclei were deferred through stage 20 and already retraced at stage 29 in the baseline. Compare flags with the corresponding stage. Eleven more were outside an older cutoff but valid before stage 29.

Looked at matched crops of all 14 originally flagged A06_31 patches, and high-gain and low-gain singly occupied patches. Patch 706 gained a markedly better right wall. Patch 659 barely moved, 473 remains ambiguous along a cluster of ridges, 728 gained a cleaner junction, and 859 has a poorly evidenced long side. Patches 872 and 485 are long narrow singles. Their fitted contours more closely follow parts of the signal. Adjacent singles 516 and 701 gained together, while 300 and 504 have competing nearby peaks. On A06_61 the highest-scoring change at 588 still missed part of a bright horizontal wall. Patch 235 is weak internally and 835 remains ambiguous. A06_25 patch 311 shows broad signal, 115 lost alignment along a small section and 231 revealed a short jog at the left endpoint.

Quantified the short-side problem. In A06_25 there were 7 sides below 0.5 µm before late fitting, 28 after gentle guidance. In A06_31 there were 31 then 53. Keeping lengths above the smaller of 0.8 µm and the starting length by rejection alone froze many good junctions. Test a projected linear constraint instead. Share the correction in each incident corner's own tangent plane before lifting back to the surface. Keep the final physical check.


### 17:30 UTC · Round 6, protecting short sides and testing what drives the alignment

The local shape penalty uses the first derivative of the dimensionless index in an area-preserving tangent frame. The late objective shares corners across the entire mesh, uses robust weights for profile residuals and limits motion with the fixed initial surface charts. Even though a trial can move many patches together, acceptance is local to the affected neighborhoods. Failure to preserve physical length, patch area, valid geometry, nucleus clearance or ownership triggers backtracking. The optional arc moves along a single quadratic bow between fixed endpoints, rendered as shared line segments clipped to the mesh. It requires a consistent preference over the straight chord. The reported area and shape index still use tangent-plane junctions. The separate surface perimeter follows the actual curve.

The retained two-step setting has 10% narrow-band mixing, trajectory weight 0.40, compactness 1.8, local coupling 0.065, anchor weight 0.082 and extra short-edge coupling 0.55. A projected constraint protects the smaller of the original chord length and 0.8 µm. This cut the number of surface sides shorter than 0.5 µm from 70 to 39. Gentle unconstrained guidance produced 136. The number of measured projections within 0.5 µm of a side decreased from 81 to 65. The 90th percentiles of the physical shape index changed from 4.258, 4.336 and 4.264 to 4.258, 4.326 and 4.247. Accepted bows numbered 104, 276 and 183 and were bounded by 0.32 µm.

| Two-step method, equal sample weights | Basal score | Deeper score |
|---|---:|---:|
| Notebook 31 | 0.86261 | 0.71059 |
| Joint update, no bows | 0.88233 | 0.74013 |
| Joint update with bows | 0.88546 | 0.73929 |
| Remove trajectory input alone | 0.88428 | 0.72736 |
| Remove directionality of the late shape prior alone | 0.88540 | 0.73968 |
| Require local maxima | 0.88504 | 0.73535 |
| Much stronger trajectory influence, no length protection | 0.88700 | 0.74944 |

A synthetic profile with a saturated shoulder exposed a bias toward the stronger edge of a plateau. Tested requiring an actual local maximum. Median residual in 170 displaced trials improved from 0.195 to 0.157 µm. The median motion of intact sides also rose from 0.091 to 0.097 µm. On ordinary fits, the extra restriction did not help. Volume guidance helped the deeper proxy most. The late directional penalty alone added almost nothing on average. The much larger gains seen with rebuilt polygons include changes to the initial partition and topology. The initializer, volume and downstream changes in those branches are partly confounded.

### 17:34 UTC · Round 7, actual ownership, local disagreement and transfer checks

Replayed the assignment pipeline through notebook 31 for three new branches. The final occupancy-checked branch used posterior tracking, strengthened regularization and feasibility checks before splitting. It allowed 0, 21 and 16 early extra walls. Trial generation was still independent of nuclei. A proposed divider then needed at least one valid projected point 0.35 µm inside each child, regardless of relative depth. Comparing it with the extra-cut branch tests several changes at once.

| Branch | Patches | Assigned | Vacant | Multiple | Newly assigned | Newly unassigned |
|---|---:|---:|---:|---:|---:|---:|
| Reference | 2,243 | 2,153 | 90 | 174 | 0 | 0 |
| Rebuilt | 2,246 | 2,149 | 97 | 177 | 18 | 22 |
| Extra cuts | 2,260 | 2,153 | 107 | 173 | 20 | 20 |
| Occupant check | 2,246 | 2,153 | 93 | 174 | 18 | 18 |

All 2,346 measured identities, source rows and original physical coordinates remain available. On the final reference there are 203 depth flags and 137 selected pairs. The occupant-checked rebuild changed the recorded partner field of 9 nuclei. It does not improve the total assigned count. Neither the 193 unmatched points nor the 90 vacant polygons should be filled automatically on this evidence. Only 88 polygons are physically empty. Vacant means no assigned owner, and a projected point can be left unassigned inside such a patch. For early checkpoints take account of deferred nuclei. For the late alignment we reloaded the stored curves and verified geometry, paired edge owners, spherical Euler characteristic, total perimeter and unchanged containment of all projections in each respective branch.

For the two-step fit, the length-weighted mean distance of a patch's perimeter to basal ridge sites fell by more than 0.01 µm on 1,402 patches and increased by more than 0.01 µm on 258. Among 1,979 assigned singles the counts were 1,263 and 215. Among 163 assigned singles at saddle centers the counts were 104 and 14. The other 45 changed by at most 0.01 µm. This threshold is descriptive, well below image resolution. Average gains among assigned singles in saddles on A06_31 and A06_61 were 0.024 and 0.020 µm. Resampling 20 µm blocks gave conditional intervals of 0.016–0.032 and 0.013–0.028 µm. These intervals describe variation within one specimen. For A06_25 only two such singles exist. Withhold an interval there.

For cross-topology comparison assign each dense boundary point and each fixed ridge site to both owners of the nearest notebook 31 side. Score in those fixed physical neighborhoods, using the same definitions as for the whole organoid. These regions overlap. Unlike the same-ID comparison they allow topology changes. The introduction of a new edge can reduce support even if it increases coverage. Scores use Euclidean proximity on an embedded surface and may be influenced by very close folds. The review queue highlights places where the three reconstructions agree against the two-step protected fit in both layers, in either direction. Agreement here is correlated. This is post hoc inspection only.

For the assigned saddle singles the mean change in local basal score on A06_31 was +0.020 with preserved ownership and +0.067 on the checked rebuild. On A06_61 the corresponding changes were +0.021 and +0.053. For A06_25 they were +0.031 and −0.027. Over five tolerances from 0.55 to 1.35 µm the two-step protected fit gained on the whole surface of all three samples on both layers. The deeper saddle decrease for A06_25 persisted across the five tolerances. The notebook 31 reference has only 84.6 µm of boundary in that stratum.

Additional visual checks used matched optimized and deep maps. A06_25 patch 311 has a broad basal stripe but several distinct stripes in the deeper band. At 28 the rebuilt divider runs past missing observations. On A06_31 the rebuild follows a narrow lower ridge at 872 and a long ridge missed by the reference wall at 485. At 687 an extra junction looks plausible but the connecting segment has poor evidence. At 859 a tidy looking shape still lacks clear internal support. Rechecking A06_61 patch 588 shows a faint horizontal wall picked up by the rebuild and a new side very near a reference point. At 835 one oblique connection is still difficult to justify. At 235 the basal and deeper layers disagree around the lower right wall. Inspected both ends of the review ranking at A06_25 236/28, A06_31 781/791 and A06_61 219/335. At 219 the alternative ends closer to a bright branching point. At 791 the alternative adds a poorly supported line across a dark interior. At 236 a favorable aggregate score still leaves a visibly questionable diagonal. Avoid switching local topology by score alone.


### 17:40 UTC · Round 8, testing diminishing returns

Tested seven variants with short-side protection. For each of nine ways to combine basal and deeper evidence and to weight saddles, selected the method on two organoids and reported the gap from the best on the third. Four updates with a final bend were selected in all 27 comparisons. This motivated a separate comparison with eight updates and the matched control without tracks. Recomputed the longer trajectory from the original mesh and checked that its first four junction states reproduce the previous four. Every row below uses the same fixed topology, initial positions and memberships. The first three score columns give equal weight to each specimen.

| Joint updates then bends | Basal | Deep | Saddle basal | Patches improved | Patches worse | Worse in both bands |
|---|---:|---:|---:|---:|---:|---:|
| Initial reference | 0.86261 | 0.71059 | 0.79929 | — | — | — |
| 2 | 0.88546 | 0.73929 | 0.82502 | 1,402 | 258 | 14 |
| 4 | 0.88681 | 0.74174 | 0.83532 | 1,396 | 294 | 25 |
| 8 | 0.88798 | 0.74295 | 0.81888 | 1,413 | 303 | 25 |

The individual improvement and loss columns use a 0.01 µm mean distance change on the basal field. The last column requires deterioration by more than 0.03 µm on both layers. These cutoffs give comparable counts across choices. They are much smaller than a resolved biological displacement. The follow-up selected eight updates 15 times and four 12 times. Generalization onto A06_25 degraded, with a worst weighted score gap of 0.0249, driven by its small saddle group. Across the 27 follow-up comparisons a fixed four-step choice was within 0.0019 of the best. This is a credible alternative for maximizing the global scores. The two-step version in the initial view gives up little and has fewer local regressions, which is important for preserving already convincing outlines. The average basal gain from updates seven and eight combined before bends was less than 0.0001. Further iteration has low expected value.

Within the 163 originally assigned single-nucleus saddle neighborhoods, all three rebuilt networks improved the local score on **both** layers in 85, all favored preservation in 13 and 65 had conflicting results. The two-layer agreement test was defined for review after seeing the overall comparisons. It is not a second validation. The next informative experiment would be a blinded tracing of a representative mix of these cases and additional organoids with strong saddle coverage. Avoid choosing a new algorithm from the annotated difficult IDs alone.

## Reproduction and artifacts

Use the repository root and the SphericalHarmonics environment. The study depends on the existing three Bcat TIFF volumes, meshes and upstream notebook artifacts including the original polygon and tissue fits. The registration-enabled comparison reads the saved notebook 31 manifest `exports/bcat_tissue_review/study_3465b9f40cb69e/manifest.json` when present. The same workflow can regenerate a missing reference. Earlier processing and labels are left in place. The scripts cache completed stages by name. When changing a parameter, preserve the current results directory and use a separate output directory or new variant key to avoid reusing a completed fit. The commands below show the dependency order for the full study. Running the notebooks on the supplied caches needs none of these preprocessing commands.

```bash
export PYTHONPATH=src:scripts
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
for phase in prepare watershed assess polygons audit align displaced tracking retrack closure routes confirm unpaired guides fusion hidden dim junctions inspect_dividers repair refine_tracks supported
do
    python scripts/run_bcat_curvature.py "$phase" || exit 1
done
for branch in light repaired supported
do
    python scripts/run_bcat_curvature.py paired --mode auto --variant "$branch" || exit 1
done
for source in reference light repaired supported
do
    for phase in refine_tracks polish export
    do
        python scripts/run_bcat_curvature.py "$phase" --source "$source" || exit 1
    done
done
python scripts/summarize_bcat_curvature.py
python scripts/inspect_bcat_curvature.py
```

For an unshifted assignment comparison run `python scripts/run_bcat_curvature.py paired --variant supported --mode off`. This writes separate `assignment_off` results. The saved alignment, summary and notebook comparisons use the registered frame. No unshifted comparison is included in the numbers above.

- [Results index](../../exports/bcat_curvature/results.csv) contains one row per organoid and materialized fit with physical output folder, score, assignment changes and counts. `start` refers to each branch **after** its complete nucleus assignment workflow, before late alignment. `reference` is notebook 31. `light`, `repaired` and `supported` correspond to Rebuilt, Extra cuts and Occupant check.
- Under `exports/bcat_curvature/day4p5_A06_*/`, inspect `frame_*.npz`, `bands.npz`, `sites.npz`, `shape.csv`, `watershed.csv`, `polygons.csv`, `alignment.csv`, `fusion.csv`, the displaced and hidden experiments, `dimmed.csv`, `junctions.csv` and `dividers.csv` for the initial stages. The `tracking/` directory contains the trajectory strips and route, validation and reserved tests. `posterior.npz` holds sampled 3D XYZ positions, directions, offsets and confidence for the guided fits.
- Each assignment branch has `checkpoints.json` for the saved stage locations, `pipeline.csv` for the early and late audits, `identity.csv` for individual assignments, and `dense.csv` for final scores. Use `dense_edges.csv` and `dense_patches.csv` within each step for detailed comparisons. Use dense integration for late comparisons, since the simpler midpoint summaries in `polish.csv` are sensitive to line subdivision.
- Inspect `reference/balanced/review/` for the suggested geometry, `reference/extended/review/` and `reference/long/review/` for four and eight updates, and `supported/balanced/review/` for the checked rebuild. Each has a machine-readable source, nucleus table with measurements and assignments, pair candidates and selections, edge and patch tables, cycles and mesh segments. Edge support uses chord strips. Rendered curves and integration use the saved segments.
- `review_queue.csv`, `neighborhoods.csv` and `tolerances.csv` use the same physical locations across alternative partitions. `blocks*.csv`, `calibration.csv` and `sensitivity*.csv` in the study root collect the resampling and transfer checks. Intermediates are local and git-ignored. Keep them alongside the upstream caches if moving the results.

### Verification

Ran [33](33_curvature_aware_polygon_fitting.ipynb), [34](34_lateral_membrane_tracking.ipynb) and [35](35_curvature_assignment_review.ipynb) in the SphericalHarmonics interpreter with saved outputs. Exercised the 11 rotating fit choices, all 81 early and late menu entries for each organoid, alternate depth bands, selected pairs, patch focus, both review rankings, route options and both tracking directions. Verified the saved Bcat intensity on the mesh. The live controls require a connected kernel and WebGL for rotation. Local kernel tests cannot verify a particular VS Code renderer. The galleries are saved as static figures.

Ran 252 targeted tests and six subtests successfully in organoid-gnn. The full suite returned 612 passes, two skips and one unrelated failure. At the starting revision, `scripts/run_crypt_segmentation.py` sets the HKS percentage threshold to 4.0 while `tests/test_crypt_segmentation_settings.py` expects 2.0. Both files were left unchanged. Checked that trial polygons with recycled corner numbers get a new curvature frame. Reloaded every exported network and verified the stored assignments, positions and metadata. The 0.95 µm tolerance table and the independent dense summaries agree. Notebook files passed format validation with all code cells executed.


### 17 December 2026 · Directional Bcat fringes

The six regions identified by the user were treated as diagnostic examples. Their reference patch IDs locate the images in notebook 35. All fits, measurements and assignments are unchanged. The figures use the **Checked + aligned** outlines, with the corresponding registered projections when shown. Unlike the reference dots in notebook 35's planar comparison, these points use the actual checked branch.

- [Optimized trajectories and nuclear projections](../../exports/bcat_curvature/directional_checks/tracked_sampling_nuclei.png) compare interpolation of intensity between vertices with interpolating the sampling paths first and reading the volume at those positions. For clarity each row uses a common raw intensity range, applied after depth integration. The weighting and path data are from the existing optimized projection. For neighboring tracks with different numbers of layers, align by cumulative integration weight. Take all breakpoints from the participating vertices, interpolate sampling coordinates for each interval, and use the original 0.5 µm slab quadrature. This recovers the saved unscaled mean at the vertices within 0.002 intensity units. Interpolated paths between vertices are estimates.
- [Fixed 3.5 µm control](../../exports/bcat_curvature/directional_checks/sampling_control.png) uses identical mapped triangles in both middle panels. Reading the TIFF after interpolating positions removes many jagged interruptions even with a fixed normal offset. [Single-depth views](../../exports/bcat_curvature/directional_checks/six_regions.png) follow the separate tissue direction at depths of 3, 4 and 5 µm. The projected TIFF Z direction is marked in orange. The spacing in XYZ is 0.218, 0.218 and 0.600 µm.
- [Tracked interpolation check](../../exports/bcat_curvature/directional_checks/tracked_quarter_samples.csv) compares both endpoint interpolation and endpoint-plus-midpoint interpolation against direct TIFF samples at one quarter and three quarters of each **surface triangle edge**. The projections follow interpolated tracks in both tests. At 647,746 edges with complete data, the mean absolute errors in raw Bcat units fell from 59.68 to 24.25 on A06_25, 104.43 to 47.13 on A06_31 and 151.53 to 67.76 on A06_61. This is a sampling check with a common volume, not independent validation of walls. [Fixed-depth checks](../../exports/bcat_curvature/directional_checks/quarter_samples.csv) showed similar gains across four depths.
- Compare edges between 0.65 and 0.95 µm where the projection of the unit Z axis onto the tangent plane has length above 0.55. For edges within 30° of the transverse direction, mean absolute interpolation error was 1.84, 1.76 and 2.03 times that of edges within 30° of projected Z. The ratio reached 3.13 near A06_61 patch 588. This can reflect structure, voxel spacing and orientation. It does not identify a microscope blur kernel or establish specimen movement.

The clearest improvements are the upper regions of 485 and 588, and the parallel ridges near 872. At 169, 706 and 859 some weak or curved segments remain ambiguous. Avoid drawing a connection just because it would resolve a crowded patch. The next comparison should use the extra samples inside initial fitting and late alignment, then test residual directional broadening on multi-depth profiles. Keep the original geometry as the coordinate reference. Use new samples to retain detail in the image representation and avoid simply averaging the refined values back onto the original vertices.

To reproduce the numerical check run `PYTHONPATH=src:scripts python exports/bcat_curvature/directional_checks/check_tracks.py` from the repository root in SphericalHarmonics. The six corresponding NPZ files preserve the matching charts, integrated fields, depth samples, paths of fitted outlines and measured nucleus IDs. No new fits were performed in this check.
