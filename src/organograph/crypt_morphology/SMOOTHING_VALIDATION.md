# Boundary smoothing validation

Historical validation of the pre-repair export. Active workflows now use
`degree_16_smoothed_repaired`; the numbers below are retained as originally measured.

## Method and interpretation

The opening is the zero contour of a piecewise-linear cutting field on the parent
membrane. The smoother solves `(M + sigma²/2 * S) u = M f` in a fixed collar, with
cotangent stiffness `S`, physical lumped area `M`, and the outer field fixed. A
scalar level correction preserves the raw cut's surface area. The new zero set
is interpolated through source triangles, not snapped to mesh edges.

Barycenter refinement provides an interior observation for triangles whose three
vertices lie on the original rim. This avoids the ambiguous identically-zero
field in thin boundary triangles. Refinement does not alter geometry; its sparse
barycentric map is composed with the final cut map. Neighbor-protected triangles
cannot be included. Disk topology, a fixed core, and bounded movement are checked.

Requested sigma is 0.1 original-baseline RMS radii; adaptive factors are
1, 1/sqrt(2), 1/2, 1/sqrt(8), 1/4. Sampled symmetric rim movement may not exceed
0.1 baseline radii. Cut augmentation plus smoothing has a 0.35-radii band inside
a 0.45-radii computational collar. Failures are explicit; there is no silent
unsmoothed fallback. The finite movement sample is not a continuous certificate.

This method reduces high-frequency boundary detail and sensitivity to mesh-edge
placement. It does not determine the cause of the raw jaggedness, infer an
anatomical neck, remove broad nonplanarity, or prove boundary-invariant encoding.
Cotangent finite elements account for triangle geometry, but coarse/noisy meshes
can still influence the result. The output rim is piecewise linear.

## Independent numerical checks

`tests/crypt_morphology/test_smoothing.py` verifies:

- Exact retained area of a linear triangle cut without retriangulation.
- Reduction of known high-frequency waves with nonuniform angular mesh spacing.
- Area preservation and exact barycentric reconstruction of new mesh vertices.
- Equivariance under a known spatial rotation, translation and uniform scaling.
- Convergence under mesh refinement using an angular comparison independent of
  the boundary start vertex.
- All-rim triangle refinement and neighbor exclusion with preserved topology.

The complete morphology suite passed: **59 tests and 18 subtests**. The opt-in
real-data tests were enabled using the local NicoleData root.

## Real-data pilot (training organoids only)

Twenty crypts span baseline size and all five acquisition/timepoint groups from
the eligible 20250929/20251201 data. Each has the baseline plus twelve geometric
opening variants. Selection is restricted to organoids in the previous training
split. The recorded tables and raw/smoothed meshes are in
`exports/crypt_morphology/boundary_smoothing_validation/`.

- Baselines accepted: **20/20**.
- Previously valid raw cuts accepted after smoothing: **182/182**.
- Already-invalid raw augmentations: **78**; these remain failures.
- Median roughness after/before across accepted cuts: **0.514**.
- Median baseline perimeter after/before: **0.794**.
- Median baseline sampled maximum rim movement: **7.83% R₀**.
- Maximum absolute relative area change: **3.6e-13**.

Roughness is the equal-arclength Fourier residual above eight cycles around the
rim. It is a diagnostic, not an acceptance threshold; occasionally it increases.
The full export distributions, failures and overlays are in notebook
`07_boundary_smoothing.ipynb`. The end-to-end eight-family smoke export accepted
94 cuts and rejected 10, matching the raw export's accepted sample set.

## Learning comparison

The sibling CryptEncoding project consumes the new `degree_16_smoothed` dataset.
Its dimension sweep uses identical fixed surface-metric reconstruction losses for
PCA and a randomly initialized VAE (plus weak KL for the VAE). It preserves all
previous organoid split assignments. Smoothing, initialization and losses changed
from the old experiment, so this is not an isolated causal test of smoothing.
See `CryptEncoding/notebooks/03_dimension_sweep.ipynb` for executed results.

## Full export result

All 2,330 eligible families were attempted (30,290 cut attempts): 23,360 accepted
cuts, 6,761 rejected cuts and 169 rows from 13 pre-existing invalid families.
Compared with the old export, 52 previously accepted cuts now fail the smoothing
constraints: 37 baselines and 15 augmentations. There are 2,280 valid smoothed
baselines. The learning pipeline retains these families and their valid variants
(23,144 cuts); it excludes 216 otherwise valid variants whose baseline failed.

Median high-frequency rim residual after/before is 0.454
across accepted cuts. Maximum relative area change is
4.37e-13; maximum sampled rim movement is
9.99891% of the raw baseline RMS radius.
Twenty-four randomly selected real exports were checked against their original
parent meshes, with maximum barycentric coordinate reconstruction error
5.68e-14 source units. All accepted file paths,
full-rank fits, uniqueness, movement/area and adaptive-strength constraints passed
the final audit.

The executed notebook is `notebooks/crypt_morphology/07_boundary_smoothing.ipynb`.
The full status comparison, audit JSON, source interpolation checks, PNG/PDF
distributions and executed notebook copy are in
`exports/crypt_morphology/boundary_smoothing_validation/`.
