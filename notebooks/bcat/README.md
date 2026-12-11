# Bcat surface analysis

Four notebooks collect the Bcat work for A06_25, A06_31 and A06_61. Use the
**SphericalHarmonics** kernel. Each notebook finds the project root automatically,
including when launched from this subfolder.

| Notebook | Contents |
| --- | --- |
| [01 · Raw data and mesh alignment](01_raw_data_and_alignment.ipynb) | TIFF metadata, Bcat/DAPI slice viewers, supplied organoid labels, and mesh intersections for alignment checks. |
| [02 · Surface projection](02_surface_projection.ipynb) | Cached inward-normal profiles, interactive depth selection, and the preferred fixed **3–5 µm mean** exports for all three organoids. |
| [03 · Projection methods and surface unwrapping](03_projection_method_comparison.ipynb) | Optional normal-versus-voxel comparison, shared 2D atlas, patch overlays, and cached viewers for the earlier signal-started experiments. |
| [04 · Local background and contrast preparation](04_local_contrast_preparation.ipynb) | Continuous gain above the estimated local background, linked inspection controls, diagnostics and exports; optional local binarization at the end. |

The main workflow is **01 → 02 → 04**. Notebook 03 is a method comparison and
does not supply the contrast notebook. Existing caches allow notebook 04 to run
directly; run notebook 02 first if the fixed-band caches are missing. Live controls
need a running kernel.

The preferred settings remain fixed 3–5 µm inward-normal mean intensity,
followed by continuous local contrast gain. Projection and contrast viewers retain
the original per-organoid display limits. Notebook 04 applies gain above the
estimated background while preserving values at or below it, and exports both
original and adjusted intensities. Its optional binary comparison uses the original
means and does not change gain results.

Raw data, meshes, numerical implementations, and existing export directories are
retained. In particular:

- `exports/bcat_surface_projection/`: reusable normal profiles and layer viewers.
- `exports/bcat_fixed_band_projection/`: the shared means produced by notebook 02.
- `exports/bcat_contrast_equalization/`: continuous fields and viewers from notebook 04.
- `exports/bcat_projection_comparison/`: voxel/normal atlas comparisons.
- `exports/bcat_signal_{normal,voxel}_projection/`: earlier signal-start experiments.
- `exports/bcat_local_binarization/`: local statistics and optional binary exports.

Large duplicate mesh figures are optional in notebook 04; its organoid dropdown
and exported HTMLs cover all three organs. No cell-boundary fitting is performed.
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
| `compare_bcat_projection_methods.ipynb` | 03 |
| `project_bcat_signal_started_normals.ipynb` | 03, optional cached reference |
| `project_bcat_signal_started_voxels.ipynb` | 03, optional cached reference |
| `binarize_bcat_surface.ipynb` | Fixed-band generation in 02; optional threshold widget and selection export in 04 |
| `equalize_bcat_surface_contrast.ipynb` | 04 |

The full parameter-editing and recomputation workflows for the superseded
signal-start experiments remain in the archived originals; their numerical APIs
remain in `organograph.projection.normal_signal` and `organograph.projection.voxel`.
To reproduce those earlier runs, extract the relevant original from the ZIP into
the project and select the SphericalHarmonics kernel.
