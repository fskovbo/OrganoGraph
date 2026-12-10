"""Baseline-frozen cell compositions from the lower 75% of projected crypt depth."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

from organograph.graph.lineages import LINEAGES, lineage_composition
from .basis import CapBasis
from .condition_policy import policy_metadata, MIN_CRYPT_CELLS, COMPOSITION_MAX_S
from .dataset_paths import file_sha256
from .datatypes import SurfacePatch
from .radial_representation import load_radial_representation, directions_from_cap
from .tilts import opening_frame


def projected_depth_coordinate(points, vertices, faces, boundary):
    """s=0 at deepest mesh projection, s=1 at opening plane; do not clip cells.

    Points are original nucleus projections in the SAME physical frame as the
    fitted mesh. Original HKS membership is determined separately. A member
    lying slightly beyond the fitted deep end has negative s and is retained.
    """
    v, f = np.asarray(vertices, float), np.asarray(faces, int)
    patch = SurfacePatch(v, f, np.arange(len(v)), np.arange(len(f)), np.asarray(boundary, int), np.array([], int))
    frame = opening_frame(patch)
    inward = -frame.normal
    depth = float(((v-frame.center)@inward).max())
    if not np.isfinite(depth) or depth <= 0:
        raise ValueError('No finite positive crypt depth')
    s = 1-(np.asarray(points, float)-frame.center)@inward/depth
    return s, dict(projected_depth=depth, opening_center=frame.center.tolist(), inward_normal=inward.tolist())


def cropped_composition(labels, s):
    labels, s = np.asarray(labels), np.asarray(s, float)
    if labels.ndim != 1 or s.shape != labels.shape or not np.isfinite(s).all():
        raise ValueError('Finite depth coordinate required for each crypt cell')
    full = lineage_composition(labels)
    selected = s <= COMPOSITION_MAX_S
    cropped = lineage_composition(labels[selected])
    n = cropped.pop('n_cells')
    return dict(n_cells=len(labels), composition_n_cells=n, **cropped,
        **{'full_'+k: v for k, v in full.items() if k != 'n_cells'},
        condition_valid=len(labels) >= MIN_CRYPT_CELLS and n > 0,
        condition_exclusion='fewer_than_10_cells' if len(labels) < MIN_CRYPT_CELLS else 'empty_bottom75' if n == 0 else ''), selected


def export_depth_conditions(radial_dataset, output, *, original_conditions=None, spatial_source=None):
    """Reuse audited original projected vertex IDs/lineages from cell_spatial_v1.

    The native graph sidecar stores every original HKS member, including multiple
    nuclei at one projected vertex. Parent physical coordinates are read by ID;
    neither normalized graph positions nor cap angle substitute for depth.
    No lineage reclassification is performed. All variants inherit the baseline
    cell mask. Raw lineage fractions, not enrichment, are model conditions.
    """
    import vtk
    from vtk.util.numpy_support import vtk_to_numpy
    dataset, output = Path(radial_dataset).resolve(), Path(output).resolve()
    original_conditions = Path(original_conditions or dataset.parent/'conditions_v1').resolve()
    spatial_source = Path(spatial_source or dataset.parent/'cell_spatial_v1').resolve()
    original = pd.read_csv(original_conditions/'conditions.csv', dtype={'dataset': str})
    native = pd.read_csv(spatial_source/'samples.csv')
    native_settings = json.loads((spatial_source/'settings.json').read_text())
    old_settings = json.loads((original_conditions/'settings.json').read_text())
    if list(LINEAGES) != native_settings['lineages']:
        raise ValueError('Native graph lineage order differs')
    if native_settings['samples_sha256'] != file_sha256(spatial_source/'samples.csv'):
        raise ValueError('Native graph manifest changed')
    if native_settings['conditions_sha256'] != file_sha256(original_conditions/'conditions.csv'):
        raise ValueError('Native graph/condition exports differ')
    if old_settings['manifest_sha256'] != file_sha256(dataset/'manifest.csv'):
        raise ValueError('Condition source uses a different radial manifest')
    signature = dict(schema='crypt_depth_conditions_v1', policy=policy_metadata(), radial_dataset=str(dataset),
        original_conditions=str(original_conditions), spatial_source=str(spatial_source),
        manifest_sha256=file_sha256(dataset/'manifest.csv'), original_conditions_sha256=file_sha256(original_conditions/'conditions.csv'),
        native_manifest_sha256=file_sha256(spatial_source/'samples.csv'), source_code_sha256=file_sha256(__file__),
        coordinate_rings=48, coordinate_sectors=192, lineages=list(LINEAGES),
        marker_field=old_settings['marker_field'], exclusivity_rules=old_settings['exclusivity_rules'])
    if (output/'complete.json').exists():
        saved = json.loads((output/'settings.json').read_text())
        if any(saved.get(k) != v for k, v in signature.items()) or saved['condition_sha256'] != file_sha256(output/'conditions.csv'):
            raise ValueError('Condition export inputs changed; use a new directory')
        return json.loads((output/'complete.json').read_text())
    if output.exists() and any(output.iterdir()):
        raise ValueError('Use an empty output directory')
    output.mkdir(parents=True, exist_ok=True)
    manifest = pd.read_csv(dataset/'manifest.csv')
    baselines = manifest[manifest.variant.eq('baseline') & manifest.status.eq('ok') & manifest.training_eligible.eq(True)]
    source = baselines.merge(native, on=['sample_id', 'family_id', 'organoid_id'], suffixes=('', '_native'), validate='one_to_one')
    baseline_conditions = original[original.variant.eq('baseline')]
    old_lookup = baseline_conditions.set_index('sample_id')
    source = source.merge(baseline_conditions[['sample_id', 'source_mesh_path', 'n_cells']].rename(columns={'n_cells':'original_n_cells'}), on='sample_id', validate='one_to_one')
    if not source.n_cells.eq(source.original_n_cells).all():
        raise ValueError('Native graph count differs from original conditions')
    basis = CapBasis.build(16)
    q, faces = basis.reference_mesh(48, 192)
    matrix = basis.evaluate(q)
    boundary = np.arange(len(q)-192, len(q))
    families, cells, audits = {}, [], []
    for i, (organoid, group) in enumerate(source.groupby('organoid_id', sort=True), 1):
        path = Path(group.iloc[0].source_mesh_path)
        mesh_sha = file_sha256(path)
        if not group.parent_mesh_sha256.eq(mesh_sha).all():
            raise ValueError(f'Physical parent mesh changed: {path}')
        reader = vtk.vtkXMLPolyDataReader()
        reader.SetFileName(str(path)); reader.Update()
        parent = vtk_to_numpy(reader.GetOutput().GetPoints().GetData())
        for r in group.itertuples():
            graph_path = spatial_source/r.path_native
            radial_path = dataset/r.path
            if file_sha256(graph_path) != r.sha256 or file_sha256(radial_path) != r.radial_sha256:
                raise ValueError('Native graph or baseline radial fit changed')
            with np.load(graph_path) as z:
                projected, labels, cell_ids = z['projected_vertices'], z['node_lineage'], z['cell_indices']
            if len(projected) != r.n_cells or np.any(projected < 0) or np.any(projected >= len(parent)):
                raise ValueError('Invalid projected cell IDs')
            rep = load_radial_representation(radial_path)
            if rep.degree != 16:
                raise ValueError('Expected the shared degree-16 export')
            vertices = np.exp(matrix@rep.coefficients)[:, None]*directions_from_cap(q, rep.opening_coefficients)
            vertices = vertices@rep.frame.axes.T*rep.frame.scale + rep.frame.origin
            s, frame = projected_depth_coordinate(parent[projected], vertices, faces, boundary)
            values, keep = cropped_composition(labels, s)
            old = old_lookup.loc[r.sample_id]
            if not np.allclose([values['full_fraction_'+n] for n in LINEAGES], old[['fraction_'+n for n in LINEAGES]].to_numpy(float)):
                raise ValueError('Stored lineage identities differ from full-crypt conditions')
            families[r.family_id] = values
            audits.append(dict(family_id=r.family_id, sample_id=r.sample_id, native_sha256=r.sha256,
                parent_mesh_sha256=mesh_sha, radial_sha256=r.radial_sha256, min_s=float(s.min()), max_s=float(s.max()),
                n_cells=len(s), composition_n_cells=int(keep.sum()), **frame))
            cells.extend(dict(family_id=r.family_id, cell_index=int(cell), projected_vertex=int(vertex),
                lineage=LINEAGES[int(label)], s=float(depth), in_composition=bool(included))
                for cell, vertex, label, depth, included in zip(cell_ids, projected, labels, s, keep))
        if i % 100 == 0:
            print(f'Bottom-75% conditions: {i} organoids, {len(families)} crypt families', flush=True)
    rows = []
    for r in original.to_dict('records'):
        values = families.get(r['family_id'])
        if values is None:
            values = dict(composition_n_cells=0, condition_valid=False, condition_exclusion='no_nonempty_baseline',
                **{'full_'+k:r[k] for k in r if k.startswith(('fraction_', 'count_'))},
                **{'fraction_'+n:np.nan for n in LINEAGES}, **{'count_'+n:0 for n in LINEAGES})
        rows.append(dict(r, **values, condition_policy=signature['policy']['name']))
    result = pd.DataFrame(rows).sort_values('sample_id')
    result.to_csv(output/'conditions.csv', index=False)
    pd.DataFrame(cells).to_csv(output/'cell_depths.csv', index=False)
    pd.DataFrame(audits).to_csv(output/'depth_audit.csv', index=False)
    signature.update(condition_sha256=file_sha256(output/'conditions.csv'), cell_depths_sha256=file_sha256(output/'cell_depths.csv'))
    (output/'settings.json').write_text(json.dumps(signature, indent=2)+'\n')
    b = result[result.variant.eq('baseline')]
    summary = dict(samples=len(result), baseline_crypts=len(b), eligible_baselines=int(b.condition_valid.sum()),
        baseline_exclusions=b.loc[~b.condition_valid,'condition_exclusion'].value_counts().to_dict(),
        min_cells=MIN_CRYPT_CELLS, composition_max_s=COMPOSITION_MAX_S)
    (output/'complete.json').write_text(json.dumps(summary, indent=2)+'\n')
    return summary
