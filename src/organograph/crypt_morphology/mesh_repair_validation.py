"""Dataset-wide checks after mesh repair and representation regeneration."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import numpy as np
import pandas as pd

from .export import _json
from .mesh_repair import defect_candidates
from .radial_export import sha256


def _check_patch(task):
    root, row = task
    path = Path(root)/row['path']
    with np.load(path, allow_pickle=False) as z:
        vertices, faces = z['source_vertices'], z['source_faces']
        candidates = defect_candidates(vertices, faces)
        parent_faces = z['source_face_ids']
        return dict(sample_id=row['sample_id'], family_id=row['family_id'],
                    n_candidates=len(candidates),
                    local_face_ids=json.dumps([c['face_id'] for c in candidates]),
                    parent_face_ids=json.dumps([int(parent_faces[c['face_id']]) for c in candidates]))


def audit_exported_patches(output, *, workers=8):
    """Check every successful cap cut, including all boundary augmentations."""
    root = Path(output).resolve()
    table = pd.read_csv(root/'manifest.csv').fillna('')
    tasks = [(str(root), row) for row in table[table.status.eq('ok')].to_dict('records')]
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, row in enumerate(pool.map(_check_patch, tasks, chunksize=32), 1):
            rows.append(row)
            if i % 2500 == 0 or i == len(tasks):
                print(f'Cut-mesh audit {i}/{len(tasks)}; {sum(r["n_candidates"] > 0 for r in rows)} flagged cuts', flush=True)
    result = pd.DataFrame(rows).sort_values('sample_id')
    result.to_csv(root/'mesh_repairs/crypt_patch_audit.csv', index=False)
    return result


def verify_repaired_dataset(source, output, *, workers=8):
    """Verify immutable parents, all cuts, cell identity and baseline fit changes."""
    from organograph.mesh.OrganoidMesh import OrganoidMesh
    import vtk
    from vtk.util.numpy_support import vtk_to_numpy
    source, root = Path(source).resolve(), Path(output).resolve()
    receipts = [json.loads(p.read_text()) for p in sorted((root/'mesh_repairs/receipts').glob('*/*.json'))]
    unchanged_sources, corrected_meshes = 0, 0
    unresolved = []
    for receipt in receipts:
        if sha256(receipt['source_path']) != receipt['source_sha256']:
            raise ValueError('Original source mesh was modified')
        unchanged_sources += 1
        for candidate in receipt['candidates_after']:
            unresolved.append(dict(organoid_id=receipt['organoid_id'], mesh_path=receipt['mesh_path'], **candidate))
        if not receipt['n_repairs']: continue
        old, new = OrganoidMesh(receipt['source_path']), OrganoidMesh(receipt['mesh_path'])
        if not np.array_equal(old.v, new.v) or old.f.shape != new.f.shape:
            raise ValueError('Repair changed vertex identities or face count')
        if sha256(receipt['mesh_path']) != receipt['repaired_sha256']:
            raise ValueError('Corrected parent changed after audit')
        old_reader, new_reader = vtk.vtkXMLPolyDataReader(), vtk.vtkXMLPolyDataReader()
        old_reader.SetFileName(receipt['source_path']); old_reader.Update()
        new_reader.SetFileName(receipt['mesh_path']); new_reader.Update()
        before, after = old_reader.GetOutput().GetPointData(), new_reader.GetOutput().GetPointData()
        normals = before.GetNormals()
        for i in range(before.GetNumberOfArrays()):
            name = before.GetArrayName(i)
            if normals is not None and name == normals.GetName(): continue
            a, b = before.GetArray(name), after.GetArray(name)
            if b is None or not np.array_equal(vtk_to_numpy(a), vtk_to_numpy(b), equal_nan=True):
                raise ValueError(f'Source point scalar changed: {name}')
        corrected_meshes += 1
    pd.DataFrame(unresolved).to_csv(root/'mesh_repairs/unresolved_candidates.csv', index=False)
    patch_audit = audit_exported_patches(root, workers=workers)
    radial = pd.read_csv(root/'radial_v1/manifest.csv')
    inspected = patch_audit.merge(radial[['sample_id', 'status', 'training_eligible']], on='sample_id', how='left', validate='one_to_one')
    flagged_training = inspected[inspected.training_eligible.eq(True) & inspected.n_candidates.gt(0)]
    flagged_training.to_csv(root/'mesh_repairs/flagged_training_cuts.csv', index=False)
    previous = pd.read_csv(source/'radial_v1/manifest.csv')
    cols = ['sample_id', 'status', 'origin_adjustment_relative', 'symmetric_surface_rms_relative', 'rim_rms_relative']
    comparison = previous[previous.variant.eq('baseline')][cols].merge(
        radial[radial.variant.eq('baseline')][cols], on='sample_id', suffixes=('_before', '_after'), validate='one_to_one')
    comparison.to_csv(root/'mesh_repairs/baseline_comparison.csv', index=False)
    old_conditions = pd.read_csv(source/'conditions_v1/conditions.csv').set_index('sample_id')
    new_conditions = pd.read_csv(root/'conditions_v1/conditions.csv').set_index('sample_id')
    shared = old_conditions.index.intersection(new_conditions.index)
    biological = ['n_cells']+[c for c in old_conditions.columns if c.startswith('fraction_') or c.startswith('count_')]
    if not np.allclose(old_conditions.loc[shared, biological], new_conditions.loc[shared, biological],
                       rtol=0, atol=1e-12, equal_nan=True):
        raise ValueError('Original-family biological conditions changed')
    problematic = ['20250929/day4p5_B06_98/crypt_001/baseline', '20250929/day4p5-more_C03_25/crypt_000/baseline']
    known = comparison[comparison.sample_id.isin(problematic)]
    if len(known) != 2 or not known.status_after.eq('ok').all() or not known.origin_adjustment_relative_after.eq(0).all():
        raise ValueError('The two known origin-shift defects were not resolved')
    summary = dict(original_parent_meshes_unchanged=unchanged_sources,
        repaired_meshes_with_identical_vertices_and_point_fields=corrected_meshes,
        successful_cap_cuts_audited=len(patch_audit), flagged_cap_cuts=int(patch_audit.n_candidates.gt(0).sum()),
        flagged_training_eligible_cuts=len(flagged_training),
        shared_condition_rows_unchanged=len(shared), unresolved_parent_candidates=len(unresolved),
        unresolved_parent_organoids=len({x['organoid_id'] for x in unresolved}),
        known_cases=known.to_dict('records'))
    _json(root/'mesh_repairs/validation.json', summary)
    return summary
