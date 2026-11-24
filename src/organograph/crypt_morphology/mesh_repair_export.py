"""Versioned parent-mesh repairs, with immutable originals and resume receipts."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path
import hashlib
import json
import time
import numpy as np
import pandas as pd

from .export import _json
from .mesh_repair import MeshRepairConfig, repair_mesh
from .radial_export import sha256


def geometry_hash(vertices, faces):
    h = hashlib.sha256(np.asarray(vertices, dtype='<f8').tobytes())
    h.update(np.asarray(faces, dtype='<i8').tobytes())
    return h.hexdigest()


def _repair_one(args):
    import vtk
    from vtk.util.numpy_support import vtk_to_numpy, numpy_to_vtkIdTypeArray
    record, output, config, signature = args
    output = Path(output)
    oid = f"{record['dataset']}/{record['label_uid']}"
    source = Path(record['mesh_path'])
    receipt = output/'receipts'/(oid+'.json')
    fingerprint = sha256(source)
    if receipt.exists():
        previous = json.loads(receipt.read_text())
        if previous['signature'] != signature or previous['source_sha256'] != fingerprint:
            raise ValueError('Repair inputs changed; choose a new output version')
        if previous['n_repairs'] and sha256(previous['mesh_path']) != previous['repaired_sha256']:
            raise ValueError('Corrected mesh changed after repair')
        return previous
    reader = vtk.vtkXMLPolyDataReader(); reader.SetFileName(str(source)); reader.Update()
    poly = reader.GetOutput()
    if poly.GetPoints() is None or poly.GetNumberOfPolys() == 0:
        raise ValueError(f'Empty source mesh: {source}')
    if np.any(np.diff(vtk_to_numpy(poly.GetPolys().GetOffsetsArray())) != 3):
        raise ValueError('Parent repair requires triangular input')
    v = vtk_to_numpy(poly.GetPoints().GetData()).astype(float)
    f = vtk_to_numpy(poly.GetPolys().GetConnectivityArray()).reshape(-1, 3).astype(int)
    repaired, audit = repair_mesh(v, f, config)
    target = source
    removed_cell_arrays = []
    if audit['n_repairs']:
        target = output/'meshes'/(oid+'.vtp'); target.parent.mkdir(parents=True, exist_ok=True)
        fixed = vtk.vtkPolyData(); fixed.DeepCopy(poly)
        cells = vtk.vtkCellArray()
        cells.SetData(numpy_to_vtkIdTypeArray(np.arange(len(f)+1, dtype=np.int64)*3, deep=True),
                      numpy_to_vtkIdTypeArray(np.ascontiguousarray(repaired.ravel(), dtype=np.int64), deep=True))
        fixed.SetPolys(cells)
        # Existing data are vertex stain labels in this dataset. Face attributes
        # would describe old triangles, so explicitly invalidate and record them.
        removed_cell_arrays = [fixed.GetCellData().GetArrayName(i) for i in range(fixed.GetCellData().GetNumberOfArrays())]
        fixed.GetCellData().Initialize()
        if fixed.GetPointData().GetNormals() is not None:
            fixed.GetPointData().RemoveArray(fixed.GetPointData().GetNormals().GetName())
        temporary = target.with_suffix('.vtp.tmp')
        writer = vtk.vtkXMLPolyDataWriter(); writer.SetFileName(str(temporary)); writer.SetInputData(fixed)
        if writer.Write() != 1: raise OSError(f'Could not save {target}')
        temporary.replace(target)
        check = vtk.vtkXMLPolyDataReader(); check.SetFileName(str(target)); check.Update()
        if not np.array_equal(vtk_to_numpy(check.GetOutput().GetPoints().GetData()), v):
            raise ValueError('Repair changed source vertex positions')
        if not np.array_equal(vtk_to_numpy(check.GetOutput().GetPolys().GetConnectivityArray()).reshape(-1, 3), repaired):
            raise ValueError('Corrected face serialization mismatch')
    result = dict(organoid_id=oid, dataset=record['dataset'], label_uid=record['label_uid'],
        source_path=str(source), mesh_path=str(target), source_sha256=fingerprint,
        repaired_sha256=sha256(target), source_geometry_sha256=geometry_hash(v, f),
        repaired_geometry_sha256=geometry_hash(v, repaired),
        vertex_coordinates_sha256=hashlib.sha256(np.asarray(v, dtype='<f8').tobytes()).hexdigest(),
        signature=signature, invalidated_cell_arrays=removed_cell_arrays, **audit)
    receipt.parent.mkdir(parents=True, exist_ok=True); _json(receipt, result)
    return result


def repair_parent_dataset(source_export, output, *, config=None, workers=8):
    """Audit every parent in the source selection, including failed crypt families."""
    source_export, output = Path(source_export).resolve(), Path(output).resolve()
    config = MeshRepairConfig() if config is None else config
    records = json.loads((source_export/'selection.json').read_text())
    unique = {}
    for record in records:
        oid = f"{record['dataset']}/{record['label_uid']}"
        if oid in unique and unique[oid]['mesh_path'] != record['mesh_path']:
            raise ValueError('Conflicting parent mesh paths')
        unique[oid] = record
    from . import mesh_repair
    settings = dict(schema='organograph_parent_mesh_repair_v1', source_export=str(source_export),
                    selection_sha256=sha256(source_export/'selection.json'), config=asdict(config),
                    code_sha256={str(p):sha256(p) for p in [Path(__file__), Path(mesh_repair.__file__)]})
    signature = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()
    output.mkdir(parents=True, exist_ok=True)
    if (output/'settings.json').exists() and json.loads((output/'settings.json').read_text()) != settings:
        raise ValueError('Repair settings changed; use a new output version')
    _json(output/'settings.json', settings)
    rows, start = [], time.monotonic()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = [pool.submit(_repair_one, (record, str(output), config, signature)) for record in unique.values()]
        for i, job in enumerate(as_completed(jobs), 1):
            rows.append(job.result())
            if i % 100 == 0 or i == len(jobs):
                print(f'Mesh audit {i}/{len(jobs)}: {sum(r["n_repairs"] for r in rows)} edge flips; '
                      f'{sum(r["n_unresolved"] for r in rows)} unresolved; {time.monotonic()-start:.1f}s', flush=True)
    rows.sort(key=lambda r:r['organoid_id'])
    columns = ['organoid_id', 'source_path', 'mesh_path', 'n_vertices', 'n_faces', 'n_repairs', 'n_unresolved',
               'area_relative_change', 'max_sampled_surface_change', 'source_sha256', 'repaired_sha256']
    pd.DataFrame([{k:r[k] for k in columns} for r in rows]).to_csv(output/'manifest.csv', index=False)
    _json(output/'mesh_overrides.json', {r['organoid_id']:dict(mesh_path=r['mesh_path'], mesh_repair={
        k:r[k] for k in ['source_path', 'source_sha256', 'source_geometry_sha256', 'repaired_geometry_sha256',
                        'vertex_coordinates_sha256', 'n_repairs', 'n_unresolved', 'vertex_positions_unchanged']})
        for r in rows if r['n_repairs']})
    summary = dict(organoids=len(rows), repaired_organoids=sum(r['n_repairs'] > 0 for r in rows),
        edge_flips=sum(r['n_repairs'] for r in rows), unresolved_candidates=sum(r['n_unresolved'] for r in rows),
        max_absolute_area_relative_change=max(abs(r['area_relative_change']) for r in rows),
        max_sampled_surface_change=max(r['max_sampled_surface_change'] for r in rows),
        vertex_positions_and_ids_preserved=True, elapsed_seconds=time.monotonic()-start)
    _json(output/'complete.json', summary)
    return summary
