"""Resumable, read-only HKS-to-cap dataset export for external learning projects."""
from dataclasses import dataclass, asdict
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import hashlib
import json
import os
import time
import shutil
import numpy as np
from scipy.sparse import csr_matrix, coo_matrix
from scipy.sparse.csgraph import dijkstra

from .basis import CapBasis
from .boundaries import ClippedPatch, OpeningShift, prepare_boundary_family
from .datasets import discover_hks_crypts, load_hks_parent
from .fields import ScalarField, fit_scalar_fields
from .io import save_basis, save_representation
from .parameterization import parameterize_patch
from .patches import extract_patch, triangle_areas, surface_moments
from .representation import fit_representation
from .tilts import opening_frame, cut_geometric_tilt
from .smoothing import BoundarySmoother


@dataclass(frozen=True)
class ExportConfig:
    degree: int = 16
    datasets: tuple = ('20250929', '20251201')
    min_day: float = 3.5
    offsets: tuple = (-.1, -.05, .05, .1)
    tilt_angles: tuple = (5., 10.)
    tilt_directions: tuple = (0., 90., 180., 270.)
    max_displacement_fraction: float = .25
    collar_fraction: float = .45
    regularization: float = 1e-8
    fields_config: str | None = None
    boundary_smoothing_fraction: float = 0.0
    smoothing_max_movement_fraction: float = .1


def _json(path, data):
    path = Path(path)
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')
    temporary.replace(path)


def boundary_distances(patch):
    """Physical edge-graph distance from this patch's OWN rim, not detector coordinates."""
    f, v = patch.faces, patch.vertices
    edges = np.unique(np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1), axis=0)
    lengths = np.linalg.norm(v[edges[:, 0]]-v[edges[:, 1]], axis=1)
    graph = coo_matrix((np.tile(lengths, 2), (edges.ravel(order='F'), edges[:, ::-1].ravel(order='F'))),
                       shape=(len(v), len(v))).tocsr()
    return dijkstra(graph, directed=False, indices=patch.boundary, min_only=True)


def _fields(config_path, record, vertices, faces, metadata, data_root):
    """Optional NPZ/VTP adapter; geometry identity is required before transfer."""
    if not config_path:
        return {}
    cfg = json.loads(Path(config_path).read_text())
    path = Path(cfg['path_template'].format(data_root=str(data_root), **record))
    names = [spec.get('key', name) for name, spec in cfg['fields'].items()]
    if not path.is_file():
        raise FileNotFoundError(path)
    if path.suffix.lower() == '.vtp':
        import vtk
        from vtk.util.numpy_support import vtk_to_numpy
        reader = vtk.vtkXMLPolyDataReader()
        reader.SetFileName(str(path)); reader.Update()
        poly = reader.GetOutput()
        if poly.GetPoints() is None or not poly.GetNumberOfPolys():
            raise ValueError('Scalar-field VTP has no surface geometry')
        cells = poly.GetPolys()
        if np.any(np.diff(vtk_to_numpy(cells.GetOffsetsArray())) != 3):
            raise ValueError('Scalar-field VTP must preserve the triangular parent mesh')
        z = dict(vertices=vtk_to_numpy(poly.GetPoints().GetData()),
                 faces=vtk_to_numpy(cells.GetConnectivityArray()).reshape(-1, 3))
        for name in names:
            array = poly.GetPointData().GetArray(name)
            if array is None:
                raise ValueError(f'Missing VTP scalar field: {name}')
            z[name] = vtk_to_numpy(array)
    else:
        with np.load(path, allow_pickle=False) as archive:
            z = {key: archive[key].copy() for key in archive.files
                 if key in names or key in ('mesh_geometry_sha256', 'vertices', 'faces')}
    if 'mesh_geometry_sha256' in z:
        if str(z['mesh_geometry_sha256'].item()) != metadata['mesh_geometry_sha256']:
            raise ValueError('Scalar-field parent mesh fingerprint mismatch')
    elif 'vertices' in z and 'faces' in z:
        if z['vertices'].shape != vertices.shape or not np.allclose(z['vertices'], vertices, atol=1e-9, rtol=0):
            raise ValueError('Scalar-field parent coordinates mismatch')
        if not np.array_equal(z['faces'], faces):
            raise ValueError('Scalar-field parent faces mismatch')
    else:
        raise ValueError('Field NPZ requires mesh_geometry_sha256 or original vertices and faces')
    output = {}
    for name, spec in cfg['fields'].items():
        key = spec.get('key', name)
        if key not in z:
            raise ValueError(f'Missing scalar field: {key}')
        values = np.asarray(z[key], float)
        if values.shape != (len(vertices),):
            raise ValueError(f'Scalar {name} must have one value per parent vertex')
        output[name] = ScalarField(values, spec.get('units', 'unspecified'), dict(spec, source_path=str(path)))
    return output


def _one_family(arguments):
    record, data_root, output, config_dict, signature, *reuse = arguments
    cfg = ExportConfig(**config_dict)
    output = Path(output)
    family_id = f"{record['dataset']}/{record['label_uid']}/crypt_{record['crypt_index']:03d}"
    directory = output/'samples'/family_id
    receipt = directory/'family.json'
    source_paths = [Path(record[key]) for key in ['mesh_path', 'segmentation_path']]
    if cfg.fields_config:
        field_cfg = json.loads(Path(cfg.fields_config).read_text())
        source_paths.append(Path(field_cfg['path_template'].format(data_root=str(data_root), **record)))
    source_stats = {str(p): dict(size=p.stat().st_size, mtime_ns=p.stat().st_mtime_ns) for p in source_paths if p.exists()}
    if receipt.exists():
        previous = json.loads(receipt.read_text())
        if previous['signature'] != signature:
            raise ValueError('Export configuration changed; use a new output directory')
        if previous.get('source_stats') != source_stats:
            raise ValueError('Source files changed since export; use a new output directory')
        if all(not row.get('path') or (output/row['path']).is_file() for row in previous['rows']):
            return previous['rows'], True
    directory.mkdir(parents=True, exist_ok=True)
    if reuse and reuse[0] and 'mesh_repair' not in record:
        original_root = Path(reuse[0])
        previous_receipt = original_root/'samples'/family_id/'family.json'
        if previous_receipt.exists():
            previous = json.loads(previous_receipt.read_text())
            if previous.get('source_stats') == source_stats:
                for row in previous['rows']:
                    if row.get('path'):
                        shutil.copy2(original_root/row['path'], output/row['path'])
                _json(receipt, dict(signature=signature, source_stats=source_stats, rows=previous['rows'],
                                   reused_from=str(previous_receipt)))
                return previous['rows'], True
    common = {key: record[key] for key in ['dataset', 'timepoint', 'day', 'label_uid', 'crypt_index']}
    common.update(family_id=family_id, organoid_id=f"{record['dataset']}/{record['label_uid']}", degree=cfg.degree)
    variants = [('baseline', dict(kind='baseline'))]
    variants += [(f'offset_{x:+.3f}', dict(kind='offset', offset_fraction=x)) for x in cfg.offsets]
    variants += [(f'tilt_{a:05.1f}_{d:05.1f}', dict(kind='geometric_tilt', angle_degrees=a, direction_degrees=d))
                 for a in cfg.tilt_angles for d in cfg.tilt_directions]
    rows = []
    try:
        v, f, ids, neighbors, metadata = load_hks_parent(record)
        patch = extract_patch(v, f, ids)
        basis = CapBasis.build(cfg.degree)
        radius = surface_moments(patch.vertices, patch.faces)[2]
        family = prepare_boundary_family(v, f, ids, max_displacement=cfg.max_displacement_fraction*radius,
            collar_width=cfg.collar_fraction*radius, forbidden_vertex_ids=neighbors)
        smoother = (BoundarySmoother(family, cfg.boundary_smoothing_fraction*radius,
                    cfg.smoothing_max_movement_fraction*radius, radius)
                    if cfg.boundary_smoothing_fraction else None)
        parent_fields = _fields(cfg.fields_config, record, v, f, metadata, data_root)
        frame = None  # A failed plane estimate must not prevent baseline/offset export.
        metadata.update(organoid_id=common['organoid_id'], family_id=family_id,
                        segmentation_sha256=hashlib.sha256(Path(record['segmentation_path']).read_bytes()).hexdigest())
        for key in ['mesh_path', 'segmentation_path']:
            metadata[key+'_relative_to_data_root'] = os.path.relpath(record[key], data_root)
        for name, variant in variants:
            row = dict(common, variant=name, sample_id=family_id+'/'+name, **variant)
            try:
                if name == 'baseline':
                    matrix = csr_matrix((np.ones(len(patch.vertices)), (np.arange(len(patch.vertices)), patch.source_vertex_ids)),
                                        shape=(len(patch.vertices), len(v)))
                    cut = ClippedPatch(patch, matrix)
                    level = family.signed_distance
                else:
                    if variant['kind'] == 'offset':
                        shift = OpeningShift(name, offset=variant['offset_fraction']*radius)
                        level = family.level_set(shift)
                        cut = family.cut(shift)
                    else:
                        frame = opening_frame(patch) if frame is None else frame
                        cut, measured, level = cut_geometric_tilt(family, variant['angle_degrees'], variant['direction_degrees'], frame=frame, return_level=True)
                        variant = dict(variant, **measured)
                        row['measured_plane_angle_degrees'] = measured['measured_plane_angle_degrees']
                raw_rim = cut.patch.vertices[cut.patch.boundary].copy()
                smoothing_info = dict(method='none')
                if smoother is not None:
                    cut, smoothing_info = smoother.smooth(level, cut)
                    row.update({key: smoothing_info[key] for key in ['perimeter_ratio', 'roughness_before',
                        'roughness_after', 'rim_movement_rms_relative', 'rim_movement_max_relative', 'area_relative_change',
                        'strength_factor', 'refined_zero_field_faces']})
                mapped = parameterize_patch(cut.patch, half_angle=basis.half_angle)
                rep = fit_representation(cut.patch, mapped, basis, regularization=cfg.regularization)
                scalar_fields = {key: ScalarField(cut.transfer(item.values), item.units, item.metadata)
                                 for key, item in parent_fields.items()}
                field_values, field_coefficients, field_info = fit_scalar_fields(cut.patch, mapped, basis, scalar_fields)
                interp = cut.interpolation
                rep.metadata = dict(metadata, sample_id=row['sample_id'], variant=variant, baseline_rms_radius=radius,
                    export_schema='organograph_crypt_dataset_v1', scalar_fields=field_info,
                    alignment='source frame, area centered; phase=0; no cohort or family alignment',
                    boundary_smoothing=smoothing_info,
                    shared_core_distance_fraction=cfg.max_displacement_fraction+
                        (cfg.smoothing_max_movement_fraction if smoother is not None else 0.))
                row.update(basis_id=basis.identifier, path=str((directory/(name+'.npz')).relative_to(output)),
                    rms_radius=rep.rms_radius, surface_area=rep.surface_area,
                    relative_fit_error=rep.diagnostics['fit_rmse_relative_rms'], n_vertices=len(cut.patch.vertices),
                    n_faces=len(cut.patch.faces), source_mesh_hash=metadata['mesh_geometry_sha256'],
                    data_rank=rep.diagnostics['data_rank'], status='ok', error='')
                if rep.diagnostics['data_rank'] != basis.n_modes:
                    row.update(status='rank_deficient', error='Unregularized fit is not full rank')
                target = output/row['path']
                temporary = target.with_suffix('.npz.tmp')
                save_representation(temporary, rep, patch=cut.patch, mapping=mapped, extra_arrays=dict(
                    parent_interpolation_data=interp.data, parent_interpolation_indices=interp.indices,
                    parent_interpolation_indptr=interp.indptr, parent_interpolation_shape=interp.shape,
                    distance_to_boundary=boundary_distances(cut.patch),
                    signed_distance_to_baseline_boundary=interp @ family.signed_distance,
                    selected_source_vertex_ids=ids, field_values=field_values, field_coefficients=field_coefficients,
                    field_valid=np.isfinite(field_values), raw_boundary_vertices=raw_rim))
                temporary.replace(target)
            except (ValueError, OSError, RuntimeError, np.linalg.LinAlgError) as error:
                row.update(status='rejected', path='', error=f'{type(error).__name__}: {error}')
            rows.append(row)
    except (ValueError, OSError, RuntimeError, np.linalg.LinAlgError) as error:
        rows = [dict(common, variant=name, sample_id=family_id+'/'+name, **variant, status='family_failed', path='',
                     error=f'{type(error).__name__}: {error}') for name, variant in variants]
    _json(receipt, dict(signature=signature, source_stats=source_stats, rows=rows))
    return rows, False


def export_dataset(data_root, output, *, config=None, workers=4, limit=None, mesh_overrides=None, reuse_from=None):
    """Attempt every eligible crypt/cut, retaining explicit failures and resume receipts.

    Export raw, centered physical coefficients so the learning project can fit
    preprocessing on training organoids only. Size-only mode is a reversible
    division by the recorded radius; no duplicate files or shared-family frames.
    """
    config = ExportConfig() if config is None else config
    basis = CapBasis.build(config.degree)
    if not 0 < config.max_displacement_fraction < config.collar_fraction:
        raise ValueError('Invalid displacement/collar widths')
    if max(map(abs, config.offsets), default=0) > config.max_displacement_fraction:
        raise ValueError('Offset exceeds displacement bound')
    if not np.isfinite(config.boundary_smoothing_fraction) or config.boundary_smoothing_fraction < 0:
        raise ValueError('Smoothing fraction must be finite and nonnegative')
    if config.boundary_smoothing_fraction and not (0 < config.smoothing_max_movement_fraction <
                                                   config.collar_fraction-config.max_displacement_fraction):
        raise ValueError('Smoothing movement bound must fit in the computational collar')
    data_root, output = Path(data_root).resolve(), Path(output).resolve()
    records = discover_hks_crypts(data_root, datasets=config.datasets, min_day=config.min_day)
    records = records if limit is None else records[:limit]
    if mesh_overrides is not None:
        overrides = json.loads(Path(mesh_overrides).read_text())
        for record in records:
            oid = f"{record['dataset']}/{record['label_uid']}"
            if oid in overrides:
                item = overrides[oid]
                repair = item['mesh_repair']
                if Path(repair['source_path']).resolve() != Path(record['mesh_path']).resolve():
                    raise ValueError('Repair does not refer to the selected source mesh')
                if hashlib.sha256(Path(record['mesh_path']).read_bytes()).hexdigest() != repair['source_sha256']:
                    raise ValueError('Original parent mesh changed after repair')
                record.update(item)
    if reuse_from is not None:
        reuse_from = Path(reuse_from).resolve()
        old = json.loads((reuse_from/'settings.json').read_text())
        if old['config'] != json.loads(json.dumps(asdict(config))) or Path(old['data_root']) != data_root:
            raise ValueError('Reusable cap export uses different settings')
        if reuse_from == output:
            raise ValueError('Repair exports must use a new output directory')
    output.mkdir(parents=True, exist_ok=True)
    settings = dict(schema='organograph_crypt_dataset_v1', config=asdict(config), basis_id=basis.identifier,
                    data_root=str(data_root), n_families=len(records))
    if mesh_overrides is not None:
        settings['mesh_overrides'] = dict(path=str(Path(mesh_overrides).resolve()),
            sha256=hashlib.sha256(Path(mesh_overrides).read_bytes()).hexdigest())
    if reuse_from is not None:
        settings['reused_export'] = dict(path=str(reuse_from),
            manifest_sha256=hashlib.sha256((reuse_from/'manifest.csv').read_bytes()).hexdigest())
    if config.fields_config:
        settings['fields_config_sha256'] = hashlib.sha256(Path(config.fields_config).read_bytes()).hexdigest()
    signature = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()
    if (output/'settings.json').exists():
        if json.loads((output/'settings.json').read_text())['signature'] != signature:
            raise ValueError('Output contains a different configuration/selection; use another directory')
    _json(output/'settings.json', dict(settings, signature=signature))
    save_basis(output/'basis.json', basis)
    _json(output/'selection.json', records)
    arguments = [(record, str(data_root), str(output), asdict(config), signature,
                  str(reuse_from) if reuse_from is not None else None) for record in records]
    rows, resumed, started = [], 0, time.monotonic()
    def receive(result):
        nonlocal resumed
        batch, cached = result
        rows.extend(batch); resumed += int(cached)
    with ProcessPoolExecutor(max_workers=workers) as executor:
        futures = [executor.submit(_one_family, arg) for arg in arguments]
        for i, future in enumerate(as_completed(futures), 1):
            receive(future.result())
            if i % 25 == 0 or i == len(futures):
                print(f'{i}/{len(futures)} crypt families; {sum(r["status"]=="ok" for r in rows)} accepted samples; '
                      f'{time.monotonic()-started:.1f}s; resumed {resumed}', flush=True)
    rows.sort(key=lambda r: r['sample_id'])
    columns = list(dict.fromkeys(key for row in rows for key in row))
    temporary = output/'manifest.csv.tmp'
    with temporary.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader(); writer.writerows(rows)
    temporary.replace(output/'manifest.csv')
    from collections import Counter
    summary = dict(n_families=len(records), n_organoids=len({r['organoid_id'] for r in rows}),
                   samples_by_status=dict(Counter(r['status'] for r in rows)), elapsed_seconds=time.monotonic()-started,
                   resumed_families=resumed, basis_id=basis.identifier, degree=config.degree)
    _json(output/'summary.json', summary)
    return summary
