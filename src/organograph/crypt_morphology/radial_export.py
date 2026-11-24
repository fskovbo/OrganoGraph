"""Lightweight radial sidecars for the existing smoothed cap/mesh export.

Source geometry is referenced, never reconstructed from XYZ cap coefficients.
Every attempted sample remains in the manifest, including explicit exclusions.
"""
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path
import hashlib
import json
import os
import time
import shutil
import numpy as np
import pandas as pd
from scipy.linalg import solve

from .basis import CapBasis
from .patches import triangle_areas
from .radial_metrics import load_export_patch, reconstruction_metrics
from .radial_representation import (
    SCHEMA, fit_radial_representation, cap_from_points, _basis_matrix,
    load_radial_representation,
)


DATASET_SCHEMA = 'organograph_radial_dataset_v1'


@dataclass(frozen=True)
class RadialExportConfig:
    degree: int = 16
    opening_order: int = 8
    regularization: float = 1e-8
    n_rings: int = 24
    n_sectors: int = 96
    max_surface_rms_relative: float = .02
    max_rim_rms_relative: float = .05

    def __post_init__(self):
        if not 1 <= self.degree <= 32 or self.opening_order < 0:
            raise ValueError('Invalid body degree/opening order')
        if self.n_rings < self.degree or self.n_sectors < 4*max(self.degree, self.opening_order):
            raise ValueError('QC grid is too coarse for the requested degrees')
        if any(not np.isfinite(v) or v <= 0 for v in
               [self.max_surface_rms_relative, self.max_rim_rms_relative]):
            raise ValueError('QC error limits must be positive and finite')


def sha256(path):
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def read_blacklist(path=None):
    """Explicit IDs and reasons; no morphology/class inference or score-based IDs."""
    data = dict(families=[], samples=[]) if path is None else json.loads(Path(path).read_text())
    result = dict(families={}, samples={})
    for group, key in [('families', 'family_id'), ('samples', 'sample_id')]:
        for entry in data.get(group, []):
            if not entry.get(key) or not str(entry.get('reason', '')).strip():
                raise ValueError('Each blacklist entry needs an exact ID and a reason')
            if entry[key] in result[group]:
                raise ValueError('Duplicate blacklist ID')
            result[group][entry[key]] = entry
    return result


def _scalar_coefficients(source, patch, rep):
    """Refit source-vertex scalar values in the radial chart; preserve missingness."""
    with np.load(source, allow_pickle=False) as z:
        values = z['field_values'] if 'field_values' in z.files else np.empty((len(patch.vertices), 0))
        original = json.loads(str(z['metadata_json'].item())).get('metadata', {})
        info = original.get('scalar_fields', [])
    if values.shape != (len(patch.vertices), len(info)):
        raise ValueError('Source scalar values and channel metadata disagree')
    result = np.full((rep.basis.n_modes, len(info)), np.nan)
    diagnostics = []
    if not len(info):
        return result, diagnostics
    bary = np.array([[2/3, 1/6, 1/6], [1/6, 2/3, 1/6], [1/6, 1/6, 2/3]])
    points = np.einsum('qa,fad->fqd', bary, patch.vertices[patch.faces]).reshape(-1, 3)
    q, _ = cap_from_points(points, rep.frame, rep.opening_coefficients)
    matrix = _basis_matrix(rep.basis, q)
    weights = np.repeat(triangle_areas(patch.vertices, patch.faces)/3, 3)
    penalty = rep.basis.regularization_weights()**2
    for i, channel in enumerate(info):
        target = np.einsum('qa,fa->fq', bary, values[patch.faces, i]).ravel()
        valid = np.isfinite(target)
        item = dict(channel, valid_area_fraction=float(weights[valid].sum()/weights.sum()), status='insufficient_observations')
        if valid.sum() >= rep.basis.n_modes:
            w = weights[valid]/weights[valid].sum(); b = matrix[valid]
            gram = b.T @ (w[:, None]*b)
            if np.linalg.matrix_rank(gram) == rep.basis.n_modes:
                result[:, i] = solve(gram+1e-8*np.diag(penalty), b.T @ (w*target[valid]), assume_a='pos')
                item['status'] = 'ok'
            else:
                item['status'] = 'insufficient_rank'
        diagnostics.append(item)
    return result, diagnostics


def fit_export_sample(record, source_root, output, config):
    source_root, output = Path(source_root), Path(output)
    source = source_root/record['path']
    row = {key:record.get(key, '') for key in ['sample_id', 'family_id', 'organoid_id', 'dataset',
        'timepoint', 'day', 'label_uid', 'crypt_index', 'variant', 'kind', 'offset_fraction',
        'angle_degrees', 'direction_degrees']}
    row.update(source_path=os.path.relpath(source, output), source_sha256=sha256(source),
        degree=config.degree, opening_order=config.opening_order, origin_policy='opening_center_nearest_feasible_v1', path='')
    patch, _, metadata = load_export_patch(source)
    rep = fit_radial_representation(patch, degree=config.degree, opening_order=config.opening_order,
                                    regularization=config.regularization)
    metrics = reconstruction_metrics(rep, patch, n_rings=config.n_rings, n_sectors=config.n_sectors)
    reasons = []
    if metrics['geometry_warning']:
        reasons.append('decoded_geometry_warning')
    if metrics['symmetric_surface_rms_relative'] > config.max_surface_rms_relative:
        reasons.append('surface_reconstruction_error')
    if metrics['rim_rms_relative'] > config.max_rim_rms_relative:
        reasons.append('rim_reconstruction_error')
    # Recheck borderline decisions and all QC failures with denser tessellation.
    coarse = metrics['symmetric_surface_rms_relative']
    refined = bool(reasons or coarse > .8*config.max_surface_rms_relative)
    if refined:
        metrics = reconstruction_metrics(rep, patch, n_rings=48, n_sectors=192)
        reasons = []
        if metrics['geometry_warning']: reasons.append('decoded_geometry_warning')
        if metrics['symmetric_surface_rms_relative'] > config.max_surface_rms_relative: reasons.append('surface_reconstruction_error')
        if metrics['rim_rms_relative'] > config.max_rim_rms_relative: reasons.append('rim_reconstruction_error')
    field_coefficients, field_info = _scalar_coefficients(source, patch, rep)
    target = output/'samples'/record['family_id']/(record['variant']+'.npz')
    target.parent.mkdir(parents=True, exist_ok=True)
    meta = dict(schema=SCHEMA, dataset_schema=DATASET_SCHEMA, degree=rep.degree, basis=rep.basis.to_dict(),
        diagnostics=rep.diagnostics, frame_diagnostics=rep.frame.diagnostics,
        source=dict(sample_id=record['sample_id'], family_id=record['family_id'],
                    path=os.path.relpath(source, target.parent), sha256=row['source_sha256'],
                    metadata=metadata.get('metadata', {})),
        origin_policy=row['origin_policy'], scalar_fields=field_info, quality=metrics,
        quality_exclusions=reasons, export_config=asdict(config))
    temporary = target.with_suffix('.npz.tmp')
    with temporary.open('wb') as handle:
        np.savez_compressed(handle, coefficients=rep.coefficients,
            opening_coefficients=rep.opening_coefficients, origin=rep.frame.origin,
            axes=rep.frame.axes, scale=rep.frame.scale, field_coefficients=field_coefficients,
            metadata_json=json.dumps(meta, allow_nan=False))
    temporary.replace(target)
    row.update(rep.diagnostics); row.update(metrics)
    row.update(path=str(target.relative_to(output)), rms_radius=rep.frame.scale, n_source_faces=len(patch.faces),
        qc_refined=refined, coarse_surface_rms_relative=coarse, status='quality_rejected' if reasons else 'ok',
        error='; '.join(reasons), scalar_channels=len(field_info))
    return row


def _export_family(task):
    source_root, output, records, config, blacklist, *reuse = task
    source_root, output = Path(source_root), Path(output)
    family = records[0]['family_id']; receipt = output/'receipts'/(family+'.json')
    stats = {r['sample_id']: [int((source_root/r['path']).stat().st_size), int((source_root/r['path']).stat().st_mtime_ns)]
             for r in records if r.get('path') and r['status'] == 'ok'}
    if receipt.exists():
        saved = json.loads(receipt.read_text())
        if saved['source_stats'] != stats: raise ValueError('Source files changed after radial export')
        return saved['rows']
    if reuse and reuse[0]:
        previous_root = Path(reuse[0])
        previous_receipt = previous_root/'receipts'/(family+'.json')
        if previous_receipt.exists():
            previous = json.loads(previous_receipt.read_text())
            if previous['source_stats'] == stats:
                record_map = {r['sample_id']:r for r in records}
                for row in previous['rows']:
                    if not row.get('path'): continue
                    source = source_root/record_map[row['sample_id']]['path']
                    if sha256(source) != row['source_sha256']:
                        raise ValueError('Reusable radial fit source geometry changed')
                    target = output/row['path']; target.parent.mkdir(parents=True, exist_ok=True)
                    relative = os.path.relpath(source, target.parent)
                    with np.load(previous_root/row['path'], allow_pickle=False) as z:
                        metadata = json.loads(str(z['metadata_json'].item()))
                        if metadata['source']['path'] == relative:
                            shutil.copy2(previous_root/row['path'], target)
                        else:
                            arrays = {k:z[k].copy() for k in z.files}
                            metadata['source']['path'] = relative
                            arrays['metadata_json'] = json.dumps(metadata, allow_nan=False)
                            temporary = target.with_suffix('.tmp')
                            with temporary.open('wb') as handle: np.savez_compressed(handle, **arrays)
                            temporary.replace(target)
                    row['source_path'] = os.path.relpath(source, output)
                receipt.parent.mkdir(parents=True, exist_ok=True)
                temporary = receipt.with_suffix('.tmp')
                temporary.write_text(json.dumps(dict(source_stats=stats, rows=previous['rows'],
                    reused_from=str(previous_receipt)), indent=2, allow_nan=False)+'\n')
                temporary.replace(receipt)
                return previous['rows']
    rows = []
    for record in records:
        row = {k:record.get(k, '') for k in ['sample_id', 'family_id', 'organoid_id', 'dataset', 'timepoint',
               'day', 'label_uid', 'crypt_index', 'variant', 'kind']}
        row.update(path='', source_path=os.path.relpath(source_root/record['path'], output) if record.get('path') else '')
        excluded = blacklist['families'].get(family) or blacklist['samples'].get(record['sample_id'])
        if excluded:
            rows.append(dict(row, status='blacklisted', error=excluded['reason'])); continue
        if record['status'] != 'ok' or not record.get('path'):
            rows.append(dict(row, status='unavailable_source', error=record.get('error', 'Unavailable cap export'))); continue
        try:
            rows.append(fit_export_sample(record, source_root, output, config))
        except (ValueError, RuntimeError, OSError, np.linalg.LinAlgError) as exc:
            rows.append(dict(row, status='fit_failed', error=f'{type(exc).__name__}: {exc}'))
    baseline_ok = any(r['variant'] == 'baseline' and r['status'] == 'ok' for r in rows)
    for row in rows:
        row['training_eligible'] = baseline_ok and row['status'] == 'ok'
        row['training_exclusion'] = '' if row['training_eligible'] else ('baseline_unavailable' if row['status'] == 'ok' else row['status'])
    receipt.parent.mkdir(parents=True, exist_ok=True)
    temporary = receipt.with_suffix('.tmp')
    temporary.write_text(json.dumps(dict(source_stats=stats, rows=rows), indent=2, allow_nan=False)+'\n')
    temporary.replace(receipt)
    return rows


def export_radial_dataset(source_root, output=None, *, config=None, workers=12, blacklist_path=None, limit=None, reuse_from=None):
    source_root = Path(source_root).resolve()
    output = source_root/'radial_v1' if output is None else Path(output).resolve()
    config = RadialExportConfig() if config is None else config
    blacklist = read_blacklist(blacklist_path)
    if reuse_from is not None:
        reuse_from = Path(reuse_from).resolve()
        old = json.loads((reuse_from/'settings.json').read_text())
        if old['config'] != asdict(config) or old['blacklist'] != blacklist:
            raise ValueError('Reusable radial export uses different fit settings or exclusions')
        if reuse_from == output:
            raise ValueError('Repaired radial export must use a new output directory')
    output.mkdir(parents=True, exist_ok=True)
    from . import radial_representation, radial_metrics, radial, mesh_quality
    files = [Path(__file__)] + [Path(module.__file__) for module in (radial_representation, radial_metrics, radial, mesh_quality)]
    signature = dict(schema=DATASET_SCHEMA, source_root=os.path.relpath(source_root, output),
        source_manifest_sha256=sha256(source_root/'manifest.csv'), config=asdict(config),
        blacklist=blacklist, limit=limit, code_sha256={str(p):sha256(p) for p in files},
        origin_policy='opening_center_nearest_feasible_v1',
        quality_policy='Fixed representation-fidelity limits, not a diagnosis of segmentation errors; rejected fits remain stored')
    if reuse_from is not None:
        signature['reused_export'] = dict(path=str(reuse_from), manifest_sha256=sha256(reuse_from/'manifest.csv'))
    settings = output/'settings.json'
    if settings.exists() and json.loads(settings.read_text()) != signature:
        raise ValueError('Radial export inputs/settings changed; choose a new output version')
    settings.write_text(json.dumps(signature, indent=2)+'\n')
    (output/'basis.json').write_text(json.dumps(CapBasis.build(config.degree).to_dict(), indent=2)+'\n')
    (output/'blacklist.json').write_text(json.dumps(blacklist, indent=2)+'\n')
    manifest = pd.read_csv(source_root/'manifest.csv').fillna('')
    families = sorted(manifest.family_id.unique())
    if limit is not None: families = families[:limit]
    tasks = [(source_root, output, manifest[manifest.family_id.eq(family)].to_dict('records'), config, blacklist,
              str(reuse_from) if reuse_from is not None else None) for family in families]
    rows = []; start = time.monotonic()
    with ProcessPoolExecutor(max_workers=workers) as executor:
        jobs = [executor.submit(_export_family, task) for task in tasks]
        for i, job in enumerate(as_completed(jobs), 1):
            rows.extend(job.result())
            if i % 25 == 0 or i == len(jobs):
                table = pd.DataFrame(rows).sort_values('sample_id')
                temp = output/'manifest.csv.tmp'; table.to_csv(temp, index=False); temp.replace(output/'manifest.csv')
                print(f'{i}/{len(tasks)} families; {len(rows)} records; {time.monotonic()-start:.0f}s; '+str(table.status.value_counts().to_dict()), flush=True)
    table = pd.DataFrame(rows)
    summary = dict(families=len(families), samples=len(rows), statuses=table.status.value_counts().to_dict(),
        training_samples=int(table.training_eligible.sum()), training_families=table[table.training_eligible].family_id.nunique(),
        elapsed_seconds=time.monotonic()-start, output=str(output))
    (output/'complete.json').write_text(json.dumps(summary, indent=2)+'\n')
    return summary


def radial_source_path(path, *, verify=False):
    """Resolve a sidecar's source mesh even after moving the whole dataset tree."""
    path = Path(path)
    with np.load(path, allow_pickle=False) as z:
        source = json.loads(str(z['metadata_json'].item()))['source']
    result = (path.parent/source['path']).resolve()
    if verify and sha256(result) != source['sha256']:
        raise ValueError('Referenced source mesh content changed')
    return result
