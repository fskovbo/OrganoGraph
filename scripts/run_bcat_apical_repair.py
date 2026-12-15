"""Optional Bcat 22 workflow. The original TIFFs and notebook 21 remain unchanged."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile

import run_bcat_apical as baseline
from organograph.mesh import lumen_repair as repair

OUT = baseline.EXPORTS/'bcat_apical_repair'


def sources():
    result = baseline.sources()
    for name, src in result.items():
        with np.load(src['nuclei']) as z:
            meta = json.loads(str(z['metadata_json']))
        dataset = Path(meta['nuclei_metadata']['source_csv']).parents[1]
        src['crypts'] = str(dataset/'crypt_segmentations_mesh'/name.split('_')[0]/(name+'.npz'))
        src['dapi'] = str(Path(src['bcat']).with_name('R1_DAPI.tif'))
    return result


def _digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:14]


def _code(*modules):
    return [hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest() for m in modules]


def _geometry(name, src, folder, tube_radius):
    with np.load(src['nuclei']) as z, np.load(src['crypts']) as crypt:
        if str(crypt['label_uid']) != name:
            raise ValueError('Crypt detections belong to another organoid')
        original = json.loads(str(z['metadata_json']))['source_mesh']
        if Path(str(crypt['mesh_path'])).resolve() != Path(original['path']).resolve():
            raise ValueError('Crypt and fluorescence source meshes differ')
        v = z['vertices'][z['original_to_bcat_vertex']]
        axes = repair.crypt_axes(v, crypt['d_crypts'])
    labels, bcat, dapi = (tifffile.memmap(src[k], mode='r') for k in ('labels','bcat','dapi'))
    step = .5
    source, paths, log = repair.restore_lumen(
        labels, src['label_id'], bcat, dapi, axes, spacing_zyx=src['spacing_zyx'],
        origin_xyz=src['origin_xyz'], step=step, tube_radius=tube_radius)
    fixed = repair.corrected_tissue(labels, src['label_id'], source, src['spacing_zyx'], step=step)
    target = folder/'corrected_tissue.tif'
    sz, sy, sx = src['spacing_zyx']
    tifffile.imwrite(target, fixed, photometric='minisblack', resolution=(1.e4/sx, 1.e4/sy),
                     resolutionunit='CENTIMETER', metadata={'axes':'ZYX', 'spacing':sz, 'unit':'um'})
    del fixed
    np.savez_compressed(folder/'repair.npz', source=source, step_um=step, origin_xyz=src['origin_xyz'],
                        **{f'axis_{i}':a for i,a in enumerate(axes)},
                        **{f'path_{i}':p for i,p in enumerate(paths)})
    qc = baseline._build(folder, dict(src, labels=str(target)), {}, (1., 3.), 1)
    if qc['outside_basal'] or qc['euler'] != 2 or qc['wall_p95_um'] > 2.:
        raise ValueError(f'{name} failed basal containment, topology or mask checks')
    qc.update(crypts=len(axes), restored=sum(r['status']=='Recovered' for r in log),
              bridges=len(paths), tube_um3=float((source==3).sum()*step**3),
              bridge_lengths_um=[float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum()) for p in paths])
    return dict(quality=qc, crypts=log)


def _provenance(rec):
    """Classify by the nearest unsmoothed wall and test for missing lobes."""
    from scipy.ndimage import binary_erosion
    from scipy.spatial import cKDTree
    with np.load(rec['folder']/'repair.npz') as z:
        source = z['source']
        mask = source > 0
        edge = mask & ~binary_erosion(mask)
        wall = np.argwhere(edge)[:, ::-1]*z['step_um'] + z['origin_xyz']
    sites = rec['sample_xyz']
    gap = cKDTree(sites).query(wall)[0]
    if np.mean(gap > 3.) > .01 or gap.max() > 6.:
        raise ValueError('A lumen branch may have been lost during cleanup. Inspect the mask.')
    return source[edge][cKDTree(wall).query(sites)[1]]


def prepare(inputs=None, *, tube_radius=1.8, force=False):
    """Prepare corrected tissue masks and projections. Reuse unchanged intermediates."""
    results = {}
    for name, src in (sources() if inputs is None else inputs).items():
        stamps = {k: (Path(src[k]).stat().st_size, Path(src[k]).stat().st_mtime_ns)
                  for k in ('crypts', 'labels', 'bcat', 'dapi', 'nuclei')}
        key = dict(source=src, stamps=stamps, radius=tube_radius,
                   builder=_digest(Path(__file__).read_text().split('def _provenance')[0]),
                   code=_code(repair, baseline, baseline.apical, baseline.volume, baseline.projection))
        folder = OUT/name/_digest(key)
        folder.mkdir(parents=True, exist_ok=True)
        meta = folder/'result.json'
        if force or not all((folder/f).is_file() for f in ('result.json', 'repair.npz', 'corrected_tissue.tif',
                                                          'apical.ply', 'nuclei.csv', 'projection.npz')):
            print('Recovering lumen', name, flush=True)
            data = _geometry(name, src, folder, tube_radius)
            meta.write_text(json.dumps(dict(**key, **data), indent=2, default=str))
        data = json.loads(meta.read_text())
        with np.load(folder/'projection.npz') as z:
            results[name] = dict(z, folder=folder, source=dict(src, labels=str(folder/'corrected_tissue.tif')),
                                 quality=data['quality'], crypts=data['crypts'])
        results[name]['provenance'] = _provenance(results[name])
    return results


def basal_meshes(records):
    """Load the registered XYZ surfaces used for the basal containment check."""
    meshes = {}
    for name, rec in records.items():
        with np.load(rec['source']['nuclei']) as z:
            meshes[name] = (z['vertices'].astype(np.float32), z['faces'].astype(np.int32))
    return meshes


def run(inputs=None, *, tube_radius=1.8, depth_penalty=.035, force=False):
    """Reuse the pooled basal parameters with a preference for shallow apical bands."""
    from organograph.projection import apical_tracking as tracker, adaptive, layer_flow, membrane_tracking
    from organograph.projection.tracked_bands import SearchParameters

    study = json.loads((baseline.EXPORTS/'bcat_projection_study'/'manifest.json').read_text())
    config = study['parameters'][study['pooled_choice']].copy()
    config['depth_penalty'] = depth_penalty
    params = SearchParameters(**config)
    records = prepare(inputs, tube_radius=tube_radius, force=force)
    manifest, summary, scores, crypts = {}, [], [], []
    for name, rec in records.items():
        folder, src = rec['folder'], rec['source']
        key = dict(config=config, code=_code(tracker, tracker.bands, tracker.quality, adaptive, layer_flow,
                                           membrane_tracking, baseline.contrast))
        target = folder/('tracking_'+_digest(key)+'.npz')
        meta = target.with_suffix('.json')
        if force or not target.exists() or not meta.exists():
            print('Tracking apical Bcat', name, flush=True)
            image, labels = (tifffile.memmap(src[k], mode='r') for k in ('bcat', 'labels'))
            fields = tracker.track_apical(rec, image, labels, src['label_id'], params)
            metrics, status = tracker.compare_fields(rec, fields, src['target_contrast'])
            np.savez_compressed(target, **fields)
            meta.write_text(json.dumps(dict(**key, metrics=metrics, summary=status), indent=2))
        with np.load(target) as z:
            rec['tracking'] = dict(z)
        report = json.loads(meta.read_text())
        rec['quality'].update(report['summary'])
        summary.append(dict(organoid=name, **rec['quality']))
        scores.extend(dict(organoid=name, method=k, **v) for k,v in report['metrics'].items())
        crypts.extend(dict(organoid=name, **row) for row in rec['crypts'])
        manifest[name] = dict(folder=str(folder), tracking=str(target))
    (OUT/'manifest.json').write_text(json.dumps(manifest, indent=2))
    tables = [pd.DataFrame(rows) for rows in (summary, scores, crypts)]
    for table, file in zip(tables, ('summary', 'metrics', 'crypts')):
        table.to_csv(OUT/(file+'.csv'), index=False)
    return (records, *tables)


if __name__ == '__main__':
    records, summary, metrics, detections = run()
    print(summary.set_index('organoid').T.round(3))
    print(metrics.round(3))
