"""Bcat 23. Compare apical nucleus paths on the repaired lumen from notebook 22."""
from dataclasses import asdict
import json
from pathlib import Path
from types import SimpleNamespace

import igl
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
import tifffile

import run_bcat_apical_repair as repair
from organograph.projection import apical_nuclei as tracker, binarize, membrane_tracking, nucleus_paths

OUT = repair.OUT.parent/'bcat_apical_nuclei'
METHODS = ('closest', 'geometry', 'flow', 'independent', 'tracked')


def _neck(rec):
    """Fixed group defined only by the basal crypt coordinates and measured nuclei."""
    src = rec['source']
    with np.load(src['nuclei']) as mesh, np.load(src['crypts']) as crypt:
        xyz = mesh['vertices'][mesh['original_to_bcat_vertex']]
        anchor = cKDTree(xyz).query(rec['nuclei_xyz'])[1]
        distance = np.min(crypt['d_crypts'][:, anchor], axis=0, initial=np.inf)
    return (distance >= .75) & (distance <= 1.25)


def _track(rec, p):
    src = rec['source']
    volume = dict(image=tifffile.memmap(src['bcat'], mode='r'),
                  labels=tifffile.memmap(src['labels'], mode='r'), label_id=src['label_id'],
                  spacing_zyx=rec['spacing_zyx'], origin_xyz=rec['origin_xyz'])
    if volume['image'].shape != volume['labels'].shape:
        raise ValueError('Bcat and the repaired mask must share a voxel grid')
    guide = tracker.tissue_direction(volume['labels'], volume['label_id'], volume['spacing_zyx'], p)
    mesh = SimpleNamespace(v=rec['sample_xyz'], f=rec['sample_faces'])
    val = rec['tracking']['mean']
    stats = binarize.local_surface_statistics(mesh, val)
    relative = (val-stats['local_low'])/np.maximum(stats['local_high']-stats['local_low'],
                                                   .25*src['target_contrast'])
    n = len(rec['cell_id'])
    closest = dict(xyz=rec['projected_xyz'], face=rec['face'], reason=np.full(n, 'closest'),
                   path=np.stack((rec['nuclei_xyz'], rec['projected_xyz']), axis=1), steps=np.ones(n, int))
    geometry = tracker.trace(rec, volume, guide, p, membranes=False)
    flow = tracker.trace(rec, volume, guide, p)
    independent, tracked = tracker.refine(rec, volume, flow, relative, p)
    results = dict(closest=closest, geometry=geometry, flow=flow, independent=independent, tracked=tracked)
    neck = _neck(rec)
    for method, result in results.items():
        xyz = result['xyz']
        length = np.nansum(np.linalg.norm(np.diff(result['path'], axis=1), axis=2), axis=1)
        support = tracker.surface_value(rec, xyz, relative)
        gap = cKDTree(xyz).query(xyz, k=2)[0][:, 1]
        wall, peak, _ = tracker.wall_exposure(volume, result['path']).T
        provenance = rec['provenance'][cKDTree(mesh.v).query(xyz)[1]]
        shift = np.linalg.norm(xyz-closest['xyz'], axis=1)
        flags = ((gap < 1.) | (provenance == 3) | ~np.isfinite(support)
                 | (length > 30.) | rec['inside_lumen'] | (shift > 8.))
        if method != 'closest':
            flags |= result['reason'] != 'hit'
        if method in ('flow', 'independent', 'tracked'):
            flags |= result['flow_support'] < .35
        flags |= result.get('ambiguous', False) | result.get('tie_changed', False)
        result.update(neck=neck, shift_um=shift, length_um=length, gap_um=gap, review=flags,
                      distance_um=np.linalg.norm(xyz-rec['nuclei_xyz'], axis=1),
                      provenance=provenance, surface_bcat=support, exposure=wall, peak=peak)
    return results


def _check(rec, result):
    ids = np.arange(len(rec['cell_id']))
    np.testing.assert_allclose(result['path'][:, 0], rec['nuclei_xyz'])
    np.testing.assert_allclose(result['path'][ids, result['steps']], result['xyz'])
    assert np.isfinite(result['path'][:, :, 0]).sum() == np.sum(result['steps']+1)
    assert np.all(result['face'] >= 0)
    a, b, c = (rec['vertices'][i] for i in rec['faces'][result['face']].T)
    bary = igl.barycentric_coordinates(result['xyz'], a, b, c)
    assert np.min(bary) >= -1.e-5
    np.testing.assert_allclose(np.einsum('ij,ijk->ik', bary, np.stack((a,b,c), axis=1)),
                               result['xyz'], atol=1.e-5)


def _tables(name, rec, results):
    detail, summary = [], []
    for method, result in results.items():
        _check(rec, result)
        fields = {k: v for k, v in result.items() if v.ndim == 1}
        table = pd.DataFrame(dict(organoid=name, method=method, cell_id=rec['cell_id'],
                                  source_row=rec['source_row'], inside_lumen=rec['inside_lumen'], **fields))
        table[['x_um', 'y_um', 'z_um']] = result['xyz']
        detail.append(table)
        for region, t in [('all', table), ('neck', table[table.neck])]:
            if len(t):
                summary.append(dict(organoid=name, region=region, method=method, n=len(t),
                                    close_1um=(t.gap_um < 1.).sum(), close_2um=(t.gap_um < 2.).sum(),
                                    bright=(t.surface_bcat > .6).sum(), measured=t.surface_bcat.count(),
                                    mean_exposure=t.exposure.mean(), exposure_n=t.exposure.count(),
                                    shift_p50=t.shift_um.median(), shift_p90=t.shift_um.quantile(.9),
                                    for_review=t.review.sum()))
    return pd.concat(detail, ignore_index=True), summary


def run(params=tracker.Parameters(), *, force=False):
    """Use cached geometry, raw intensity stacks and original nucleus rows."""
    records, *_ = repair.run()
    source = json.loads((repair.OUT/'manifest.json').read_text())
    manifest, summary, tables = {}, [], []
    for name, rec in records.items():
        key = dict(source=source[name], parameters=asdict(params),
                   builder=repair._digest(Path(__file__).read_text()),
                   code=repair._code(tracker, membrane_tracking, nucleus_paths, binarize, repair))
        folder = OUT/name/repair._digest(key)
        folder.mkdir(parents=True, exist_ok=True)
        cache = folder/'paths.npz'
        if force or not cache.exists():
            print('Following membranes', name, flush=True)
            results = _track(rec, params)
            arrays = {f'{m}_{k}': v for m, r in results.items() for k, v in r.items()}
            np.savez_compressed(cache, **arrays, cell_id=rec['cell_id'], source_row=rec['source_row'])
        else:
            with np.load(cache) as z:
                np.testing.assert_array_equal(z['cell_id'], rec['cell_id'])
                np.testing.assert_array_equal(z['source_row'], rec['source_row'])
                results = {m: {k[len(m)+1:]: z[k] for k in z.files if k.startswith(m+'_')} for m in METHODS}
        rec['nucleus_paths'] = results
        rec['path_folder'] = folder
        table, rows = _tables(name, rec, results)
        table.to_csv(folder/'nuclei.csv', index=False)
        tables.append(table)
        summary.extend(rows)
        manifest[name] = dict(folder=str(folder), **key)
    (OUT/'manifest.json').write_text(json.dumps(manifest, indent=2))
    report = pd.DataFrame(summary)
    report.to_csv(OUT/'comparison.csv', index=False)
    return records, report, pd.concat(tables, ignore_index=True)


if __name__ == '__main__':
    print(run()[1].round(3).to_string(index=False))
