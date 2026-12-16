"""Notebook 24. Basal and apical Bcat in a shared physical coordinate frame."""
from dataclasses import asdict
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import tifffile

import run_bcat_apical_repair as repaired
from organograph.projection import lateral, apical_nuclei

ROOT = repaired.OUT.parent
OUT = ROOT/'bcat_lateral'


def manifest(folder):
    return json.loads((ROOT/folder/'manifest.json').read_text())


def files(name):
    old = manifest('bcat_apical_nuclei')[name]
    source = old['source']
    folder = Path(source['folder'])
    inputs = json.loads((folder/'result.json').read_text())['source']
    study = manifest('bcat_projection_study')
    motion = manifest('bcat_nucleus_motion')['records'][name]
    if motion['model'] != study['pooled_choice']:
        raise ValueError('Selected basal paths differ from the motion study')
    return dict(apical=folder/'projection.npz', tracking=Path(source['tracking']),
                paths=Path(old['folder'])/'paths.npz', labels=folder/'corrected_tissue.tif',
                bcat=Path(inputs['bcat']), observations=Path(motion['observations']),
                basal=ROOT/'bcat_projection_study'/'paths'/name/(motion['model']+'.npz'))


def read(name):
    f = files(name)
    with np.load(f['apical']) as z, np.load(f['tracking']) as t:
        rec = dict(z, tracking=dict(t))
    rec['source'] = json.loads((f['apical'].parent/'result.json').read_text())['source']
    rec['source']['labels'] = str(f['labels'])
    with np.load(f['paths']) as z:
        np.testing.assert_array_equal(rec['cell_id'], z['cell_id'])
        np.testing.assert_array_equal(rec['source_row'], z['source_row'])
        rec['nucleus_paths'] = {m: {k[len(m)+1:]: z[k] for k in z.files if k.startswith(m+'_')}
                                for m in ['closest', 'geometry', 'tracked', 'independent', 'flow']}
    volume = dict(image=tifffile.memmap(f['bcat'], mode='r'), labels=tifffile.memmap(f['labels'], mode='r'),
                  label_id=rec['source']['label_id'], origin_xyz=rec['origin_xyz'], spacing_zyx=rec['spacing_zyx'])
    return rec, volume


def compute_field(name, rec, volume, p):
    f = files(name)
    with np.load(f['observations']) as z, np.load(f['basal']) as paths:
        obs = z['observations'][0]
        w = obs[:, 4]*np.clip((z['contrast']-.25)/.45, 0., 1.)
        basal = lateral.seeds(paths['positions_xyz_um'], w, 1)
    t = rec['tracking']
    w = np.clip(t['confidence'], 0., 1.)*np.clip(t['tracked_equalized']/rec['source']['target_contrast']-.4, 0., 1.)
    apical = lateral.seeds(t['trajectory_xyz'], w, -1)
    anchors = rec['sample_xyz']+rec['normals_xyz']*(t['start']+.25)[:, None]
    local, strength, guide = lateral.local_field(volume, p)
    bidirectional = lateral.combine(volume, local, basal, apical, anchors, p, record=rec)
    return dict(local=local, strength=strength, guide=guide, **bidirectional)


def key(values, *modules):
    return repaired._digest([values, *repaired._code(*modules)])


def field(name, rec, volume, p=lateral.Parameters()):
    deps = {k: (str(f), f.stat().st_size, f.stat().st_mtime_ns) for k, f in files(name).items()}
    prefix = Path(__file__).read_text().split('def field(')[0]
    tag = key([deps, asdict(p), prefix], lateral, apical_nuclei)
    folder = OUT/name/tag
    folder.mkdir(exist_ok=True, parents=True)
    file = folder/'field.npz'
    if not file.exists():
        print('Tracing from both surfaces', name, flush=True)
        data = compute_field(name, rec, volume, p)
        np.savez(folder/'field.partial.npz', **data)
        (folder/'field.partial.npz').replace(file)
        (folder/'inputs.json').write_text(json.dumps(dict(files=deps, field=asdict(p)), indent=2))
    with np.load(file) as z:
        return folder, dict(z)


def projection(folder, rec, volume, directions, p):
    from organograph.projection import lateral_surface as surf, lateral_quality as qc
    tag = key([folder.name, projection.__name__], surf, qc, qc.quality, qc.adaptive)
    target = folder/tag
    target.mkdir(exist_ok=True)
    file = target/'surface.npz'
    if not file.exists():
        print('Sampling apical fluorescence', tag, flush=True)
        surface, fields, extra = surf.project(rec, volume, directions, p)
        metrics, display, relative = qc.evaluate(surface, fields, rec['source']['target_contrast'])
        np.savez_compressed(target/'surface.partial.npz', **extra,
                            **{f'mean_{k}':v.astype(np.float32) for k,v in fields.items()},
                            **{f'view_{k}':v for k,v in display.items()},
                            relative=relative['coherent'], previous_relative=relative['reference'])
        (target/'metrics.json').write_text(json.dumps(metrics, indent=2))
        (target/'surface.partial.npz').replace(file)
    with np.load(file) as z:
        return target, dict(z), json.loads((target/'metrics.json').read_text())



def nuclei(target, rec, volume, directions, dense, p, grid_um):
    from organograph.projection import lateral_nuclei as nu
    folder = target/key(asdict(p), nu)
    folder.mkdir(exist_ok=True)
    file = folder/'paths.npz'
    if not file.exists():
        print('Comparing nucleus routes', target.name, flush=True)
        rec['folder'] = Path(rec['source']['labels']).parent
        rec['provenance'] = repaired._provenance(rec)
        new = nu.candidates(rec, volume, directions, dense, p, grid_um)
        results = nu.compare(rec, volume, dense, new, p)
        arrays = {f'{method}__{k}':v for method,r in results.items() for k,v in r.items()}
        np.savez_compressed(folder/'paths.partial.npz', **arrays,
                            source_row=rec['source_row'], cell_id=rec['cell_id'])
        (folder/'paths.partial.npz').replace(file)
    results = {}
    with np.load(file) as z:
        np.testing.assert_array_equal(z['cell_id'], rec['cell_id'])
        np.testing.assert_array_equal(z['source_row'], rec['source_row'])
        for key_name in z.files:
            if '__' in key_name:
                method, k = key_name.split('__')
                results.setdefault(method, {})[k] = z[key_name]
    return folder, results



def _numbers(name, rec, results):
    from run_bcat_apical_nuclei import _check
    rows, summary = [], []
    for method, result in results.items():
        _check(rec, result)
        fields = {k:v for k,v in result.items() if v.ndim == 1}
        table = pd.DataFrame(dict(organoid=name, method=method, cell_id=rec['cell_id'],
                                  source_row=rec['source_row'], **fields))
        table[['x_um','y_um','z_um']] = result['xyz']
        rows.append(table)
        for group, t in [('all', table), ('neck', table[table.neck])]:
            if len(t):
                summary.append(dict(organoid=name, region=group, method=method, n=len(t),
                                    close_1um=(t.gap_um < 1.).sum(), close_2um=(t.gap_um < 2.).sum(),
                                    bright=(t.surface_bcat > .6).sum(), measured=t.surface_bcat.count(),
                                    bright_previous=(t.previous_bcat > .6).sum(),
                                    mean_peak=t.peak.mean(), mean_exposure=t.exposure.mean(),
                                    moved_1um=(t.change_um >= 1.).sum(), review=t.review.sum()))
    return pd.concat(rows, ignore_index=True), summary


def run(*, params=None, nucleus_params=None, study='default', names=None):
    """Reuse the notebook 11/12 and 22/23 artifacts. Source assays are read only."""
    from organograph.projection import lateral_nuclei as nu
    p = lateral.Parameters() if params is None else params
    np_ = nu.Parameters() if nucleus_params is None else nucleus_params
    records, paths, summaries, metrics, cycles = {}, {}, [], [], []
    for name in (manifest('bcat_apical_nuclei') if names is None else names):
        rec, volume = read(name)
        field_dir, directions = field(name, rec, volume, p)
        surface_dir, dense, report = projection(field_dir, rec, volume, directions, p)
        target, results = nuclei(surface_dir, rec, volume, directions, dense, np_, p.grid_um)
        table, stats = _numbers(name, rec, results)
        table.to_csv(target/'nuclei.csv', index=False)
        summaries.extend(stats)
        metrics.extend(dict(organoid=name, method=k, **values) for k, values in report.items())
        error = directions['cycle_error_um']
        short = directions['roundtrip_um']
        cycles.append(dict(organoid=name, seeds=len(error), completed=np.isfinite(error).sum(),
                           short_checked=np.isfinite(short).sum(), short_p50_um=np.nanmedian(short),
                           wall_p50_um=np.nanmedian(error), wall_p90_um=np.nanpercentile(error,90),
                           measured_pct=100*dense['measured'].mean(), mean_start_um=dense['start'].mean(),
                           mean_width_um=dense['width'].mean()))
        paths[name] = dict(field=str(field_dir), surface=str(surface_dir), nuclei=str(target))
        rec.update(folder=Path(rec['source']['labels']).parent, sample_xyz=dense['sample_xyz'],
                   sample_faces=dense['sample_faces'], normals_xyz=dense['normals_xyz'],
                   dense=dense, nucleus_paths=results, path_folder=target,
                   cycles={k[6:]:v for k,v in directions.items() if k.startswith('cycle_')})
        rec['provenance'] = repaired._provenance(rec)
        records[name] = rec
        del directions, volume
    tables = [pd.DataFrame(rows) for rows in (metrics, summaries, cycles)]
    out = OUT/study
    out.mkdir(exist_ok=True, parents=True)
    (out/'manifest.json').write_text(json.dumps(dict(records=paths, field=asdict(p),
                                           nuclei=asdict(np_)), indent=2))
    for table, file in zip(tables, ('surface', 'nuclei', 'cycles')):
        table.to_csv(out/(file+'.csv'), index=False)
    return (records, *tables)


if __name__ == '__main__':
    records, metrics, nuclei_report, cycles = run()
    print(cycles.round(3).to_string(index=False))
    print(metrics.round(3).to_string(index=False))
    print(nuclei_report.round(4).to_string(index=False))

