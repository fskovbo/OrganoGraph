"""Reproduce the tracked depth search and parameter comparisons in Bcat 11."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import numpy as np
import tifffile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from organograph.projection import boundary_quality as quality
from organograph.projection import tracked_bands as bands
from organograph.projection.contrast import equalize_surface_contrast
from organograph.projection.layer_flow import pair_flow
from organograph.projection.tracked_bands import SearchParameters
from organograph.segmentation.bcat import SurfaceGraph

EXPORTS = ROOT / 'exports'
OUT = EXPORTS / 'bcat_projection_study'
FLOW_SETTINGS = [(.5, 3.2), (.5, 2.4), (.5, 4.8), (.25, 3.2), (1., 3.2)]


def manifest(folder):
    data = json.loads((EXPORTS / folder / 'manifest.json').read_text())
    return {r['organoid']: r for r in data['records']}


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()[:16]


def sources(name):
    row = manifest('bcat_contrast_equalization')[name]
    source = row['metadata']['source_projection_metadata']
    meta = source['profile_metadata']
    files = {k: Path(meta['sources'][k]['path']) for k in ('bcat', 'labels')}
    return row, source, meta, files


def flow_path(name, layer, patch):
    _, _, meta, files = sources(name)
    identity = dict(profiles=meta['signature'], layer=layer, patch=patch, organoid=name,
                    files={k: [str(f), f.stat().st_size, f.stat().st_mtime_ns] for k, f in files.items()},
                    code={k: hashlib.sha256((ROOT/'src/organograph/projection'/k).read_bytes()).hexdigest()
                          for k in ['layer_flow.py', 'membrane_tracking.py', 'adaptive.py']})
    return OUT/'flow'/f'{name}_{digest(identity)}.npz', identity


def inputs(name):
    row, source, meta, files = sources(name)
    with np.load(source['profile_cache']) as z:
        assert json.loads(str(z['metadata_json']))['signature'] == meta['signature']
        mesh = SimpleNamespace(v=z['vertices'], f=z['faces'])
        profiles, normals, offsets = z['profiles'], z['normals_xyz'], z['offsets_um']
    config = meta['config']
    return dict(mesh=mesh, profiles=profiles, normals=normals, offsets=offsets,
                image=tifffile.memmap(files['bcat'], mode='r'), labels=tifffile.memmap(files['labels'], mode='r'),
                label_id=int(name.split('_')[-1]), spacing_zyx=config['spacing_zyx'], origin_xyz=config['origin_xyz'])


def save_cache(path, **data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.partial.npz')
    np.savez(temp, **data)
    temp.replace(path)


def prepare(task):
    name, layer, patch = task
    path, identity = flow_path(*task)
    if path.exists():
        return
    t = time.monotonic()
    fields = pair_flow(**inputs(name), layer_um=layer, patch_um=patch)
    save_cache(path, **fields, metadata_json=json.dumps(identity))
    print('Computed flow', name, layer, patch, round(time.monotonic()-t, 1), 's', flush=True)


def prepare_all(workers):
    names = list(manifest('bcat_contrast_equalization'))
    tasks = [(name, layer, patch) for layer, patch in FLOW_SETTINGS for name in names]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        list(pool.map(prepare, tasks))


def bank_path(name, layer, patch, strength):
    source, _ = flow_path(name, layer, patch)
    code = (ROOT/'src/organograph/projection/tracked_bands.py').read_text().split('def band_means')[0]
    key = digest([source.name, float(strength), code])
    return OUT/'tracks'/f'{name}_{key}.npz'


def compose(task):
    name, layer, patch, strength = task
    out = bank_path(*task)
    if out.exists():
        return
    path, _ = flow_path(name, layer, patch)
    t = time.monotonic()
    with np.load(path) as z:
        flow = dict(z)
    data = inputs(name)
    bank = bands.build_tracks(SurfaceGraph(data['mesh']), data, flow, strength)
    save_cache(out, **bank)
    print('Tracks', *task, round(time.monotonic()-t, 1), 's', flush=True)


def compose_all(workers):
    names = list(manifest('bcat_contrast_equalization'))
    tasks = [(n, .5, 3.2, s) for s in (0., 1., 3.) for n in names]
    tasks += [(n, l, p, 1.) for l, p in FLOW_SETTINGS[1:] for n in names]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        list(pool.map(compose, tasks))


def families():
    p = SearchParameters()
    cases = dict(order=replace(p, coherence=0., partial=False, adaptive_width=False),
                 coherent=replace(p, partial=False, adaptive_width=False),
                 partial=replace(p, adaptive_width=False), thickness=p)
    for attr, values in [('layer_um', [.25, 1.]), ('patch_um', [2.4, 4.8]),
                         ('coherence', [0., 3.]), ('radius_um', [4., 6., 10.]),
                         ('min_texture', [.03, .045, .08]), ('max_loss', [.025, .05])]:
        for value in values:
            cases[f'{attr}_{value:g}'] = replace(p, **{attr:value})
    cases['relaxed'] = replace(p, min_texture=.045, max_loss=.025)
    return cases


def track_key(name, p):
    return name, p.layer_um, p.patch_um, p.coherence


def score_path(name, p, width):
    key = [bank_path(*track_key(name, p)).name, p.radius_um, p.min_texture, p.max_loss,
           p.partial, width, (ROOT/'src/organograph/projection/tracked_bands.py').read_text().split('def select_bands')[0]]
    return OUT/'candidates'/f'{name}_{digest(key)}.npz'


def score_task(task):
    name, case = task
    p = families()[case]
    needed = [w for w in bands.widths(p) if not score_path(name,p,w).exists()]
    if not needed:
        return
    start = time.monotonic()
    data = inputs(name)
    surface = SurfaceGraph(data['mesh'])
    with np.load(bank_path(*track_key(name,p))) as z:
        bank = {k:z[k] for k in z.files if k != 'displacement'}
    for w in needed:
        result = bands.candidate_scores(surface, data['normals'], bank, p, w)
        save_cache(score_path(name,p,w), **result)
    print('Scores', name, case, needed, round(time.monotonic()-start,1), flush=True)


def trials():
    # Each predeclared family includes the original 3 µm smoothing value.
    grid = {}
    for case, p in families().items():
        grid[case] = case, p
        for radius in (1.5, 5.):
            grid[f'{case}_s{radius:g}'] = case, replace(p, smooth_um=radius)
    return grid


def get_candidates(name, p):
    b = {}
    for w in bands.widths(p):
        with np.load(score_path(name,p,w)) as z:
            b[w] = dict(z)
    return b


def load_references(name):
    """Existing fields and a matched control for partial recovery on old tracks."""
    old = manifest('bcat_ridge_tracking')[name]
    with np.load(old['cache']) as z, np.load(old['reference']) as ridge:
        assert json.loads(str(z['metadata_json']))['ridge_signature'] == json.loads(str(ridge['metadata_json']))['signature']
        np.testing.assert_array_equal(z['normal_mean'], ridge['ridge_mean'])
        fields = {}
        def reference(value, start, fallback, tracked, partial, width):
            return dict(mean=value, start=start, width=np.full(len(start), 2.), used_um=width,
                        tracked=tracked, partial=partial, fallback=fallback)
        zero = np.zeros(len(z['tracked']), bool)
        start, fallback = z['ridge_start'], z['ridge_fallback']
        two = np.full(len(start), 2.)
        fields['fixed'] = reference(ridge['fixed_mean'], two+1, zero, zero, zero, two)
        fields['ridge'] = reference(z['normal_mean'], start, fallback, zero, zero, two)
        fields['reference'] = reference(z['tracked_mean'], start, fallback, z['tracked'], zero, two)
        count = z['step_valid'].sum(axis=1)+1
        extra = (count >= 2) & ~z['tracked'] & ~fallback
        weight = np.cumprod(np.column_stack([np.ones(len(start)),
            .7+.3*np.nan_to_num(z['correlation'])*np.exp(-z['reverse_error_um']/.25)]), axis=1)
        weight = np.where(np.isfinite(z['tracked_layers']), weight, 0.)
        prefix = (weight*np.nan_to_num(z['tracked_layers'])).sum(axis=1)/np.maximum(weight.sum(axis=1),1.e-8)
        fields['old_prefix'] = reference(np.where(extra, prefix, z['tracked_mean']), start, fallback,
                                         z['tracked']|extra, extra, np.where(extra,count*.5,2.))
        return fields, ridge['diag_ridge_score']


def selections(name, surface, cases):
    fields, straight = load_references(name)
    fixed = fields['fixed']['mean']
    for case,p in families().items():
        if case not in cases:
            continue
        candidates = get_candidates(name, p)
        if case == 'order':
            fields['control'] = bands.select_bands(surface, candidates, fixed, p, straight)
        for key,(family,trial) in trials().items():
            if family == case:
                fields[key] = bands.select_bands(surface, candidates, fixed, trial)
    return fields


def numeric_summary(result, area, measured):
    def avg(value):
        return np.average(value[measured], weights=area[measured])
    return dict(tracked_pct=100*avg(result['tracked']), partial_pct=100*avg(result['partial']),
                fallback_pct=100*avg(result['fallback']), mean_start_um=avg(result['start']),
                mean_used_um=avg(result['used_um']), short_pct=100*avg(result['used_um'] < 2.),
                long_pct=100*avg(result['used_um'] > 2.))


def evaluate_group(name, cases, folder):
    t = time.monotonic()
    data = inputs(name)
    surface = SurfaceGraph(data['mesh'])
    fields = selections(name, surface, cases)
    print(name, 'selected', len(fields), round(time.monotonic()-t,1), flush=True)
    observed = np.isfinite(fields['fixed']['mean'])
    values = np.column_stack([r['mean'] for r in fields.values()])
    values[~observed] = np.nan
    assert np.isfinite(values[observed]).all()
    low, high = quality.local_limits(surface, values)
    print(name, 'limits', round(time.monotonic()-t,1), flush=True)
    gain = sources(name)[0]['metadata']['config']
    with np.load(sources(name)[0]['cache']) as ref:
        np.testing.assert_allclose(low[:,0], ref['local_low'], atol=1e-6)
        np.testing.assert_allclose(high[:,0], ref['local_high'], atol=1e-6)
    probes = quality.angular_probes(surface, data['normals'])
    summary = {}
    for i, (method, result) in enumerate(fields.items()):
        raw = values[:,i]
        metrics, maps = quality.measure(surface, probes, raw, low[:,i], high[:,i], .25*gain['target_contrast'])
        metrics.update(numeric_summary(result, surface.area, observed))
        summary[method] = metrics
        adjusted = equalize_surface_contrast(raw, dict(local_low=low[:,i], local_high=high[:,i]),
            **{k:gain[k] for k in ('target_contrast','strength','gain_limits')})
        out = {k:v.astype(np.float32) if v.dtype.kind=='f' else v for k,v in result.items()}
        out.update(equalized=adjusted['equalized'].astype(np.float32),
                   relative=(100*(high[:,i]-low[:,i])/np.maximum(high[:,i],1.e-8)).astype(np.float32),
                   width_map=maps['width'].astype(np.float32), junction=maps['junction'].astype(np.float32),
                   gap=maps['gap'], isolated=maps['isolated'], bridge=maps['bridge'])
        save_cache(folder/name/f'{method}.npz', **out)
    (folder/name/'metrics.json').write_text(json.dumps(summary, indent=2, allow_nan=False))
    print(name, 'measured', round(time.monotonic()-t,1), flush=True)


def evaluate(name):
    evaluate_group(name, families(), OUT/'models')


def rank_trials(table, methods):
    """Equal weights for five proxies, evaluated separately on each organoid."""
    measures = ['contrast_pct','width_um','continuity_pct','junction_pct','isolated_pct']
    data = table.copy()
    if not np.isfinite(data[measures].to_numpy()).all():
        raise ValueError('Missing quality measures')
    oriented = data[measures] * [1,-1,1,1,-1]
    data['rank_score'] = 100*oriented.groupby(data['organoid']).rank(pct=True).mean(axis=1)
    eligible = data[data.method.isin(methods)]
    score = eligible.pivot(index='method', columns='organoid', values='rank_score')
    if score.shape[1] < 2 or score.isna().any().any():
        raise ValueError('Each candidate requires measurements on every organoid')
    pooled = score.mean(axis=1).idxmax()
    choices = {name: score.drop(columns=name).mean(axis=1).idxmax() for name in score.columns}
    return data, pooled, choices


def export_paths(name, groups, data):
    """Save selected trajectory arrays separately from the interactive fields."""
    n = np.asarray(data['normals'], float)
    v = data['mesh'].v
    for key in groups:
        p = trials()['order' if key == 'control' else key][1]
        with np.load(OUT/'models'/name/f'{key}.npz') as z:
            start, tracked, width = z['start'], z['tracked'], z['used_um']
        with np.load(bank_path(*track_key(name,p))) as z:
            s = np.searchsorted(bands.STARTS,start)
            delta = z['displacement'][np.arange(len(v)),s]
            quality = z['quality'][np.arange(len(v)),s]
        layer = np.arange(delta.shape[1])
        used = tracked[:,None] & (layer < np.rint(width[:,None]/p.layer_um))
        delta[~used] = np.nan
        quality[~used] = np.nan
        centers = start[:,None]+(layer+.5)*p.layer_um
        positions = v[:,None] - centers[:,:,None]*n[:,None] + delta
        step = np.diff(positions,axis=1)
        direction = step/np.linalg.norm(step,axis=2,keepdims=True)
        assert np.array_equal(np.isfinite(direction).all(axis=2), used[:,1:])
        save_cache(OUT/'paths'/name/f'{key}.npz', centers_um=np.where(used,centers,np.nan),
                   positions_xyz_um=positions.astype(np.float32), step_valid=used[:,1:],
                   direction_inward_xyz=direction.astype(np.float32), tangent_offset_xyz_um=delta,
                   quality=quality, parameters_json=json.dumps(asdict(p)))


def summarize():
    import pandas as pd
    names = list(manifest('bcat_ridge_tracking'))
    rows = []
    for name in names:
        stats = json.loads((OUT/'models'/name/'metrics.json').read_text())
        assert len(stats) == len(trials())+5
        for key, metrics in stats.items():
            rows.append(dict(organoid=name, method=key, **metrics))
    results, pooled, cv = rank_trials(pd.DataFrame(rows), list(trials()))
    results['selected_out_of_fold'] = results.organoid.map(cv) == results.method
    results.to_csv(OUT/'metrics.csv',index=False)
    parameters = {k: asdict(p) for k,(_,p) in trials().items()}
    ranks = results.groupby('method').mean(numeric_only=True).sort_values('rank_score', ascending=False)
    ranks.join(pd.DataFrame.from_dict(parameters, orient='index')).to_csv(OUT/'leaderboard.csv')
    records = {}
    for name in names:
        selected = ['control','order','coherent','partial','thickness',pooled,cv[name]]
        path_keys = list(dict.fromkeys(selected))
        export_paths(name, path_keys, inputs(name))
        ref = manifest('bcat_ridge_tracking')[name]
        records[name] = dict(reference=ref['cache'], color_limits=ref['color_limits'],
                             paths=path_keys, held_out_choice=cv[name])
    code = [Path(__file__)] + [ROOT/'src/organograph/projection'/file for file in
            ('tracked_bands.py','layer_flow.py','membrane_tracking.py','adaptive.py',
             'boundary_quality.py','contrast.py')]
    manifest_data = dict(pooled_choice=pooled, parameters=parameters, records=records,
                         starts_um=bands.STARTS.tolist(), methods=results.method.unique().tolist(),
                         code_sha256={f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in code},
                         gain=sources(names[0])[0]['metadata']['config'])
    (OUT/'manifest.json').write_text(json.dumps(manifest_data, indent=2))
    print('Pooled', pooled, 'Leave-one-out', cv)
    print(ranks[['rank_score','contrast_pct','width_um','continuity_pct','junction_pct','isolated_pct']].head(8))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--stage', choices=['all','flow','tracks','scores','evaluate','summary'], default='all')
    args = parser.parse_args()
    names = list(manifest('bcat_contrast_equalization'))
    if args.stage in ('flow','all'):
        prepare_all(args.workers)
    if args.stage in ('tracks','all'):
        compose_all(args.workers)
    if args.stage in ('scores','all'):
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            # Finish the 2 µm partial results before reusing them in thickness selection.
            for key in families():
                list(pool.map(score_task, [(name,key) for name in names]))
    if args.stage in ('evaluate','all'):
        with ProcessPoolExecutor(max_workers=min(args.workers,3)) as pool:
            list(pool.map(evaluate, names))
    if args.stage in ('summary','all'):
        summarize()


if __name__ == '__main__':
    main()
