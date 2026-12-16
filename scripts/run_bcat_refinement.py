"""Notebook 25. Compare integration, track and geometry changes on the same apical sites."""
from dataclasses import asdict
import json
from pathlib import Path

import igl
import numpy as np
import pandas as pd
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

import run_bcat_lateral as baseline
from organograph.mesh import apical_alignment as align
from organograph.projection import apical_refinement as refine, lateral as lat
from organograph.projection import membrane_sheets as sheets
from organograph.projection import lateral_surface as surf, lateral_quality as qc

OUT = baseline.ROOT/'bcat_refinement'


def basal_vote(name, field, vol, p):
    """Recover the independent basal heading before notebook 24 blended its two votes."""
    files = baseline.files(name)
    with np.load(files['observations']) as z, np.load(files['basal']) as paths:
        obs = z['observations'][0]
        w = obs[:, 4]*np.clip((z['contrast']-.25)/.45, 0., 1.)
        seeds = lat.seeds(paths['positions_xyz_um'], w, 1)
    vote, _ = lat.transport(seeds, field['local'], vol, p, 1)
    return lat.blend(field['local'], vote, p.basal_weight*field['basal_support'])


def guidance(points, field, vol, p):
    """Compare independently transported votes at the same physical segment midpoints."""
    x = .5*(points[:, :-1]+points[:, 1:])
    def sample(data):
        return lat.sample(data, x.reshape(-1, 3), vol, p).reshape(*x.shape[:2], -1)
    weight = field['apical_support']*field['basal_support']
    basal = lat.blend(field['basal'], field['sheet'], .65*field['sheet_strength'])
    return -sample(basal), -sample(field['apical_only']), sample(weight[None])[..., 0]


def _geometry(record, mesh, vol, info):
    # Edge midpoints were never used in the fit. Compare the same reliable
    # profiles, sampling them again on the adjusted surface.
    n = len(mesh['vertices'])
    def test(r):
        return align.sheet_peaks(r['sample_xyz'][n:], r['normals_xyz'][n:], vol)
    before, a = test(record)
    after, b = test(mesh)
    ok = (a > .4) & (b > .4) & np.isfinite(info['target'])
    def error(x):
        return np.mean(abs(x[ok]-info['target'])) if ok.any() else np.nan
    return dict(held=int(ok.sum()), target_um=info['target'], before_um=error(before),
                after_um=error(after), shift_p90_um=np.percentile(abs(info['shift']), 90),
                max_um=max(abs(info['shift'])), min_area_ratio=info['min_area_ratio'],
                min_basal_gap_um=info['min_clearance'], scale=info['scale'])


def _walls(field, vol, p, grid):
    tracks = sheets.fit(vol, field, p)
    hidden = sheets.fit(vol, field, p, hide_middle=True)
    field['sheet'], field['sheet_strength'] = sheets.votes(vol, field, tracks, grid)
    mask = tracks['accepted'] & hidden['accepted']
    def middle(x):
        return np.log1p(refine._resample(vol, x[mask, 16:17]))
    base = middle(tracks['initial'])
    def change(x):
        return 100*np.expm1(np.mean(middle(x)-base)) if base.size else np.nan
    report = dict(candidates=len(mask), compared=int(mask.sum()), used=int(tracks['accepted'].sum()),
                  middle_pct=change(tracks['fitted']), hidden_pct=change(hidden['fitted']))
    return tracks, report


def _compute(name, rec, volume, links, folder, p, grid):
    with np.load(Path(links['field'])/'field.npz') as z:
        field = {k:z[k] for k in z.files if k.startswith('cycle_') or k in
                 ('direction', 'apical_only', 'local', 'basal_support', 'apical_support')}
    field['basal'] = basal_vote(name, field, volume, grid)
    tracks, wall = _walls(field, volume, p, grid)
    np.savez(folder/'wall.npz', **tracks)
    basal = baseline.repaired.basal_meshes({name:rec})[name]
    mesh, info = align.align(rec, volume, basal)
    geometry = _geometry(rec, mesh, volume, info)
    igl.write_triangle_mesh(str(folder/'apical.ply'), mesh['vertices'], mesh['faces'])
    with np.load(Path(links['surface'])/'surface.npz') as z:
        start, width = z['start'], z['width']
        extra = dict(old_start=start, old_width=width, old_measured=z['measured'],
                     old_mean=z['mean_coherent'], old_filtered=z['mean_filtered'])
    for tag, record in [('original', rec), ('aligned', mesh)]:
        surface = surf.subdivide(record)
        raw, pts = surf.columns(surface, volume, field['direction'], grid)
        fixed = surf.integrate(raw, start, width, np.nan)[0]
        if tag == 'original':
            np.testing.assert_allclose(fixed[extra['old_measured']],
                                       extra['old_mean'][extra['old_measured']], rtol=2.e-6)
        g = guidance(pts, field, volume, grid)
        joint, adjusted = refine.joint_tracks(surface, volume, raw, pts, fixed, p, guidance=g)
        np.savez(folder/(tag+'.npz'), sample_xyz=surface.v, sample_faces=surface.f,
                 normals_xyz=surface.n, raw=raw, points=pts, joint=joint, adjusted=adjusted)
    np.savez(folder/'compare.npz', **extra, **info, vertices=mesh['vertices'])
    (folder/'checks.json').write_text(json.dumps(dict(geometry=geometry, wall=wall), indent=2, default=float))


def _inputs(name, links):
    rec, vol = baseline.read(name)
    rec['folder'] = Path(rec['source']['labels']).parent
    rec['provenance'] = baseline.repaired._provenance(rec)
    with np.load(Path(links['nuclei'])/'paths.npz') as z:
        for key in ('cell_id', 'source_row'):
            np.testing.assert_array_equal(rec[key], z[key])
        rec['selected'] = {k:z['selected__'+k] for k in ('xyz','face','distance_um','neck')}
        rec['prior'] = {k:z['previous__'+k] for k in ('xyz','neck')}
    return rec, vol


def prepare(name, manifest, p):
    """Hash the input artifacts, TIFF metadata, model and numerical dependencies."""
    links = manifest['records'][name]
    rec, vol = _inputs(name, links)
    grid = lat.Parameters(**manifest['field'])
    files = list(baseline.files(name).values()) + [rec['folder']/'repair.npz',
            Path(rec['source']['nuclei']), Path(links['surface'])/'surface.npz',
            Path(links['nuclei'])/'paths.npz', Path(links['field'])/'field.npz']
    stamps = [(str(f),f.stat().st_size,f.stat().st_mtime_ns) for f in files]
    code = Path(__file__).read_text().split('def prepare(')[0]
    tag = baseline.key([stamps, asdict(grid), asdict(p), code], baseline, lat, surf, refine, sheets, align)
    folder = OUT/name/tag
    folder.mkdir(parents=True, exist_ok=True)
    if not (folder/'checks.json').exists():
        print('Fitting membrane trajectories and mesh', name, flush=True)
        _compute(name, rec, vol, links, folder, p, grid)
    return rec, folder


# Each row switches mesh, joint fitting and adaptive integration independently.
STAGES = {'baseline': (0,0,0), 'adaptive': (0,0,1), 'joint': (0,1,0), 'mesh': (1,0,0),
          'joint_adaptive': (0,1,1), 'mesh_adaptive': (1,0,1), 'mesh_joint': (1,1,0),
          'combined': (1,1,1)}


def _regions(s, prior):
    regions = dict(all=np.ones(len(s.v), bool))
    if prior['neck'].any() and not prior['neck'].all():
        ids = cKDTree(s.v).query(prior['xyz'])[1]
        def dist(mask):
            return dijkstra(s.graph, indices=np.unique(ids[mask]), min_only=True, limit=5.)
        regions['neck'] = dist(prior['neck']) < dist(~prior['neck'])
    return regions


def _metrics(s, fields, regions, target):
    """Fixed topology, probes, weights and common support for all comparisons."""
    matrix = np.column_stack(list(fields.values()))
    low, high = qc.limits(s, matrix)
    common = np.isfinite(matrix+low+high).all(axis=1)
    bank = qc.probes(s)
    rows, views = [], {}
    for j, (key, x) in enumerate(fields.items()):
        valid = np.where(common, x, np.nan)
        _, local = qc.quality.measure(s, bank, valid, low[:, j], high[:, j], target*.25)
        views['view_'+key] = qc.equalize_surface_contrast(
            x, dict(local_low=low[:, j], local_high=high[:, j]), target_contrast=target
        )['equalized'].astype(np.float32)
        z = (valid-low[:, j])/np.maximum(high[:, j]-low[:, j], target*.25)
        for group, mask in regions.items():
            def average(value, use):
                ok = use & mask
                return float(np.average(value[ok], weights=s.area[ok])) if ok.any() else np.nan
            rows.append(dict(region=group, stage=key.removesuffix('_filtered'),
                             filtered=key.endswith('_filtered'),
                             coverage_pct=100*average(np.isfinite(x), mask),
                             common_pct=100*average(common, mask),
                             contrast_pct=100*average((high[:, j]-low[:, j])/high[:, j].clip(1.e-6), common),
                             width_um=average(local['width'], np.isfinite(local['width'])),
                             continuity_pct=100*(1.-average(local['gap'], local['bridge'])),
                             junction_pct=100*average(local['junction'], np.isfinite(local['junction'])),
                             isolated_pct=100*average(local['isolated'], z >= .55)))
    return rows, views


def _agreement(s, layers, regions):
    good = np.isfinite(np.column_stack(list(layers.values()))).all(axis=1)
    rows = []
    for group, mask in regions.items():
        a, b = s.edges[(good & mask)[s.edges].all(axis=1)].T
        for key, x in layers.items():
            r = np.corrcoef((np.log1p(x[a])-np.log1p(x[b])).T)
            rows.append(dict(region=group, stage=key, edges=len(a), corr_1_3=r[0,1],
                             corr_3_5=r[1,2], corr_1_5=r[0,2]))
    return rows


def _project(rec, folder, p):
    s = surf.subdivide(rec)
    regions = _regions(s, rec['prior'])
    with np.load(folder/'compare.npz') as z:
        old = dict(z)
    fields, results, layers, bands = {}, {}, {}, []
    for moved, tag in enumerate(('original','aligned')):
        with np.load(folder/(tag+'.npz')) as file:
            data = dict(file)
        mesh = s
        if moved:
            mesh = surf.subdivide(dict(sample_xyz=data['sample_xyz'][:len(rec['sample_xyz'])],
                                       sample_faces=rec['sample_faces'],
                                       normals_xyz=data['normals_xyz'][:len(rec['sample_xyz'])]))
            np.testing.assert_allclose(mesh.v, data['sample_xyz'])
            results['aligned_xyz'] = mesh.v
        for stage, (adjust, joint, adaptive) in STAGES.items():
            if moved != adjust:
                continue
            raw = data['joint' if joint else 'raw']
            xyz = data['adjusted' if joint else 'points']
            start, width = old['old_start'], old['old_width']
            reference, good = surf.integrate(raw, start, width, np.nan)
            if adaptive:
                band = refine.adaptive_band(mesh, raw, xyz, reference, p)
                mean, start, width, good = (band[k] for k in ('mean','start','width','measured'))
                score = band['persistence']
                results['persistence_'+stage] = score[:, 2:6].mean(axis=1)
            else:
                mean = reference
                layers[stage] = raw[:, [4,12,20]]
            if stage == 'baseline':
                # Include the exact notebook 24 controls in the viewer.
                mean, filtered = old['old_mean'], old['old_filtered']
            else:
                filtered = surf.filter_along(mesh, mean, iterations=4)[0]
            fields[stage], fields[stage+'_filtered'] = mean, filtered
            results['start_'+stage] = np.where(good, start, np.nan)
            results['width_'+stage] = np.where(good, width, np.nan)
            if adaptive or stage == 'baseline':
                bands.append(dict(stage=stage, measured=int(good.sum()), start_um=np.median(start[good]),
                                  p10_um=np.percentile(width[good],10), median_um=np.median(width[good]),
                                  p90_um=np.percentile(width[good],90), short_pct=100*np.mean(width[good] < 2),
                                  two_pct=100*np.mean(width[good] == 2), long_pct=100*np.mean(width[good] > 2)))
    metrics, views = _metrics(s, fields, regions, rec['source']['target_contrast'])
    report = dict(metrics=metrics, bands=bands, agreement=_agreement(s, layers, regions))
    results.update(sample_xyz=s.v, sample_faces=s.f, vertices=old['vertices'], **views)
    # Both subdivisions consist of exact edge midpoints.
    first = surf.subdivide(dict(sample_xyz=rec['vertices'], sample_faces=rec['faces'],
                                normals_xyz=rec['normals_xyz'][:len(rec['vertices'])]))
    np.testing.assert_allclose(first.v, rec['sample_xyz'])
    for k in ('shift','trust'):
        results[k] = surf.lift(s, surf.lift(first, old[k]))
    results.update({'mean_'+k:x.astype(np.float32) for k,x in fields.items()})
    return results, report


def run(p=refine.Parameters(), *, study='default', names=None):
    """Read notebook 24 and cache all eight combinations in a separate directory."""
    manifest = baseline.manifest('bcat_lateral/default')
    records, paths = {}, {}
    tables = {k:[] for k in ('metrics','bands','geometry','agreement','wall')}
    for name in (manifest['records'] if names is None else names):
        rec, folder = prepare(name, manifest, p)
        tag = baseline.key([folder.name, Path(__file__).read_text()], qc, qc.quality, qc.adaptive)
        target = folder/tag
        target.mkdir(exist_ok=True)
        cache = target/'results.npz'
        if not cache.exists():
            print('Comparing eight projections', name, flush=True)
            data, report = _project(rec, folder, p)
            np.savez(target/'partial.npz', **data)
            (target/'metrics.json').write_text(json.dumps(report, indent=2, default=float))
            (target/'partial.npz').replace(cache)
        report = json.loads((target/'metrics.json').read_text())
        report.update(json.loads((folder/'checks.json').read_text()))
        for key, rows in tables.items():
            values = report[key]
            rows.extend(dict(organoid=name, **row) for row in (values if isinstance(values,list) else [values]))
        with np.load(cache) as z:
            dense = dict(z)
        records[name] = dict(rec, dense=dense, refinement=folder)
        paths[name] = dict(trajectories=str(folder), results=str(cache))
    output = OUT/study
    output.mkdir(exist_ok=True, parents=True)
    (output/'manifest.json').write_text(json.dumps(dict(records=paths, parameters=asdict(p)),indent=2))
    tables = {k:pd.DataFrame(rows) for k, rows in tables.items()}
    for key, table in tables.items():
        table.to_csv(output/(key+'.csv'), index=False)
    return records, tables


if __name__ == '__main__':
    records, tables = run()
    for name, table in tables.items():
        print(name, table.round(3).to_string(index=False), sep='\n')

