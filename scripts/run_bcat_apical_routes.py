"""Notebook 26. Competing nucleus trajectories on the original apical triangulation."""
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

import run_bcat_lateral as baseline
import run_bcat_apical_nuclei as original
from organograph.projection import apical_routes as routes, lateral as lat
from organograph.projection import lateral_surface as surf, membrane_sheets as sheets

OUT = baseline.ROOT/'bcat_apical_routes'
METHODS = ('previous','competition','guarded')


def _read(name):
    old = baseline.manifest('bcat_lateral/default')
    data = baseline.manifest('bcat_refinement/default')['records'][name]
    rec,vol = baseline.read(name)
    links = old['records'][name]
    folder = Path(data['trajectories'])
    inputs = dict(nuclei=Path(links['nuclei'])/'paths.npz', field=Path(links['field'])/'field.npz',
                  projection=Path(data['results']), tracks=folder/'original.npz', wall=folder/'wall.npz',
                  basal_mesh=Path(rec['source']['nuclei']), crypts=Path(rec['source']['crypts']),
                  **baseline.files(name))
    with np.load(inputs['nuclei']) as z:
        for k in ('cell_id','source_row'):
            np.testing.assert_array_equal(rec[k],z[k])
        prior = {k[10:]:z[k] for k in z.files if k.startswith('selected__')}
    with np.load(inputs['projection']) as z:
        rec['maps'] = {k:z['view_'+k+'_filtered'] for k in ('joint','baseline')}
        rec.update(sample_xyz=z['sample_xyz'], sample_faces=z['sample_faces'],
                   original_xyz=rec['sample_xyz'], original_faces=rec['sample_faces'])
        np.testing.assert_allclose(rec['sample_xyz'][:len(rec['vertices'])],rec['vertices'])
    return rec,vol,inputs,prior,lat.Parameters(**old['field'])


def _regions(rec, prior, s, sites):
    """Fixed reporting zones only. No branch label enters the optimization."""
    zone = np.zeros(len(s.v),int)
    neck = prior['neck']
    if not neck.any():
        return zone
    with np.load(rec['source']['nuclei']) as mesh, np.load(rec['source']['crypts']) as crypt:
        basal = mesh['vertices'][mesh['original_to_bcat_vertex']]
        anchor = cKDTree(basal).query(rec['nuclei_xyz'])[1]
        branch = np.argmin(crypt['d_crypts'][:,anchor],axis=0)
    distance = np.full(len(zone),np.inf)
    for k in np.unique(branch[neck]):
        ids = np.unique(sites[neck & (branch==k)])
        d = dijkstra(s.graph,indices=ids,min_only=True,limit=10.)
        closer = d < distance
        zone[closer] = k+1
        distance[closer] = d[closer]
    return zone


def _metrics(rec, s, outputs, bank, relative, other):
    """Use fixed surface regions and the same nuclei at every comparison stage."""
    nearest = cKDTree(s.v)
    prior = outputs['previous']
    orig = nearest.query(prior['xyz'])[1]
    zone = _regions(rec, prior, s, orig)
    groups = {'all':np.ones(len(s.v), bool)}
    if zone.any():
        groups['junctions'] = zone > 0
        groups.update({f'crypt {k}':zone == k for k in np.unique(zone[zone>0])})
    seeds = bank['seed'][bank['confidence'] >= .2]
    deeper = other['seed'][other['confidence'] >= .2]
    rows = []
    for key, r in outputs.items():
        ids = nearest.query(r['xyz'])[1]
        dist = dijkstra(s.graph,indices=np.unique(ids),min_only=True)
        for k, field in enumerate(('surface','deeper')):
            r[field] = routes.paths.surface_value(rec,r['xyz'],relative[:,k])
        r['region'] = zone[orig]
        r['uncovered'] = dist[seeds] > 2.5
        for region, mask in groups.items():
            use = mask[orig]
            near = mask[seeds]
            other_near = mask[deeper]
            rows.append(dict(region=region, method=key, n=int(use.sum()), moved=int(r['moved'][use].sum()),
                             close=int((r['gap_um'][use] < 1.8).sum()),
                             very_close=int((r['gap_um'][use] < 1.).sum()),
                             interiors=int(near.sum()), empty=int(r['uncovered'][near].sum()),
                             deeper_interiors=int(other_near.sum()),
                             deeper_empty=int((dist[deeper][other_near] > 2.5).sum()),
                             sparse_um2=s.area[mask & (dist > 4.)].sum(),
                             exposure=np.nanmean(r['exposure'][use]), peak=np.nanmean(r['peak'][use]),
                             bright=int((r['surface'][use] > .6).sum())))
    return rows, seeds, zone


def _compute(rec, vol, files, prior, grid, p, folder, *, surface=None):
    s = surface
    if s is None:
        s = surf.subdivide(dict(sample_xyz=rec['original_xyz'],sample_faces=rec['original_faces'],
                                normals_xyz=rec['normals_xyz']))
    np.testing.assert_array_equal(rec['sample_faces'],s.f)
    np.testing.assert_allclose(rec['sample_xyz'],s.v)
    with np.load(files['projection']) as z, np.load(files['tracks']) as t:
        values = np.column_stack((z['mean_joint'],t['joint'][:,15:21].mean(axis=1)))
        columns = t['adjusted']
    relative = routes.normalize(s,values,rec['source']['target_contrast'])
    openings = routes.interiors(s,relative[:,0],p)
    with np.load(files['field']) as z, np.load(files['wall']) as w:
        vote, support = sheets.votes(vol, z, w, grid)
        direction = lat.blend(z['direction'], vote, .65*support)
    bank = dict(openings, **routes.proposals(rec,vol,prior,s,openings,columns,direction,grid,p))
    outputs = routes.resolve(s,prior,bank,p)
    for r in outputs.values():
        original._check(rec,r)
        moved = r['moved']
        if moved.any():
            assert routes.valid_routes(rec,vol,r['path'][moved,:bank['path'].shape[1]]).all()
        np.testing.assert_array_equal(prior['xyz'][~moved],r['xyz'][~moved])
    # Additional dark centers at 3.75–5 µm use neither the candidate list
    # nor the matching cost. They share the original TIFF and tracker.
    other = routes.interiors(s,relative[:,1],p)
    stats,seeds,zone = _metrics(rec,s,outputs,bank,relative,other)
    np.savez_compressed(folder/'routes.partial.npz', cell_id=rec['cell_id'], source_row=rec['source_row'],
                        seeds=seeds, zone=zone, tested=bank['tested'], valid=len(bank['rows']),
                        **{method+'__'+k:v for method,r in outputs.items() for k,v in r.items()})
    pd.DataFrame(stats).to_csv(folder/'summary.csv',index=False)
    (folder/'routes.partial.npz').replace(folder/'routes.npz')


def run(p=routes.Parameters(), *, study='default', names=None):
    """Rebuild only when the image, prior paths, source code or parameters change."""
    records, links, summary, moves = {}, {}, [], []
    for name in (baseline.manifest('bcat_refinement/default')['records'] if names is None else names):
        rec,vol,inputs,prior,grid = _read(name)
        stamps = [(str(f),f.stat().st_size,f.stat().st_mtime_ns) for f in inputs.values()]
        tag = baseline.key([stamps,asdict(p),asdict(grid),Path(__file__).read_text()],
                           routes, routes.paths, surf, lat, sheets, routes.lateral_quality)
        folder = OUT/name/tag
        folder.mkdir(exist_ok=True,parents=True)
        if not (folder/'routes.npz').exists():
            print('Checking alternative apical paths',name,flush=True)
            _compute(rec,vol,inputs,prior,grid,p,folder)
        with np.load(folder/'routes.npz') as z:
            for k in ('cell_id','source_row'):
                np.testing.assert_array_equal(rec[k],z[k])
            result = {k:{} for k in METHODS}
            for key in z.files:
                if '__' in key:
                    method, k = key.split('__')
                    result[method][k] = z[key]
            rec.update(nucleus_paths=result, route_folder=folder, seeds=z['seeds'], zone=z['zone'],
                       tested=int(z['tested']), valid=int(z['valid']))
        records[name] = rec
        links[name] = str(folder)
        summary.append(pd.read_csv(folder/'summary.csv').assign(organoid=name))
        a,b = result['previous'],result['guarded']
        table = pd.DataFrame(dict(organoid=name,cell_id=rec['cell_id'],source_row=rec['source_row'],
                                  **{k:b[k] for k in ('region','neck','reason','moved','change_um','confidence',
                                                       'replaced','review','distance_um')}))
        for stage,r in [('before',a),('after',b)]:
            table[[stage+'_'+k for k in ('x','y','z')]] = r['xyz']
            for k in ('gap_um','exposure','peak','surface','deeper'):
                table[stage+'_'+k] = r[k]
        moves.append(table)
    tables = pd.concat(summary,ignore_index=True),pd.concat(moves,ignore_index=True)
    out = OUT/study
    out.mkdir(exist_ok=True,parents=True)
    (out/'manifest.json').write_text(json.dumps(dict(records=links,parameters=asdict(p)),indent=2))
    for k,table in zip(('summary','nuclei'),tables):
        table.to_csv(out/(k+'.csv'),index=False)
    return records,*tables


if __name__ == '__main__':
    records, summary, nuclei = run()
    print(summary.round(4).to_string(index=False))

