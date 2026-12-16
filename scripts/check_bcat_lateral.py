"""Controlled curved cell walls for notebook 24. Uses no experimental data."""
import json
import numpy as np
import pandas as pd

from pathlib import Path
import sys
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from organograph.projection import lateral, apical_nuclei as tr, lateral_nuclei as nu
from organograph.projection.apical import project_nuclei


def example(slope, bend, dropout=False):
    """Known lateral deformation. Only short tracks at the two ends are supplied."""
    size = 56
    z, y, x = np.indices((64, 112, 112), dtype=np.float32)*.5
    volume = dict(spacing_zyx=np.full(3, .5), origin_xyz=np.zeros(3), label_id=1)
    body = (z >= 1) & (z <= 29) & (x > 1) & (x < size-1) & (y > 1) & (y < size-1)
    lumen = (z > 3) & (z < 8) & (x >= 4) & (x <= 52) & (y >= 4) & (y <= 52)
    volume['labels'] = (body & ~lumen).astype(np.uint8)

    def displacement(t):
        return slope*(t-8) + bend*np.sin((t-8)*np.pi/12.)
    def ridge(u):
        return np.exp(-.5*((u % 5.5-2.75)/.48)**2)
    wall = np.maximum(ridge(x-28-displacement(z)), ridge(y-28))
    if dropout:
        wall[(z > 14) & (z < 19)] *= .04
    noise = np.random.default_rng(42).normal(0, 65, wall.shape)
    volume['image'] = np.maximum(0, 950+3100*wall+noise).astype(np.uint16)
    volume['image'][lumen] = 45000
    v = np.array([[4,4,3],[52,4,3],[52,52,3],[4,52,3],[4,4,8],[52,4,8],[52,52,8],[4,52,8]],float)
    f = np.array([[0,2,1],[0,3,2],[4,5,6],[4,6,7],[0,1,5],[0,5,4],
                  [1,2,6],[1,6,5],[2,3,7],[2,7,6],[3,0,4],[3,4,7]])
    xy = np.stack(np.meshgrid(np.arange(-1,2),np.arange(-1,2)),axis=-1).reshape(-1,2)*5.5+28
    true = np.column_stack((xy, np.full(len(xy), 8.)))
    nuclei = true+[displacement(23.), 0., 15.]
    rec = dict(vertices=v, faces=f, sample_xyz=v, sample_faces=f, nuclei_xyz=nuclei,
               **project_nuclei(SimpleNamespace(v=v, f=f), nuclei))
    # Known observations cover only 1.5 µm at either side of the tissue.
    u, w = np.meshgrid(np.arange(14.25,43.,5.5), np.arange(11.,45.,1.))
    ab = np.column_stack((np.r_[u.ravel(),w.ravel()],np.r_[w.ravel(),u.ravel()]))
    def tracks(depths, sign):
        paths = np.stack([np.column_stack((ab[:,0]+displacement(t), ab[:,1], np.full(len(ab), t)))
                          for t in depths], axis=1)
        return lateral.seeds(paths, np.ones(len(ab)), sign)
    basal = tracks([26.,25.5,25.,24.5], 1)
    apical = tracks([9.,9.5,10.,10.5], -1)
    return rec, volume, basal, apical, true, displacement


def benchmark():
    rows = []
    for case, args in [('vertical',(0.,0.)), ('tilt',(.4,0.)), ('bend',(-.3,1.9)),
                       ('dim gap',(.4,1.3,True))]:
        record, vol, b, a, truth, dx = example(*args)
        p = lateral.Parameters()
        local, _, guide = lateral.local_field(vol,p)
        fields = lateral.combine(vol,local,b,a,a[0],p,record=record)
        g = guide/np.linalg.norm(guide, axis=0).clip(1.e-9)
        for tag, field in [('geometry',g), ('tensor',local), ('apical',fields['apical_only']),
                           ('both',fields['direction'])]:
            # Follow known wall sites from the apical side through 12 µm.
            x = a[0].copy()
            errors = []
            center = (abs(x[:, 0]-28)<9) & (abs(x[:, 1]-28)<9)
            for _ in range(24):
                x -= .5*lateral.unit(lateral.sample(field,x,vol,p))
                expected = a[0][:, 0]+dx(x[:, 2])-dx(a[0][:, 2])
                errors.append(np.hypot(x[:, 0]-expected, x[:, 1]-a[0][:, 1])[center])
            r = tr.trace(record,vol,field,tr.Parameters(),membranes=False)
            assert np.all(r['reason']=='hit')
            endpoint = np.linalg.norm(r['xyz']-truth,axis=1)
            rows.append(dict(case=case, direction=tag, wall_rmse_um=np.sqrt(np.mean(np.square(errors))),
                             nucleus_median_um=np.median(endpoint)))
        options = []
        for tag, field in [('previous',g), ('guided',lateral.blend(g,fields['direction'],.65))]:
            params = tr.Parameters()
            r = tr.trace(record,vol,field,params)
            independent, result = tr.refine(record,vol,r,np.zeros(len(record['vertices'])),params)
            options.extend([result] if not options else [result, independent])
            assert np.all(result['reason']=='hit')
            rows.append(dict(case=case, direction=tag, wall_rmse_um=np.nan,
                             nucleus_median_um=np.median(np.linalg.norm(result['xyz']-truth,axis=1))))
        for result in options:
            wall = tr.wall_exposure(vol,result['path'])
            result.update(exposure=wall[:,0], peak=wall[:,1], integral=wall[:,2],
                          surface_bcat=np.zeros(len(truth)), cycle_um=np.zeros(len(truth)),
                          change_um=np.linalg.norm(result['xyz']-options[0]['xyz'],axis=1))
        choice = nu.choose(options[0],options[1:],nu.Parameters())
        xyz = np.stack([r['xyz'] for r in options])[choice,np.arange(len(choice))]
        rows.append(dict(case=case, direction='selected', wall_rmse_um=np.nan,
                         nucleus_median_um=np.median(np.linalg.norm(xyz-truth,axis=1))))
    return pd.DataFrame(rows)


def diagnostics(records, *, study='default', refresh=False):
    """Check cross-depth membrane alignment and signal structure near the necks."""
    import run_bcat_lateral as run
    from scipy.sparse.csgraph import dijkstra
    from scipy.spatial import cKDTree
    from organograph.projection import lateral_surface as surf, lateral_quality as qc

    out = run.OUT/study
    links = run.manifest('bcat_lateral/'+study)
    p = lateral.Parameters(**links['field'])
    rows, structures = [], []
    for name, rec in records.items():
        folder = rec['path_folder']
        tag = run.repaired._digest(Path(__file__).read_text())
        cache = folder/f'checks_{tag}.json'
        if not cache.exists() or refresh:
            old, volume = run.read(name)
            surface = surf.subdivide(old)
            d = rec['dense']
            # Voronoi catchments here only define a fixed evaluation region.
            # Use notebook 23 positions before any new routes are considered.
            prior = rec['nucleus_paths']['previous']
            ids = cKDTree(surface.v).query(prior['xyz'])[1]
            groups = {'all':np.ones(len(surface.v), bool)}
            if prior['neck'].any():
                def dist(mask):
                    return dijkstra(surface.graph, indices=np.unique(ids[mask]), min_only=True, limit=5.)
                groups['neck'] = dist(prior['neck']) < dist(~prior['neck'])
            profiles = {}
            with np.load(Path(links['records'][name]['field'])/'field.npz') as z:
                for key in ('local', 'apical_only', 'direction'):
                    raw, _ = surf.columns(surface, volume, z[key], p, depth_um=5.)
                    profiles[key] = raw[:, [4,12,20]]
                # Explicit test of reducing basal influence when apical
                # observations alone already provide a stable direction.
                mix = lateral.blend(z['apical_only'], z['direction'],
                                    np.clip(1.-z['apical_support'], .1, .9))
                raw, _ = surf.columns(surface, volume, mix, p, depth_um=5.)
                profiles['blend'] = raw[:, [4,12,20]]
            # Evaluate the actual registered samples. Use the same support
            # as the uncorrected columns where the correction was rejected.
            registered = np.column_stack([surf.fluorescence(volume,d['registered_xyz'][:,j])
                                          for j in (2,6,10)])
            profiles['registered'] = np.where(d['registered'][:,None],registered,profiles['direction'])
            normals = np.column_stack([surf.fluorescence(volume, surface.v+depth*surface.n)
                                       for depth in (1.,3.,5.)])
            profiles['normal'] = normals
            good = np.isfinite(np.column_stack(list(profiles.values()))).all(axis=1)
            alignment, patches = [], []
            for group, mask in groups.items():
                a,b = surface.edges[(good & mask)[surface.edges].all(axis=1)].T
                for key, x in profiles.items():
                    # Log differences along each fixed mesh edge remove slow
                    # illumination changes. Compare the same edges at all depths.
                    dif = np.log1p(x[a])-np.log1p(x[b])
                    corr = np.corrcoef(dif.T)
                    alignment.append(dict(organoid=name, region=group, method=key, edges=len(a),
                                          corr_1_3=corr[0,1], corr_3_5=corr[1,2], corr_1_5=corr[0,2]))
            if 'neck' in groups:
                probes = qc.probes(surface)
                labels = ('reference', 'apical_matched', 'coherent', 'filtered')
                matrix = np.column_stack([d['mean_'+k] for k in labels])
                low, high = qc.limits(surface, matrix)
                common = np.isfinite(matrix+low+high).all(axis=1)
                area = surface.area*groups['neck']
                for j, k in enumerate(labels):
                    val = np.where(common, matrix[:,j], np.nan)
                    floor = .25*rec['source']['target_contrast']
                    _, local = qc.quality.measure(surface, probes, val, low[:,j], high[:,j], floor)
                    scaled = (val-low[:,j])/np.maximum(high[:,j]-low[:,j],floor)
                    def avg(x, use):
                        return 100*np.average(x[use], weights=area[use])
                    measured = np.isfinite(local['junction'])
                    patches.append(dict(organoid=name, method=k, area_um2=area.sum(),
                                        junction_pct=avg(local['junction'],measured),
                                        continuity_pct=100-avg(local['gap'],local['bridge']),
                                        isolated_pct=avg(local['isolated'],scaled >= .55)))
            cache.write_text(json.dumps(dict(alignment=alignment, patches=patches),indent=2))
        report = json.loads(cache.read_text())
        rows.extend(report['alignment'])
        structures.extend(report['patches'])
    tables = pd.DataFrame(rows), pd.DataFrame(structures)
    for file, table in zip(('alignment','necks'),tables):
        table.to_csv(out/(file+'.csv'), index=False)
    return tables


if __name__ == '__main__':
    scores = benchmark()
    print(scores.round(3).to_string(index=False))

