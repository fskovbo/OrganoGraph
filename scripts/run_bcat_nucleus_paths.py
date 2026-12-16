"""Cumulative Bcat nucleus projection experiment for notebook 13."""
import hashlib
import json
from dataclasses import asdict
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
import run_bcat_nucleus_motion as baseline
import run_bcat_projection_study as study
from organograph.projection import layer_flow
from organograph.projection import nucleus_motion as motion
from organograph.projection import nucleus_paths as paths
from organograph.segmentation.bcat import SurfaceGraph

OUT = ROOT/'exports/bcat_nucleus_paths'


def deep_flow(name, volume, force=False):
    """Continue the existing 9.75 µm slab through 14.75 µm without duplicating a pair."""
    _,source,_,files = study.sources(name)
    identity = dict(name=name,profile=source['profile_metadata']['signature'],
                    code=hashlib.sha256(Path(layer_flow.__file__).read_bytes()).hexdigest(),
                    files={k:[str(p),p.stat().st_mtime_ns] for k,p in files.items()},
                    layer_um=.5,patch_um=4.8,depth_range_um=[9.5,15.])
    path = OUT/f'{name}_deep_{study.digest(identity)}.npz'
    if force or not path.exists():
        flow = layer_flow.pair_flow(**volume,**{k:identity[k] for k in ('layer_um','patch_um','depth_range_um')})
        study.save_cache(path,**flow,metadata_json=json.dumps(identity))
    return path


def source_data(name):
    info = baseline.manifest(baseline.OUT)['records'][name]
    data = baseline.inputs(name)
    if info['model']!=data['key'] or data['settings']['patch_um']!=4.8 or data['settings']['layer_um']!=.5:
        raise ValueError('Expected the same notebook 11 pooled half-micron model as notebook 12')
    if (info['polygon']!=data['polygon']['metadata']['signature']
            or any(Path(path).stat().st_mtime_ns!=stamp for path,stamp in info['sources'].items())):
        raise ValueError('The inputs to notebook 12 have changed. Refresh its reference results first.')
    return data,info


def extend(data,info,volume,deep,nuclei,depth,obs):
    """Reuse the actual 12 endpoint except where extra flow is available."""
    table = pd.read_csv(info['table'],float_precision='round_trip')
    ref = table.loc[table.method=='depth_affine'].reset_index(drop=True)
    np.testing.assert_array_equal(ref.cell_id,nuclei['cell_id'])
    np.testing.assert_allclose(ref.depth_um,depth,equal_nan=True)
    original = nuclei['projected_xyz']
    raw = table[table.method=='raw'][['x','y','z']].to_numpy()
    np.testing.assert_allclose(raw,original,equal_nan=True)
    result = dict(xyz=ref[['x','y','z']].to_numpy(),reason=ref.reason.to_numpy(dtype='U50'))
    for k in ('target_um','confidence','initial_um','return_um','sensitivity_um'):
        result[k] = ref[k].to_numpy()
    return extend_motion(data,info,volume,deep,nuclei,depth,obs,result)


def extend_motion(data,info,volume,deep,nuclei,depth,obs,result):
    original = nuclei['projected_xyz']
    extended = {k:v.copy() for k,v in result.items()}
    with np.load(deep) as file:
        flow = dict(file)
    surface = SurfaceGraph(volume['mesh'])
    extra = motion.layer_observations(surface,volume['normals'],volume['profiles'],volume['offsets'],
                                      flow,data['settings'])
    engine = motion.SurfaceMotion(surface,volume['normals'],np.concatenate([obs['observations'],extra]),
                                  np.r_[obs['centers'],flow['centers']],
                                  motion.MotionParameters(**info['parameters']))
    ids = np.flatnonzero(depth>9.75)
    residual = np.sqrt(np.maximum(0.,np.sum((original-nuclei['nuclei_xyz'])**2,axis=1)-depth**2))
    updated = engine.project(original[ids],depth[ids],result['target_um'][ids],residual[ids],
                             affine=True,layered=True)
    for k in extended:
        extended[k][ids] = updated[k]
    return dict(raw=dict(xyz=original,reason=np.where(nuclei['projected_vertex_ids']>=0,'original','no projection')),
                depth_affine=result,extended=extended)


def project(data,info,volume,deep,nuclei,depth,obs,p):
    results = extend(data,info,volume,deep,nuclei,depth,obs)
    return refine_paths(volume,nuclei,depth,obs,p,results)


def refine_paths(volume,nuclei,depth,obs,p,results):
    surface = paths.Surface(volume['mesh'],volume['normals'],obs['contrast'],obs['distance'])
    initial = results['extended']
    n = len(depth)
    for key in paths.STAGES[3:]:
        results[key] = dict(xyz=initial['xyz'].copy(),target_um=initial['target_um'],
                            reason=np.where(np.isfinite(depth),'outside section range','no projection').astype('U45'))
    for r in results.values():
        for k in ('radial_support','wall_support','path_cost','crossing','exposure'):
            r[k] = np.full(n,np.nan)
    traces = np.full((n,len(results),30,2),np.nan,np.float32)
    levels = np.full((n,30),np.nan,np.float32)
    axis = np.full((n,2),np.nan)
    wall = np.full_like(levels,np.nan)
    support = np.full_like(levels,np.nan)
    radii = np.full((n,30,len(paths.RAYS)),np.nan,np.float32)
    for i in np.flatnonzero((depth>=1.25)&(depth<=14.75)):
        vertex = nuclei['projected_vertex_ids'][i]
        axes = paths.frame(volume['mesh'],volume['normals'],surface.tree,vertex)
        origin = nuclei['nuclei_xyz'][i]
        target = initial['target_um'][i]
        section = paths.sections(volume,origin,axes,depth[i],target,p)
        if section is None or abs(depth[i]-target)<.5:
            for k in paths.STAGES[3:]:
                results[k]['reason'][i] = 'missing section' if section is None else 'near target'
            continue
        field,z = section
        start = {k:results[k]['xyz'][i] for k in paths.STAGES[:3]}
        trial = paths.refine(field,start,origin,axes,depth[i],target,surface,p,initial['confidence'][i])
        levels[i,:len(z)] = z
        radii[i,:len(z)] = trial['radii']
        support[i,:len(z)] = trial['support']
        if trial['wall'] is not None:
            axis[i],wall[i,:len(z)],_ = trial['wall']
        for j,(k,r) in enumerate(results.items()):
            if k in trial['notes']:
                r['xyz'][i] = trial['xyz'][k]
                r['reason'][i] = trial['notes'][k]
            r['radial_support'][i] = trial['support'].mean()
            r['wall_support'][i] = trial['wall'][2] if trial['wall'] is not None else 0.
            r['path_cost'][i] = trial['costs'][j]
            r['crossing'][i] = trial['crossings'][j]
            r['exposure'][i] = trial['exposures'][j]
            traces[i,j,:len(z)] = trial['tracks'][k]
    return results,dict(uv=traces,levels=levels,axis=axis,wall=wall,support=support,radii=radii,
                        stages=np.array(paths.STAGES),cell_id=nuclei['cell_id'],origin=nuclei['nuclei_xyz'])


def near_edges(points, segments, limit=.5):
    """Exact point-to-segment test against notebook 05, in physical XYZ."""
    center = segments.mean(axis=1)
    reach = np.linalg.norm(segments[:,0]-center,axis=1).max()+limit
    balls = cKDTree(center).query_ball_point(points,reach)
    rows = np.repeat(np.arange(len(points)),list(map(len,balls)))
    a,b = segments[np.array(np.concatenate(balls),int)].transpose(1,0,2)
    s = b-a
    delta = points[rows]-a
    t = np.sum(s*delta,axis=1)/np.maximum(1.e-12,np.sum(s*s,axis=1))
    hits = np.linalg.norm(delta-s*t.clip(0,1)[:,None],axis=1)<=limit
    return np.bincount(rows[hits],minlength=len(points))>0


def compare(detail, metrics, info, traces):
    """Use a common sample for paired gains and losses at every transition."""
    valid = detail.valid
    detail['bright'] = detail.paired & (detail.contrast>=.55)
    detail['near_edge'] = False
    with np.load(info['polygon_file']) as z:
        detail.loc[valid,'near_edge'] = near_edges(detail.loc[valid,['x','y','z']].to_numpy(),z['final_segments'])
    detail['outside_flow'] = (detail.depth_um<1.25)|(detail.depth_um>14.75)
    previous = None
    positions = np.isfinite(traces['levels'][:,0])
    common = np.isfinite(detail.path_cost.to_numpy().reshape(len(paths.STAGES),-1)).all(axis=0)
    for i,stage in enumerate(paths.STAGES):
        ix = detail.method==stage
        cur = detail.loc[ix].reset_index(drop=True)
        if previous is None:
            previous = cur
        np.testing.assert_array_equal(cur.cell_id,previous.cell_id)
        change = np.linalg.norm((cur[['x','y','z']]-previous[['x','y','z']]).values,axis=1)
        changed = change>1.e-6
        new = cur.bright & ~previous.bright
        fixed = ~cur.bright & previous.bright
        path_delta = traces['uv'][:,i]-traces['uv'][:,max(0,i-1)]
        path_changed = (np.linalg.norm(path_delta,axis=-1)>.001).any(axis=1)
        detail.loc[ix,'step_shift_um'] = change
        detail.loc[ix,'overlap_change'] = np.select([fixed,new],['resolved','introduced'],default='unchanged')
        detail.loc[ix,'path_changed'] = path_changed
        metrics.loc[i,'stage_moved'] = changed.sum()
        metrics.loc[i,'paths_changed'] = path_changed.sum()
        metrics.loc[i,'bright'] = cur.bright.sum()
        metrics.loc[i,'resolved'] = fixed.sum()
        metrics.loc[i,'introduced'] = new.sum()
        metrics.loc[i,'near_edge'] = cur.near_edge.sum()
        metrics.loc[i,'changed_owner'] = (cur.patch!=previous.patch).sum()
        metrics.loc[i,'sections'] = positions.sum()
        metrics.loc[i,'path_sample'] = common.sum()
        metrics.loc[i,'mean_crossing'] = cur.crossing[common].mean()
        metrics.loc[i,'mean_exposure'] = cur.exposure[common].mean()
        metrics.loc[i,'strong_crossings'] = (cur.crossing[common]>=.4).sum()
        previous = cur
    for col in ('stage_moved','paths_changed','bright','resolved','introduced','near_edge','changed_owner',
                'sections','path_sample','strong_crossings'):
        metrics[col] = metrics[col].astype(int)
    return detail,metrics


def run_one(name, parameters=None, force=False):
    p = parameters or paths.PathParameters()
    data,info = source_data(name)
    volume = study.inputs(name)
    deep = deep_flow(name,volume)
    deps = [deep,*[Path(info[k]) for k in ('observations','polygon_file','table','field','reference')],
            data['files']['nuclei'],data['files']['texture']]
    identity = dict(name=name,parameters=asdict(p),model=data['key'],
                    sources={str(f):f.stat().st_mtime_ns for f in deps},
                    code={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in
                          (Path(__file__),Path(paths.__file__),Path(motion.__file__),Path(baseline.__file__))})
    stem = OUT/f'{name}_{study.digest(identity)}'
    files = dict(table=stem.with_suffix('.csv'),metrics=stem.with_suffix('.metrics.csv'),
                 traces=stem.with_suffix('.npz'))
    if force or not all(f.exists() for f in files.values()):
        mesh,normals,model = baseline.geometry(data)
        np.testing.assert_array_equal(mesh.v,volume['mesh'].v)
        np.testing.assert_allclose(normals,volume['normals'])
        nuclei,depth,_ = baseline.load_nuclei(data,mesh)
        with np.load(info['observations']) as obs:
            results,traces = project(data,info,volume,deep,nuclei,depth,obs,p)
            table,metrics = baseline.evaluate(data,mesh,model,obs,results,nuclei,depth)
        table,metrics = compare(table,metrics,info,traces)
        table.to_csv(files['table'],index=False)
        metrics.to_csv(files['metrics'],index=False)
        np.savez_compressed(files['traces'],**traces)
    return dict(**identity,**{k:str(v) for k,v in files.items()},
                **{k:info[k] for k in ('reference','field','color_limits','polygon_file')})


def run(parameters=None,force=False):
    sources = {}
    for name in baseline.manifest(baseline.OUT)['records']:
        sources[name] = run_one(name,parameters,force)
        print(name,Path(sources[name]['table']).name,flush=True)
    metrics = pd.concat([pd.read_csv(x['metrics']) for x in sources.values()],ignore_index=True)
    metrics.to_csv(OUT/'comparison.csv',index=False)
    (OUT/'manifest.json').write_text(json.dumps(dict(records=sources),indent=2))
    return sources,metrics


if __name__=='__main__':
    run()
