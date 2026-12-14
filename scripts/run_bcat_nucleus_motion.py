"""Compare nucleus projections from the saved 03, 05, 06 and 11 Bcat results."""
import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

from organograph.projection import nucleus_motion as motion
from organograph.projection.boundary_quality import local_limits
from organograph.segmentation.bcat import SurfaceGraph
from organograph.segmentation.nucleus_assignment import load_fitted_network, PatchIndex

EXPORTS = Path(__file__).resolve().parents[1]/'exports'
STUDY = EXPORTS/'bcat_projection_study'
OUT = EXPORTS/'bcat_nucleus_motion'


def manifest(folder):
    return json.loads((folder/'manifest.json').read_text())


def record(folder, name):
    return next(row for row in manifest(EXPORTS/folder)['records'] if row['organoid']==name)


def inputs(name):
    study = manifest(STUDY)
    key = study['pooled_choice']
    settings = study['parameters'][key]
    info = study['records'][name]
    drift = record('bcat_nucleus_drift', name)
    source = record('bcat_contrast_equalization', name)['metadata']['source_projection_metadata']
    polygon = record('bcat_polygon_nuclei', name)
    candidates = []
    for path in (STUDY/'flow').glob(name+'_*.npz'):
        with np.load(path,allow_pickle=False) as z:
            meta = json.loads(str(z['metadata_json']))
            if (meta['profiles']==source['profile_metadata']['signature'] and meta['organoid']==name
                    and meta['layer']==settings['layer_um'] and meta['patch']==settings['patch_um']
                    and all(study['code_sha256'][k]==v for k,v in meta['code'].items())):
                candidates.append(path)
    if len(candidates)!=1:
        raise ValueError(f'Expected one matching notebook 11 flow for {name}, found {len(candidates)}')
    files = dict(model=STUDY/'models'/name/f'{key}.npz', paths=STUDY/'paths'/name/f'{key}.npz',
                 flow=candidates[0], profiles=Path(source['profile_cache']), reference=Path(info['reference']),
                 nuclei=Path(drift['source']['nuclei_cache']), texture=Path(drift['cache']))
    return dict(name=name, files=files, settings=settings, key=key, polygon=polygon,
                source=source, drift=drift, color_limits=info['color_limits'],
                floor=.25*study['gain']['target_contrast'])


def geometry(data):
    files = data['files']
    with np.load(files['reference']) as z:
        mesh = SimpleNamespace(v=z['vertices_xyz_um'], f=z['faces'])
        normals = z['normals_xyz']
    with np.load(files['model']) as z:
        model = dict(z)
    return mesh, normals, model


def prepare(data, force=False):
    """Reuse the expensive local percentiles and flow processing for parameter changes."""
    files = data['files']
    key = {k:[str(f),f.stat().st_mtime_ns] for k,f in files.items() if k not in ('nuclei','texture')}
    key.update(floor=data['floor'], settings=data['settings'], version=1)
    token = hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()[:12]
    OUT.mkdir(exist_ok=True)
    path = OUT/f"{data['name']}_observations_{token}.npz"
    if path.exists() and not force:
        return path
    mesh, normals, model = geometry(data)
    surface = SurfaceGraph(mesh)
    with np.load(files['profiles']) as z:
        np.testing.assert_array_equal(z['vertices'],mesh.v)
        np.testing.assert_array_equal(z['faces'],mesh.f)
        np.testing.assert_allclose(z['normals_xyz'],normals)
        if json.loads(str(z['metadata_json']))['signature']!=data['source']['profile_metadata']['signature']:
            raise ValueError('Profile cache mismatch')
        profiles, offsets = z['profiles'], z['offsets_um']
    with np.load(files['paths']) as paths, np.load(files['flow']) as z:
        if json.loads(str(paths['parameters_json']))!=data['settings']:
            raise ValueError('Incompatible optimized tracks')
        low, high = local_limits(surface,model['mean'][:,None])
        contrast = (model['mean']-low[:,0])/np.maximum(high[:,0]-low[:,0],data['floor'])
        flow = dict(z)
        obs = motion.membrane_observations(surface,normals,profiles,offsets,model,paths,flow,
                                           data['settings'],contrast)
    bright = (contrast>=.55) & ~model['isolated']
    distance = dijkstra(surface.graph,indices=np.flatnonzero(bright),min_only=True)
    np.savez_compressed(path,observations=obs,centers=flow['centers'],contrast=contrast,
                        distance=distance, metadata_json=json.dumps(key))
    return path


def load_nuclei(data, mesh):
    with np.load(data['files']['nuclei']) as z:
        np.testing.assert_array_equal(z['vertices'],mesh.v)
        if json.loads(str(z['metadata_json']))['signature']!=data['drift']['source']['nuclei_signature']:
            raise ValueError('Nucleus signature mismatch')
        nuclei = {k:z[k] for k in ('projected_xyz','projected_vertex_ids','nuclei_xyz',
                                    'projection_distance_um','cell_id')}
    with np.load(data['files']['texture']) as z:
        metadata = json.loads(str(z['metadata_json']))
        if metadata['source']!=data['drift']['source'] or metadata['parameters']['target_depth_um']!=3.:
            raise ValueError('Expected notebook 06 correction with 2–4 µm target')
        np.testing.assert_allclose(z['original_xyz'],nuclei['projected_xyz'],equal_nan=True)
        old = dict(xyz=z['corrected_xyz'],reason=z['reason'],return_um=z['roundtrip_um'],
                   sensitivity_um=z['stability_um'],target_um=np.full(len(z['reason']),3.))
        depth = z['depth_um']
    valid = nuclei['projected_vertex_ids']>=0
    np.testing.assert_array_equal(np.isfinite(nuclei['projected_xyz']).all(axis=1),valid)
    np.testing.assert_array_equal(mesh.v[nuclei['projected_vertex_ids'][valid]],nuclei['projected_xyz'][valid])
    return nuclei,depth,old


def projections(data, mesh, normals, model, obs, parameters):
    nuclei, depth, texture = load_nuclei(data,mesh)
    ids = nuclei['projected_vertex_ids']
    original = nuclei['projected_xyz']
    target = np.where(ids>=0,model['start'][ids]+data['settings']['layer_um']/2,np.nan)
    residual = np.sqrt(np.maximum(0.,np.sum((original-nuclei['nuclei_xyz'])**2,axis=1)-depth**2))
    results = dict(raw=dict(xyz=original,reason=np.where(ids>=0,'original','no projection')), texture=texture)
    engine = motion.SurfaceMotion(SurfaceGraph(mesh),normals,obs['observations'],obs['centers'],parameters)
    for method in ('translation','affine','depth_translation','depth_affine'):
        results[method] = engine.project(original,depth,target,residual,affine=method.endswith('affine'),
                                         layered=method.startswith('depth_'))
    return results,nuclei,depth


def evaluate(data, mesh, model, obs, projections, nuclei, depth):
    """Fixed 05 polygon containment and Bcat metrics. No refit or reassignment."""
    import igl
    net, polygon_data = load_fitted_network(data['polygon'])
    np.testing.assert_array_equal(net.geometry.surface.v,mesh.v)
    np.testing.assert_array_equal(net.geometry.surface.f,mesh.f)
    index = PatchIndex(net,polygon_data)
    original = nuclei['projected_xyz']
    valid = nuclei['projected_vertex_ids']>=0
    rows = np.flatnonzero(valid)
    tree = cKDTree(mesh.v)
    tri = igl.AABB()
    faces = mesh.f.astype(np.int64)
    tri.init(mesh.v,faces)
    records, metrics = [], []
    signal = np.column_stack((model['mean'],model['equalized'],obs['contrast'],obs['distance']))
    for method, result in projections.items():
        xyz = result['xyz']
        tab = pd.DataFrame(dict(organoid=data['name'],method=method,cell_id=nuclei['cell_id'],
                                raw_vertex=nuclei['projected_vertex_ids'],depth_um=depth,
                                projection_um=nuclei['projection_distance_um'],valid=valid,
                                outside_flow=(depth<1.25)|(depth>9.75)))
        for key, values in result.items():
            if key!='xyz':
                tab[key] = values
        shift = xyz-original
        direction = xyz-nuclei['nuclei_xyz']
        direction /= np.linalg.norm(direction,axis=1,keepdims=True).clip(1.e-10)
        tab[['x','y','z']] = xyz
        tab[['dx','dy','dz']] = shift
        tab[['direction_x','direction_y','direction_z']] = direction
        tab['shift_um'] = np.linalg.norm(shift,axis=1)
        tab['vertex'] = -1
        vertex = tree.query(xyz[valid])[1]
        tab.loc[valid,'vertex'] = vertex
        _, face, point = tri.squared_distance(mesh.v,faces,xyz[valid])
        corner = faces[face]
        bary = igl.barycentric_coordinates(point,*(mesh.v[i] for i in corner.T))
        sample = np.einsum('ij,ijk->ik',bary,signal[corner])
        # Exact vertex samples need no support from a neighboring missing face.
        at_vertex = np.linalg.norm(mesh.v[vertex]-point,axis=1)<1.e-7
        sample[at_vertex] = signal[vertex[at_vertex]]
        tab.loc[valid,['mean_bcat','processed_bcat','contrast','clearance_um']] = sample
        tab.loc[valid,'vertex_contrast'] = signal[vertex,2]
        tab['patch'],tab['hits'] = index.locate(xyz)
        owners = tab.loc[valid,'patch']
        counts = owners.value_counts().reindex(list(index.regions),fill_value=0)
        pairs = cKDTree(xyz[valid]).query_pairs(3.,output_type='ndarray')
        tab['close_pair'] = False
        tab.loc[rows[np.unique(pairs)],'close_pair'] = True
        if method=='raw':
            raw_patch = tab['patch'].copy()
        tab['changed_patch'] = valid & (tab['patch']!=raw_patch)
        moved = tab.shift_um>1.e-6
        metrics.append(dict(organoid=data['name'],method=method,projected=valid.sum(),
                            missing=(~valid).sum(),moved=moved.sum(),
                            median_shift_um=tab.loc[moved,'shift_um'].median() if moved.any() else 0.,
                            shift_p95_um=tab.shift_um.quantile(.95),
                            close_pairs=len(pairs),patches=len(counts),unusable_patches=len(index.errors),
                            empty=(counts==0).sum(),single=(counts==1).sum(),multiple=(counts>1).sum(),
                            no_unique_patch=(owners<0).sum(),changed_patch=tab.changed_patch.sum()))
        records.append(tab)
    # Use the same observed nuclei for every method's intensity comparison.
    paired = np.all([tab.contrast.notna() for tab in records],axis=0)
    for row,tab in zip(metrics,records):
        tab['paired'] = paired
        matched = tab.loc[paired]
        row.update(paired=paired.sum(),contrast=matched.contrast.mean(),mean_bcat=matched.mean_bcat.mean(),
                   processed_bcat=matched.processed_bcat.mean(),clearance_um=matched.clearance_um.mean(),
                   on_membrane_pct=100*(matched.contrast>=.55).mean(),
                   vertex_contrast=matched.vertex_contrast.mean())
    return pd.concat(records,ignore_index=True),pd.DataFrame(metrics)


def run_one(data, parameters, force=False, rebuild_observations=False):
    path = prepare(data,force=rebuild_observations)
    files = data['files']
    stem = Path(data['polygon']['stem'])
    dependencies = [path,files['texture'],files['nuclei'],Path(str(stem)+'.npz'),
                    Path(str(stem)+'_initializer.npz'),Path(str(stem)+'_final_edges.csv')]
    identity = dict(organoid=data['name'],model=data['key'],parameters=asdict(parameters),
                    sources={str(f):f.stat().st_mtime_ns for f in dependencies},
                    polygon=data['polygon']['metadata']['signature'],
                    code={p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in (Path(__file__),Path(motion.__file__))})
    token = hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()[:12]
    prefix = OUT/f"{data['name']}_{token}"
    table, summary = prefix.with_suffix('.csv'),prefix.with_suffix('.metrics.csv')
    if force or not (table.exists() and summary.exists()):
        mesh,normals,model = geometry(data)
        with np.load(path) as obs:
            results,nuclei,depth = projections(data,mesh,normals,model,obs,parameters)
            detail,metrics = evaluate(data,mesh,model,obs,results,nuclei,depth)
        detail.to_csv(table,index=False)
        metrics.to_csv(summary,index=False)
    return dict(**identity,table=str(table),metrics=str(summary),observations=str(path),
                polygon_file=str(stem)+'.npz',
                reference=str(files['reference']),field=str(files['model']),color_limits=data['color_limits'])


def run(parameters=None,force=False,rebuild_observations=False):
    parameters = parameters or motion.MotionParameters()
    records = {}
    for name in manifest(STUDY)['records']:
        records[name] = run_one(inputs(name),parameters,force,rebuild_observations)
        print(name,Path(records[name]['table']).name,flush=True)
    metrics = pd.concat([pd.read_csv(r['metrics']) for r in records.values()],ignore_index=True)
    metrics.to_csv(OUT/'comparison.csv',index=False)
    (OUT/'manifest.json').write_text(json.dumps(dict(records=records),indent=2))
    return records, metrics


if __name__=='__main__':
    run()
