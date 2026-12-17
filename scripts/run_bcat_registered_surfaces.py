"""Refit the nucleus-dependent apical and cross-surface stages in the chosen frame."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

import run_bcat_apical_routes as routes
import run_bcat_lateral as lat
import run_bcat_registered_basal as basal
import run_bcat_two_surfaces as two
from organograph.projection import apical, lateral_nuclei as lateral
from organograph.segmentation import surface_splits as splits, cell_layers as layers

OFF = basal.reg.Registration()


def _track(name, registration, folder):
    """Reuse only image-derived meshes, fields and directions. Rebuild routes from new origins."""
    rec, volume, files, _, grid = routes._read(name)
    rec['nuclei_xyz'] = registration.apply(rec['nuclei_xyz'])
    rec.update(apical.project_nuclei(SimpleNamespace(v=rec['vertices'], f=rec['faces']), rec['nuclei_xyz']))
    coarse = dict(rec, sample_xyz=rec['original_xyz'], sample_faces=rec['original_faces'],
                  folder=Path(rec['source']['labels']).parent)
    coarse['provenance'] = lat.repaired._provenance(coarse)
    params = lat.manifest('bcat_apical_nuclei')[name]['parameters']
    coarse['nucleus_paths'] = routes.original._track(coarse, routes.original.tracker.Parameters(**params))
    cfg = lat.manifest('bcat_lateral/default')
    p = lateral.Parameters(**cfg['nuclei'])
    dense_file = Path(cfg['records'][name]['surface'])/'surface.npz'
    with np.load(files['field']) as field, np.load(dense_file) as dense:
        candidates = lateral.candidates(coarse, volume, field, dense, p, grid.grid_um)
        prior = lateral.compare(coarse, volume, dense, candidates, p)['selected']
    routes.original._check(coarse, prior)
    params = lat.manifest('bcat_apical_routes/default')['parameters']
    routes._compute(rec, volume, files, prior, grid, routes.routes.Parameters(**params), folder)


def _paths(name, registration, folder):
    old = two.previous.inputs(name)
    if not registration.enabled:
        return old[2]
    base = lat.manifest('bcat_lateral/default')['records'][name]
    source = [*old, *[Path(base[k])/file for k,file in [('surface','surface.npz'),('field','field.npz')]],
              *lat.files(name).values()]
    key = lat.key([registration.metadata(), [(str(f),f.stat().st_mtime_ns) for f in source]],
                  routes, routes.routes, routes.original, lateral, lateral.paths, apical, basal.reg)
    dest = folder/('apical_routes_'+key)
    dest.mkdir(exist_ok=True, parents=True)
    if not (dest/'routes.npz').exists():
        print(name, 'retracking apical paths', registration.label, flush=True)
        (dest/'settings.json').write_text(json.dumps(registration.metadata(), indent=2))
        _track(name, registration, dest)
    return dest/'routes.npz'


def reference_index(rec):
    """Recreate the tangent frames of the original, pre-optimization apical cycles."""
    net = splits.restore_apical(rec)
    init = dict(surface=net.geometry.surface, fitted=rec['initializer'],
                evidence=dict(evidence=rec['evidence'], quality=np.isfinite(rec['evidence']).astype(float)))
    original, _ = splits.poly.network_from_partition(init, splits.ap.POLYGONS)
    normals = original.cell_normals.copy()
    # Optimization moves corners but retains normals. A split inherits the
    # parent's frame, and a merge keeps the surviving cell's frame.
    for edit in rec['proposals'].query("accepted and kind == 'split'").itertuples():
        normals[int(edit.cell_b)] = normals[int(edit.cell_a)]
    net.cell_normals = {k:normals[k] for k in net.cells}
    index = splits.na.PatchIndex(net)
    for k in rec['patches'].loc[~rec['patches'].usable,'patch_id']:
        index.regions.pop(k, None)
    return index


def _direct(name, registration, info, folder):
    """Load the original Bcat-only polygon network and locate the new apical endpoints."""
    rec = two.previous.fit_record(name)
    path = _paths(name, registration, folder)
    if registration.enabled:
        with np.load(path) as z:
            for k in ('cell_id','source_row'):
                np.testing.assert_array_equal(rec[k], z[k])
            np.testing.assert_allclose(z['guarded__path'][:,0], rec['nuclei_xyz']+registration.offset_xyz_um)
            rec['nuclei_xyz'] = z['guarded__path'][:,0].copy()
            rec['projected_xyz'] = z['guarded__xyz']
            for k in ('face','distance_um','region','reason','review','confidence'):
                rec[k] = z['guarded__'+k]
        mesh = SimpleNamespace(v=rec['vertices'], f=rec['faces'])
        rec['inside_lumen'] = apical.project_nuclei(mesh, rec['nuclei_xyz'])['inside_lumen']
        cached = path.with_name('reference_direct.csv')
        if not cached.exists():
            index = reference_index(rec)
            old = splits.ap.direct_assignment(index, two.previous.read(two.previous.inputs(name))['projected_xyz'])
            np.testing.assert_array_equal(old.patch_id, rec['direct'].patch_id)
            splits.ap.direct_assignment(index, rec['projected_xyz']).to_csv(cached, index=False)
        rec['direct'] = pd.read_csv(cached)
    two.previous.annotate(name, rec, basal_source=info)
    return rec, path


def primary(name, registration=OFF, *, basal_info=None, apical_source=None):
    """Select the frozen notebook 28 reference or a separate complete registered fit."""
    if apical_source is not None:
        if basal_info is None:
            raise ValueError('A custom apical fit needs a corresponding basal fit')
        info = basal_info
    elif registration.enabled:
        info = basal.run(name, registration)
    else:
        info = basal.reference(name)
        print(name, registration.label, '· notebook 28 reference')
    routes_folder = Path(info['folder'])
    if basal_info is not None:
        info = basal_info
    folder = Path(info['folder'])
    if apical_source is None:
        src, route_file = _direct(name, registration, info, routes_folder)
    else:
        src, route_file = apical_source
        two.previous.annotate(name, src, basal_source=info)
    b = pd.read_csv(src['basal_source'])
    for k in ('cell_id','source_row'):
        np.testing.assert_array_equal(src[k], b[k])
    np.testing.assert_allclose(src['nuclei_xyz'], b[['nucleus_x','nucleus_y','nucleus_z']], atol=1e-6)
    if registration.enabled or basal_info is not None:
        tag = lat.key([str(route_file), src['basal_source'], str(src['folder']), 'split_bands' in src,
                       lat.repaired._digest(src['direct'].to_csv(index=False))], splits, layers, splits.cr)
        dest = folder/('apical_'+tag)
        if not (dest/'network.npz').exists():
            print(name, 'refining apical polygons', flush=True)
            pairs = layers.classify(layers.layer_pairs(b, src, two.volume(name)))
            data = splits.apical_result(src, pairs)
            data['pairs'] = pairs
            two.save(dest, data, (*two.ARRAYS,'face_patch'))
    else:
        saved = json.loads(
            (two.OUT/'default/manifest.json').read_text())[name]
        assert saved['stage20'] == src['basal_source']
        dest = Path(saved['apical'])
    a = dict(src, **two.load(dest), folder=dest)
    two.previous.annotate(name, a, width_um=0., basal_source=info)
    a['nuclei']['supported_single'] &= a['nuclei'].margin_um > .45
    _, old = two.basal_input(name, src, b, info)
    if registration.enabled or basal_info is not None:
        new = two.update_basal(info, old, src, a, b)
    else:
        new = dict(old, **two.load(Path(saved['basal'])), folder=Path(saved['basal']))
        new['projected_xyz'] = new['nuclei'][list('xyz')].to_numpy()
    pairs = a['pairs']
    for role in ('outer','inner'):
        pairs[role+'_id'] = b.cell_id.to_numpy()[pairs[role].to_numpy(int)]
    rec = dict(apical_before=src, apical=a, basal_before=old, basal=new, registration=registration,
               route_file=route_file, info=info)
    two.validate({name:rec})
    return rec

