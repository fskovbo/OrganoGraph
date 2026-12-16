"""Notebooks 28–29. Frozen apical and basal inputs, derived side-by-side results."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile

import run_bcat_apical_polygons as previous
import run_bcat_joint_fit as fit
from organograph.segmentation import cell_layers as layers, surface_splits as splits, basal_apical as match

OUT = previous.OUT.parent/'bcat_two_surfaces'
ARRAYS = ('corner_ids', 'corners', 'segments', 'segment_faces', 'segment_edge')


def volume(name):
    files = previous.previous.files(name)
    with np.load(files['apical']) as z:
        return dict(image=tifffile.memmap(files['bcat'], mode='r'),
                    origin_xyz=z['origin_xyz'], spacing_zyx=z['spacing_zyx'])


def save(folder, data, arrays):
    folder.mkdir(exist_ok=True, parents=True)
    for k, table in data.items():
        if isinstance(table, pd.DataFrame):
            table.to_csv(folder/(k+'.csv'), index=False)
    cycles = {int(c): list(map(int,v)) for c,v in data['cycles'].items()}
    (folder/'cycles.json').write_text(json.dumps(cycles))
    np.savez_compressed(folder/'network.npz', **{k:data[k] for k in arrays})


def load(folder):
    with np.load(folder/'network.npz') as z:
        data = dict(z)
    data.update({p.stem:pd.read_csv(p) for p in folder.glob('*.csv')})
    return data


def prepare(name):
    src = previous.fit_record(name)
    previous.annotate(name, src)
    path = Path(src['basal_source'])
    b = pd.read_csv(path)
    np.testing.assert_array_equal(src['cell_id'], b.cell_id)
    np.testing.assert_array_equal(src['source_row'], b.source_row)
    np.testing.assert_allclose(src['nuclei_xyz'], b[['nucleus_x','nucleus_y','nucleus_z']], atol=1e-6)
    image = previous.previous.files(name)['bcat']
    key = previous.previous.key([src['folder'], fit.fingerprint([path]), str(image), image.stat().st_mtime_ns],
                                splits, layers, splits.cr, splits.na, splits.topo)
    folder = OUT/name/key
    if not (folder/'network.npz').exists():
        pairs = layers.classify(layers.layer_pairs(b, src, volume(name)))
        data = splits.apical_result(src, pairs)
        data['pairs'] = pairs
        save(folder, data, (*ARRAYS,'face_patch'))
    updated = dict(src, **load(folder))
    # Retain containment only. Never feed an optional vacancy preview into matching.
    previous.annotate(name, updated, width_um=0.)
    updated['nuclei']['supported_single'] &= updated['nuclei'].margin_um > .45
    updated['folder'] = folder
    return src, updated, b



def basal_input(name, src, b, info=None):
    if info is None:
        info = json.loads((fit.OUT/'20_manifest.json').read_text())['records'][name]
    folder = Path(info['review_folder'])
    old = fit.inputs(name)
    with np.load(folder/'20.npz') as z:
        old.update({k:z[k] for k in ARRAYS})
    old['edges'] = pd.read_csv(folder/'20_edges.csv')
    old['patches'] = pd.read_csv(folder/'20_patches.csv').rename(columns={'cell_id':'patch_id'})
    old['patches']['occupancy'] = old['patches'].inside_count
    old['projected_xyz'] = b[list('xyz')].to_numpy()
    old['nuclei'] = b
    old.update(sample_xyz=old['mesh'].v, sample_faces=old['mesh'].f, cell_id=src['cell_id'],
               view_joint_filtered=old['values']['equalized'])
    return info, old


def update_basal(info, old, src, refined, b):
    path = Path(info['review_folder'])
    files = [path/k for k in ('19_network.npz','20_edges.csv','20.npz','20_nuclei.csv')]
    key = previous.previous.key([fit.fingerprint(files+[info['partition']]),
                                 Path(__file__).read_text().split('\ndef run(')[0]], match, fit)
    folder = refined['folder']/key
    if not (folder/'network.npz').exists():
        net = fit.restore(path/'19_network.npz', info['partition'], old['mesh'])
        ev = match.Evidence(src, refined, b)
        xyz = old['projected_xyz']
        net, owner, assigned, log = match.split_conflicts(net, b, ev)
        final, positions, paths, moves = match.vacancies(net, owner, assigned, xyz, ev)
        index = splits.na.PatchIndex(net)
        containing, hits = index.locate(positions)
        if index.errors or splits.poly.crossing_edges(net) or any(len(c)!=2 for c in net.edges().values()):
            raise ValueError('Basal topology validation failed')
        if not (hits[b.valid] == 1).all():
            raise ValueError('Ambiguous basal containment')
        np.testing.assert_array_equal(containing[final >= 0], final[final >= 0])
        np.testing.assert_array_equal(final[b.protected], b.assigned_patch[b.protected])
        np.testing.assert_array_equal(positions[b.protected], xyz[b.protected])
        if (final[b.assigned_patch >= 0] < 0).any() or len(set(final[final >= 0])) != (final >= 0).sum():
            raise ValueError('Existing match lost or duplicate owner')
        data = splits.curves(net, old, 1., log)
        rows = b[['organoid','cell_id','source_row','valid','second_layer_flag','protected',
                  'projection_um','depth_ratio']].copy()
        rows['previous_patch'] = b.assigned_patch
        rows['assigned_patch'] = final
        rows['containing_patch'] = containing
        rows['before_containment'] = b.containing_patch
        rows['recovered'] = (final >= 0) & (b.assigned_patch < 0)
        rows['method'] = 'unchanged'
        rows.loc[log.loc[log.accepted.eq(True), 'added_row'], 'method'] = 'apical-assisted split'
        rows.loc[moves.added_row, 'method'] = moves.kind.to_numpy()
        rows['moved_um'] = 0.
        for i, curve in paths.items():
            rows.loc[i,'moved_um'] = np.linalg.norm(np.diff(curve, axis=0), axis=1).sum()
        rows[list('xyz')] = positions
        rows = pd.concat([rows, layers.flag_rows(b, refined['pairs'])], axis=1)
        rows['apical_before'] = src['direct'].patch_id
        rows['apical_patch'] = refined['direct'].patch_id
        rows['apical_count'] = refined['nuclei'].occupancy
        data['patches'] = pd.DataFrame([dict(patch_id=c, sides=len(cycle),
            tangent_area_um2=net.cell_shape(c)['area'], occupancy=(containing == c).sum(),
            vacant=c not in final) for c,cycle in sorted(net.cells.items())])
        data.update(nuclei=rows, splits=log, moves=moves)
        folder.mkdir(exist_ok=True, parents=True)
        np.savez_compressed(folder/'paths.npz', **{str(i):p for i,p in paths.items()})
        save(folder, data, ARRAYS)
    revised = dict(old, **load(folder), folder=folder)
    revised['projected_xyz'] = revised['nuclei'][list('xyz')].to_numpy()
    return revised


def run():
    records, summaries, links = {}, [], {}
    for name in previous.previous.manifest('bcat_apical_routes/default')['records']:
        src, refined, b = prepare(name)
        info, old = basal_input(name, src, b)
        revised = update_basal(info, old, src, refined, b)
        table, pairs = revised['nuclei'], refined['pairs']
        pairs['outer_id'] = b.cell_id.to_numpy()[pairs.outer.to_numpy(int)]
        pairs['inner_id'] = b.cell_id.to_numpy()[pairs.inner.to_numpy(int)]
        records[name] = dict(apical_before=src, apical=refined, basal_before=old, basal=revised)
        summaries.append(dict(organoid=name, apical_splits=refined['splits'].accepted.sum(),
            multiple_before=(src['patches'].occupancy > 1).sum(),
            multiple_after=(refined['patches'].occupancy > 1).sum(),
            basal_splits=revised['splits'].accepted.sum(), other_matches=len(revised['moves']),
            unmatched_before=(b.assigned_patch < 0).sum(), unmatched_after=(table.assigned_patch < 0).sum(),
            possible=(pairs.best & ~pairs.likely).sum(), likely=pairs.likely.sum()))
        links[name] = dict(apical=str(refined['folder']), basal=str(revised['folder']),
                           reference=str(src['folder']), stage20=src['basal_source'])
    out = OUT/'default'
    out.mkdir(exist_ok=True, parents=True)
    (out/'manifest.json').write_text(json.dumps(links, indent=2))
    summary = pd.DataFrame(summaries)
    summary.to_csv(out/'summary.csv', index=False)
    for side, key in [('basal','nuclei'),('basal','splits'),('basal','moves'),('apical','splits'),
                      ('apical','patches'),('apical','pairs')]:
        pd.concat([r[side][key].assign(organoid=name) for name,r in records.items()],
                  ignore_index=True).to_csv(out/(side+'_'+key+'.csv'), index=False)
    return records, summary


def review_table(records, examples):
    """Report against original patch IDs only after both fits are complete."""
    rows = []
    for name, ids in examples.items():
        old, new = records[name]['apical_before'], records[name]['apical']
        patches = old['patches'].set_index('patch_id')
        for k in ids:
            initial = patches.loc[k]
            prior = old['proposals']
            prior = prior[(prior.kind == 'split') & (prior.parent.astype(str) == str(k))]
            if prior.accepted.any():
                why = 'Residual after split'
            elif initial.sides > 10:
                why = 'Needs successive splits'
            elif not len(prior):
                why = 'Within original side and area limits'
            elif (prior.reason == 'would spoil neighbour side count').all():
                why = 'Neighbor veto'
            else:
                why = 'No accepted improvement'
            log = new['splits'].query('root == @k')
            kids = new['patches'].query('original_patch == @k')
            rows.append(dict(organoid=name, patch=k, previous=why, sides=initial.sides,
                             area_um2=initial.area_um2, occupants=initial.occupancy,
                             children=len(kids), ridge_walls=int((log.accepted & log.supported.eq(True)).sum()),
                             child_ids=','.join(map(str,kids.patch_id)),
                             counts=','.join(map(str,kids.occupancy)),
                             complete=bool(kids.occupancy.eq(1).all()),
                             remaining=' / '.join(log.loc[~log.accepted,'reason'].unique())))
    return pd.DataFrame(rows)


def validate(records):
    """Audit the exported physical geometries, cell identities, assignments and pair links."""
    for name, record in records.items():
        a0, a = record['apical_before'], record['apical']
        b0, b = record['basal_before'], record['basal']
        old, new = b0['nuclei'], b['nuclei']
        np.testing.assert_array_equal(old.cell_id, new.cell_id)
        np.testing.assert_array_equal(old.source_row, new.source_row)
        np.testing.assert_array_equal(old.second_layer_flag, new.second_layer_flag)
        np.testing.assert_array_equal(old.assigned_patch[old.protected], new.assigned_patch[new.protected])
        np.testing.assert_array_equal(a['projected_xyz'], a0['projected_xyz'])
        parents = a['patches'].set_index('patch_id').original_patch
        for key in ('face_patch','direct'):
            actual = a[key] if key == 'face_patch' else a[key].patch_id
            prior = a0[key] if key == 'face_patch' else a0[key].patch_id
            np.testing.assert_array_equal(pd.Series(actual).map(parents).fillna(-1), prior)
        np.testing.assert_allclose(a['patches'].area_um2.sum(), a0['patches'].area_um2.sum())
        assert (new.assigned_patch[old.assigned_patch >= 0] >= 0).all()
        assigned = new.assigned_patch >= 0
        assert new.assigned_patch[assigned].is_unique
        np.testing.assert_array_equal(new.assigned_patch[assigned],new.containing_patch[assigned])
        sole = new.method.eq('Basal sole occupant')
        assert (new.valid & new.recovered & ~new.protected & new.partner_id.isna())[sole].all()
        assert not new.containing_patch.duplicated(keep=False)[sole].any()
        np.testing.assert_array_equal(b['projected_xyz'][sole], b0['projected_xyz'][sole])
        with np.load(b['folder']/'paths.npz') as paths:
            for k in paths.files:
                i = int(k)
                curve = paths[k]
                np.testing.assert_allclose(curve[0], b0['projected_xyz'][i], atol=1e-6)
                np.testing.assert_allclose(curve[-1], b['projected_xyz'][i], atol=1e-6)
                assert np.linalg.norm(np.diff(curve,axis=0),axis=1).sum()+old.surface_move_um[i] <= 5.000001
        pairs = a['pairs'].query('best')
        assert len(set(pairs.outer) | set(pairs.inner)) == 2*len(pairs)
        assert pairs.loc[pairs.likely, 'sheet'].all()
        for rec in (a, b):
            tri = rec['sample_xyz'][rec['sample_faces'][rec['segment_faces']]]
            normal = np.cross(tri[:,1]-tri[:,0], tri[:,2]-tri[:,0])
            error = np.sum((rec['segments']-tri[:,:1])*normal[:,None],axis=-1)
            assert (np.abs(error) < 1e-5*np.linalg.norm(normal,axis=1)[:,None]).all()
        print(name, 'passed')


if __name__ == '__main__':
    print(run()[1].to_string(index=False))
