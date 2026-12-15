"""Paired initial polygon control and consistency checks for the joint Bcat notebook."""
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import pandas as pd

import run_bcat_joint_fit as fit
from organograph.segmentation.bcat_anomaly import _aspect


def initial_comparison(info, force=False):
    """Isolate the polygon shape term using the same seeds and straight-edge steps."""
    directory = Path(info['initial']).parent
    destination = directory/'geometry_control.csv'
    if destination.exists() and not force:
        return pd.read_csv(destination)
    mesh = fit.inputs(info['name'])['mesh']
    results = []
    for label, saved in [('without', 'seeds.npz'), ('with', 'straight.npz')]:
        net = fit.restore(directory/saved, info['partition'], mesh)
        if label == 'without':
            net.p = replace(net.p, geometry_weight=0.)
            net.optimize()
        shapes = [net.cell_shape(i) for i in net.cells]
        edges = [net.edge_stats(e) for e in net.edges()]
        aspect = [_aspect(net, c) for c in net.cells]
        results.append(dict(organoid=info['name'], polygon_prior=label, weight=net.p.geometry_weight,
                            patches=len(shapes), q90=np.quantile([s['shape_index'] for s in shapes], .9),
                            aspect90=np.quantile(aspect, .9), elongated=int(np.sum(np.array(aspect)>1.8)),
                            support=np.average([s['support'] for s in edges], weights=[s['length'] for s in edges])))
    table = pd.DataFrame(results)
    table.to_csv(destination, index=False)
    return table


def check_stages(info):
    """Audit the exported files independently of the optimizer and the plots."""
    folder = Path(info['folder'])
    inputs = pd.read_csv(Path(info['evidence']).with_suffix('.csv'))
    evidence = info['evidence_parameters']
    assert inputs.second_layer_flag.equals(inputs.depth_ratio >= evidence['depth_ratio'])
    locked = None
    log = pd.read_csv(folder/'14b_proposals.csv')
    splits = log.loc[log.accepted.astype(bool)]
    for stage in (14, '14b', 15, 16, 17):
        nuclei, patches, edges, adjacency = (pd.read_csv(folder/f'{stage}_{k}.csv')
                                            for k in ('nuclei', 'patches', 'edges', 'adjacency'))
        pd.testing.assert_frame_equal(nuclei[inputs.columns], inputs)
        assert nuclei.cell_id.is_unique and nuclei.source_row.is_unique
        assert nuclei.valid.equals(nuclei.containing_patch >= 0)
        assert nuclei.surface_move_um[nuclei.valid].between(0., evidence['max_shift_um'] + 1.e-5).all()
        assert patches.geometry_valid.all() and edges.valid.all()
        assert edges.edge_id.is_unique and patches.cell_id.is_unique
        assert (edges.cell_a != edges.cell_b).all() and len(adjacency) == len(edges)
        assert set(patches.cell_id) == set(edges.cell_a) | set(edges.cell_b)
        assert patches.inside_count.sum() == nuclei.valid.sum()
        assert patches.flagged_inside.sum() == nuclei.second_layer_flag.sum()
        with np.load(folder/f'{stage}.npz') as z:
            cycles = {int(c): t for c,t in json.loads(str(z['cycles'])).items()}
            vertices = dict(zip(z['corner_ids'], z['corners']))
            assert np.isfinite(z['segments']).all() and (z['segment_faces'] >= 0).all()
        if stage == 14:
            baseline, original = nuclei, vertices
            euler = len(vertices)-len(edges)+len(patches)
            continue
        assert len(vertices)-len(edges)+len(patches) == euler
        if stage == '14b':
            initial, coords = cycles, vertices
            assert len(vertices) == len(original) + 2*len(splits)
            np.testing.assert_array_equal([vertices[k] for k in original], list(original.values()))
            pd.testing.assert_frame_equal(nuclei[list('xyz')],baseline[list('xyz')])
            assert (nuclei.assigned_patch < 0).all()
            parents = dict(zip(splits.child, splits.parent))
            pd.testing.assert_series_equal(nuclei.containing_patch.replace(parents),
                                           baseline.containing_patch)
            children = patches[patches.cell_id.isin(set(splits.parent) | set(splits.child))]
            assert len(children) == 2*len(splits)
            assert children.degree_ok.all() and (children.ordinary_inside > 0).all()
            continue
        if stage == 15 or stage == 16:
            assert cycles == initial
        matched = nuclei[nuclei.assigned_patch >= 0]
        assert matched.assigned_patch.is_unique and matched.containing_patch.equals(matched.assigned_patch)
        ids = matched.set_index('assigned_patch').cell_id
        for suffix in 'ab':
            assert adjacency['cell_'+suffix].map(ids).equals(adjacency['nucleus_'+suffix])
        assert patches.cell_id.map(ids).equals(patches.nucleus_id)
        assert patches.vacant.sum() == len(patches)-len(matched)
        current = matched[matched.protected].set_index('cell_id').assigned_patch.to_dict()
        if locked is None:
            locked = current
        assert current == locked
        for cell in current.values():
            assert cycles[cell] == initial[cell]
            np.testing.assert_allclose([vertices[k] for k in cycles[cell]],
                                       [coords[k] for k in cycles[cell]], atol=1.e-7, rtol=0.)
    h = pd.concat([pd.read_csv(folder/f'{k}_history.csv') for k in (16,17)])
    np.testing.assert_allclose(h.before.iloc[1:], h.total.iloc[:-1], atol=1.e-6)
    assert (h.before+1.e-6 >= h.total).all()
    logs = pd.read_csv(folder/'17_proposals.csv')
    accepted = logs.loc[logs.accepted.astype(bool)]
    assert (accepted.gain >= info['parameters']['min_gain']).all()
    return dict(organoid=info['name'], rows=len(inputs), early_splits=len(splits), locked=len(locked), passes=int(h.iteration.max()),
                tried=len(logs), accepted=len(accepted), energy_start=h.before.iloc[0], energy_end=h.total.iloc[-1])


def crowding_review(sources, reviewed):
    """Compare actual memberships for each supplied ID and all other split parents."""
    rows = []
    for name, info in sources.items():
        folder = Path(info['crowding_folder'])
        before = pd.read_csv(Path(info['folder'])/'17_nuclei.csv')
        after = pd.read_csv(folder/'18_nuclei.csv')
        log = pd.read_csv(folder/'18_proposals.csv')
        if 'review_folder' in info:
            folder19 = Path(info['review_folder'])
            after = pd.read_csv(folder19/'19_nuclei.csv')
            late = pd.read_csv(folder19/'19_splits.csv')
            earlier = log[log.accepted.astype(bool)]
            late['root'] = late.parent.replace(dict(zip(earlier.child, earlier.root)))
            log = pd.concat([log, late], ignore_index=True)
        cuts = log[log.accepted.astype(bool)]
        lookup = pd.Index(before.cell_id)
        selected = [lookup.get_loc(f'{name}_{i}') for i in reviewed.get(name, [])]
        parents = before.containing_patch.iloc[selected]
        other = before[before.containing_patch.isin(set(cuts.root)-set(parents))]
        for i in selected + other.drop_duplicates('containing_patch').index.tolist():
            parent = before.containing_patch.iat[i]
            members = (before.containing_patch == parent) & before.valid
            children = after.containing_patch[members].value_counts()
            walls = cuts[cuts.root == parent]
            assert len(children) == len(walls)+1
            rest = log[(log.root == parent) & ~log.accepted.astype(bool)
                       & ~log.parent.isin(walls.parent)]
            rows.append(dict(organoid=name, row=i, cell_id=before.cell_id.iat[i], listed=i in selected,
                             parent=parent, before=int(members.sum()),
                             flagged=int(before.second_layer_flag[members].sum()),
                             split=len(children)>1, children=len(children),
                             max_inside=int(children.max()), counts='/'.join(map(str, sorted(children, reverse=True))),
                             weak_dividers=int((~walls.supported.astype(bool)).sum()),
                             after=after.containing_patch.iat[i], assigned=after.assigned_patch.iat[i],
                             remaining='' if children.max() == 1 else ' | '.join(rest.reason.unique())))
    return pd.DataFrame(rows)


if __name__ == '__main__':
    for record in fit.manifest('bcat_joint_fit')['records'].values():
        print(check_stages(record), flush=True)
        print(initial_comparison(record).to_string(index=False), flush=True)
