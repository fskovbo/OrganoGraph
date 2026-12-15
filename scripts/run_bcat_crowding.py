"""Stage 18. Revisit residual crowding at the saved stage 17 positions."""
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
import pandas as pd

import run_bcat_joint_fit as fit
from organograph.segmentation import joint_crowding as crowding, joint_fit as joint
from organograph.segmentation.joint_evidence import Evidence


def run_one(info, parameters=None, force=False):
    p = parameters or crowding.CrowdingParameters()
    name = info['name']
    src = Path(info['folder'])
    evidence = Path(info['evidence'])
    obs = fit.manifest('bcat_nucleus_motion')['records'][name]['observations']
    key = dict(parameters=asdict(p), files=fit.fingerprint([
        __file__, crowding.__file__, src/'17_network.npz', src/'17_nuclei.csv',
        evidence, evidence.with_suffix('.csv'), obs]))
    folder = src/('crowding_'+fit.digest(key))
    folder.mkdir(exist_ok=True)
    metadata = folder/'result.json'
    result = dict(info, crowding_folder=str(folder), crowding_parameters=key['parameters'])
    if metadata.exists() and not force:
        return result

    net = fit.restore(src/'17_network.npz', info['partition'], fit.inputs(name)['mesh'])
    with np.load(evidence) as data:
        ev = Evidence(pd.read_csv(evidence.with_suffix('.csv')), data['cloud'])
    original = pd.read_csv(src/'17_nuclei.csv')
    np.testing.assert_array_equal(ev.table.cell_id, original.cell_id)
    old = original.containing_patch.to_numpy()
    positions = original[['x', 'y', 'z']].to_numpy()
    model, owner, log = crowding.refine(net, old, positions, ev.flag, original.projection_um.to_numpy(), p)

    joint.validate_geometry(model)
    index = joint.validated_index(model)
    np.testing.assert_array_equal(index.locate(positions)[0], owner)
    matched = crowding.match_children(model, ev, original, owner, joint.JointParameters(**info['parameters']))
    locked = set(original.assigned_patch[original.protected])
    edited = set(log.loc[log.accepted, 'parent']) | set(log.loc[log.accepted, 'child'])
    with np.load(obs) as data:
        metrics = fit.checkpoint(folder, 18, model, index, ev, matched, locked, data['contrast'], edited)
    fit.save_network(model, folder/'18_network.npz')
    log.to_csv(folder/'18_proposals.csv', index=False)
    pd.DataFrame([dict(metrics, organoid=name)]).to_csv(folder/'18_summary.csv', index=False)
    check(result)
    metadata.write_text(json.dumps(key, indent=2))
    print(name, int(log.accepted.sum()), 'dividers added,', metrics['multiple'], 'crowded patches remain')
    return result


def check(info):
    """Audit fixed endpoints, lineage, parent memberships and exported assignments."""
    src, folder = Path(info['folder']), Path(info['crowding_folder'])
    before = pd.read_csv(src/'17_nuclei.csv')
    after = pd.read_csv(folder/'18_nuclei.csv')
    patches = pd.read_csv(folder/'18_patches.csv').set_index('cell_id')
    log = pd.read_csv(folder/'18_proposals.csv').query('accepted')
    columns = ['cell_id', 'source_row', 'valid', 'second_layer_flag', 'protected', 'x', 'y', 'z']
    pd.testing.assert_frame_equal(before[columns], after[columns], atol=1.e-7, rtol=0.)
    roots = dict(zip(log.child, log.root))
    np.testing.assert_array_equal(after.containing_patch.replace(roots), before.containing_patch)
    unchanged = ~before.containing_patch.isin(log.root)
    np.testing.assert_array_equal(after.assigned_patch[unchanged], before.assigned_patch[unchanged])
    assert (after.assigned_patch[before.assigned_patch >= 0] >= 0).all()
    matched = after[after.assigned_patch >= 0]
    assert matched.assigned_patch.is_unique and matched.containing_patch.equals(matched.assigned_patch)
    assert patches.loc[list(set(log.child) | set(log.root)), 'inside_count'].ge(1).all()
    assert patches.geometry_valid.all() and len(patches) == len(pd.read_csv(src/'17_patches.csv'))+len(log)
    assert len(patches) == len(matched)+patches.vacant.sum()
    ids = matched.set_index('assigned_patch').cell_id
    adjacency = pd.read_csv(folder/'18_adjacency.csv')
    for side in 'ab':
        assert adjacency['cell_'+side].map(ids).equals(adjacency['nucleus_'+side])
    with np.load(src/'17.npz') as prev, np.load(folder/'18.npz') as new:
        corners = dict(zip(new['corner_ids'], new['corners']))
        np.testing.assert_array_equal([corners[k] for k in prev['corner_ids']], prev['corners'])
        assert len(corners) == len(prev['corner_ids'])+2*len(log)
    return dict(organoid=info['name'], split_parents=log.root.nunique(), dividers=len(log),
                assignments_added=len(matched)-int((before.assigned_patch >= 0).sum()),
                flagged_added=int(((before.assigned_patch < 0) & (after.assigned_patch >= 0) &
                                   after.second_layer_flag).sum()))


def run(sources, parameters=None, force=False):
    records = {name: run_one(info, parameters, force) for name, info in sources.items()}
    metrics = pd.concat([pd.read_csv(Path(v['crowding_folder'])/'18_summary.csv')
                         for v in records.values()], ignore_index=True)
    metrics.to_csv(fit.OUT/'18_comparison.csv', index=False)
    (fit.OUT/'18_manifest.json').write_text(json.dumps(dict(records=records), indent=2))
    return records, metrics


if __name__ == '__main__':
    run(fit.run()[0])
