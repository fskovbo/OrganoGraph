"""Stages 19 and 20. Automatic dividers and final direct vacancy moves."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

import run_bcat_joint_fit as fit
from organograph.segmentation import joint_crowding, joint_fit as joint, joint_review, nucleus_cascades
from organograph.segmentation.joint_evidence import Evidence


def run_one(info, max_shift_um=5., force=False):
    name = info['name']
    src = Path(info['crowding_folder'])
    evidence = Path(info['evidence'])
    obs = fit.manifest('bcat_nucleus_motion')['records'][name]['observations']
    key = dict(max_shift_um=max_shift_um, files=fit.fingerprint([
        __file__, joint_review.__file__, nucleus_cascades.__file__, src/'18_network.npz',
        src/'18_nuclei.csv', evidence, evidence.with_suffix('.csv'), obs]))
    folder = src/('review_'+fit.digest(key))
    folder.mkdir(exist_ok=True)
    metadata = folder/'result.json'
    result = dict(info, review_folder=str(folder), max_shift_um=max_shift_um)
    if metadata.exists() and not force:
        return result

    net = fit.restore(src/'18_network.npz', info['partition'], fit.inputs(name)['mesh'])
    original = pd.read_csv(src/'18_nuclei.csv')
    with np.load(evidence) as data, np.load(obs) as signal:
        cloud, contrast = data['cloud'], signal['contrast']
    ev = Evidence(pd.read_csv(evidence.with_suffix('.csv')), cloud)
    model, owner, log = joint_review.split_elongated(net, original)
    log.to_csv(folder/'19_splits.csv', index=False)
    joint.validate_geometry(model)
    index = joint.validated_index(model)
    np.testing.assert_array_equal(index.locate(original[list('xyz')].to_numpy())[0], owner)
    matched = joint_crowding.match_children(model, ev, original, owner, joint.JointParameters(**info['parameters']))
    locked = set(original.assigned_patch[original.protected])
    edited = set(log.loc[log.accepted, 'parent']) | set(log.loc[log.accepted, 'child'])
    fit.save_network(model, folder/'19_network.npz')
    scores = [fit.checkpoint(folder, 19, model, index, ev, matched, locked, contrast, edited)]

    moves, proposals = joint_review.vacancy_moves(
        model, index, owner, matched.positions(ev), matched.owner, ev.flag, max_shift_um,
        contrast=model.evidence if hasattr(model.evidence,'sample_chart') else contrast)
    final, extended = joint_review.apply_moves(matched, ev, cloud, moves)
    scores.append(fit.checkpoint(folder, 20, model, index, extended, final, locked, contrast))
    endpoints = pd.read_csv(folder/'20_nuclei.csv')
    proposals['cell_id'] = proposals.row.map(original.cell_id)
    proposals['endpoint_contrast'] = proposals.row.map(endpoints.endpoint_contrast).where(proposals.reason == 'Selected')
    proposals['depth_um'] = proposals.row.map(original.projection_um)
    proposals['depth_ratio'] = proposals.row.map(original.depth_ratio)
    proposals.to_csv(folder/'20_moves.csv', index=False)
    np.savez_compressed(folder/'20_paths.npz', **{str(m.row): m.path for m in moves})
    pd.DataFrame(scores).assign(organoid=name).to_csv(folder/'review_summary.csv', index=False)
    print(check(result), flush=True)
    metadata.write_text(json.dumps(key, indent=2))
    return result


def check(info):
    """Check all saved moves against the original memberships, paths and final geometry."""
    folder = Path(info['review_folder'])
    old = pd.read_csv(Path(info['crowding_folder'])/'18_nuclei.csv')
    before, after = [pd.read_csv(folder/f'{k}_nuclei.csv') for k in (19, 20)]
    walls = pd.read_csv(folder/'19_splits.csv').query('accepted')
    chosen = pd.read_csv(folder/'20_moves.csv').query("reason == 'Selected'")
    cols = ['cell_id', 'source_row', 'second_layer_flag', 'valid', 'protected']
    pd.testing.assert_frame_equal(old[cols+list('xyz')], before[cols+list('xyz')])
    pd.testing.assert_frame_equal(before[cols], after[cols])
    roots = dict(zip(walls.child, walls.parent))
    np.testing.assert_array_equal(before.containing_patch.replace(roots), old.containing_patch)
    assert (before.assigned_patch[old.assigned_patch >= 0] >= 0).all()
    for c in set(walls.child) | set(walls.parent):
        assert (before.containing_patch == c).sum() == (before.assigned_patch == c).sum() == 1
    assert chosen.row.is_unique and chosen.target.is_unique
    unchanged = ~before.index.isin(chosen.row)
    fixed = ['assigned_patch', 'containing_patch', *'xyz']
    pd.testing.assert_frame_equal(before.loc[unchanged, fixed], after.loc[unchanged, fixed])
    edges = pd.read_csv(folder/'19_edges.csv')
    pd.testing.assert_frame_equal(edges, pd.read_csv(folder/'20_edges.csv'))
    neighbors = set(zip(edges.cell_a, edges.cell_b)) | set(zip(edges.cell_b, edges.cell_a))
    with np.load(folder/'20_paths.npz') as paths:
        for v in chosen.itertuples():
            i = v.row
            assert (v.source, v.target) in neighbors
            assert (before.containing_patch == v.source).sum() > 1
            assert (before.containing_patch != v.target).all()
            assert before.assigned_patch[i] < 0 and before.containing_patch[i] == v.source
            assert after.assigned_patch[i] == after.containing_patch[i] == v.target
            path = paths[str(i)]
            np.testing.assert_allclose(path[[0,-1]], [n.loc[i,list('xyz')].to_numpy(float)
                                                       for n in (before, after)])
            np.testing.assert_allclose(np.linalg.norm(np.diff(path, axis=0), axis=1).sum(), v.length_um)
            assert v.length_um <= info['max_shift_um'] + 1.e-7
    for stage, table in [(19, before), (20, after)]:
        matches = table[table.assigned_patch >= 0].set_index('assigned_patch').cell_id
        adj = pd.read_csv(folder/f'{stage}_adjacency.csv')
        for side in 'ab':
            assert adj['cell_'+side].map(matches).equals(adj['nucleus_'+side])
    return dict(organoid=info['name'], splits=len(walls), moves=len(chosen),
                flagged_moves=int(chosen.flagged.sum()), max_um=chosen.length_um.max())


def run(sources, max_shift_um=5., force=False):
    records = {name: run_one(info, max_shift_um, force) for name, info in sources.items()}
    metrics = pd.concat([pd.read_csv(Path(v['review_folder'])/'review_summary.csv')
                         for v in records.values()], ignore_index=True)
    metrics.to_csv(fit.OUT/'20_comparison.csv', index=False)
    (fit.OUT/'20_manifest.json').write_text(json.dumps(dict(records=records), indent=2))
    return records, metrics


if __name__ == '__main__':
    import run_bcat_crowding
    run(run_bcat_crowding.run(fit.run()[0])[0])
