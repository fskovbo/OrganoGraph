"""Notebook 29. Separate interventions, explicit settings, immutable reference results."""
from dataclasses import asdict
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import run_bcat_registered_surfaces as surfaces
from run_bcat_registered_basal import OUT, TRIAL
from organograph.projection.nucleus_registration import Registration
from organograph.segmentation.volume_conflicts import Review
from organograph.segmentation import volume_conflicts as volume

two, lat = surfaces.two, surfaces.lat
NAMES = tuple(lat.manifest('bcat_apical_routes/default')['records'])


def inputs(name):
    f = lat.files(name)
    cfg = lat.manifest('bcat_lateral/default')
    grid = lat.lateral.Parameters(**cfg['field'])
    with np.load(Path(cfg['records'][name]['field'])/'field.npz') as z:
        direction = z['direction']
    vol = two.volume(name)
    vol.update(labels=two.tifffile.memmap(f['labels'],mode='r'),label_id=int(name.split('_')[-1]))
    return vol,direction,grid


def settings(registration, review):
    return dict(registration=registration.metadata(), primary_cutoff_um=20.,
                review=asdict(review), disallow_synthetic_nuclei=True,
                note='All XYZ in µm. Translation applies only to original nucleus coordinates.')


def enrich(record, config):
    """Include the full transform and source IDs even in a standalone exported CSV."""
    b = record['basal']
    reg = record['registration']
    t = b['nuclei'].copy()
    raw = record['apical_before']['nuclei_xyz']
    source = record['basal_before']['nuclei']
    measured = source[['measured_x','measured_y','measured_z']].to_numpy() if reg.enabled else raw
    delta = np.asarray(reg.offset_xyz_um or (0.,0.,0.))
    np.testing.assert_allclose(measured+delta,raw,atol=1.e-6)
    for k,j in enumerate('xyz'):
        t['measured_'+j+'_um'] = measured[:,k]
        t['offset_'+j+'_um'] = delta[k]
        t['image_'+j+'_um'] = raw[:,k]
    t['registration_enabled'] = reg.enabled
    t['track_deep'] = config.track_deep
    t['use_volume'] = config.use_volume
    t['original_valid'] = source.original_valid if reg.enabled else source.valid
    t['deferred'] = ~source.valid
    if 'volume_flag' not in t:
        t['volume_flag'] = ''
    return dict(record,basal=dict(b,nuclei=t),config=config)


def check(before,after):
    a,b = before['basal']['nuclei'],after['basal']['nuclei']
    for k in ('cell_id','source_row','protected'):
        np.testing.assert_array_equal(a[k],b[k])
    assert (b.assigned_patch[a.assigned_patch>=0]>=0).all()
    np.testing.assert_array_equal(a.assigned_patch[a.protected],b.assigned_patch[a.protected])
    np.testing.assert_array_equal(a.second_layer_flag[a.valid],b.second_layer_flag[a.valid])
    np.testing.assert_allclose(a.loc[a.assigned_patch>=0,list('xyz')],b.loc[a.assigned_patch>=0,list('xyz')])
    mask = b.assigned_patch>=0
    assert b.assigned_patch[mask].is_unique
    np.testing.assert_array_equal(b.assigned_patch[mask],b.containing_patch[mask])
    np.testing.assert_array_equal(a.partner_id[a.partner_id.notna()],b.partner_id[a.partner_id.notna()])
    assert not b.cell_id.duplicated().any()
    assert not b.loc[~b.valid,list('xyz')].notna().any().any()
    selected = after['apical']['pairs'].query('best')
    assert len(set(selected.outer)|set(selected.inner))==len(selected)*2
    p = after['basal']['patches']
    np.testing.assert_array_equal(p.occupancy,p.patch_id.map(b.containing_patch.value_counts()).fillna(0))
    np.testing.assert_array_equal(p.vacant,~p.patch_id.isin(b.assigned_patch))
    return after


def review_record(name, record, config):
    b = record['basal']
    profile = settings(record['registration'],config)
    if not (config.track_deep or config.use_volume):
        return enrich(record,config)
    key = lat.key([profile,str(b['folder']),str(record['route_file'])],volume,volume.layers,
                  volume.tracker,volume.routes,volume.lateral,volume.joint_review,volume.splits)
    folder = OUT/name/('review_'+key)
    if not (folder/'network.npz').exists():
        print(name, profile['registration']['label'], '· deep tracking',config.track_deep,
              '· 3D arbitration',config.use_volume,flush=True)
        vol,direction,grid = inputs(name)
        with np.load(record['info']['partition']) as z:
            data, paths = volume.evaluate(record,vol,direction,grid,z['evidence'],z['quality'],config)
        folder.mkdir(exist_ok=True,parents=True)
        np.savez_compressed(folder/'paths.npz',**{str(k):x for k,x in paths.items()})
        (folder/'settings.json').write_text(json.dumps(profile,indent=2))
        two.save(folder,data,two.ARRAYS)
    updated = dict(b,**two.load(folder),folder=folder)
    updated.pop('_dots',None)
    updated['projected_xyz'] = updated['nuclei'][list('xyz')].to_numpy()
    a = dict(record['apical'],pairs=updated.pop('pairs'))
    return check(record,enrich(dict(record,basal=updated,apical=a),config))


def metrics(name,r):
    b = r['basal']
    t,p = b['nuclei'],b['patches']
    q = r['apical']['pairs']
    near = surfaces.basal.paths.near_edges(t.loc[t.valid,list('xyz')].to_numpy(),b['segments'])
    return dict(organoid=name, registration=r['registration'].enabled,deep=r['config'].track_deep,
                volume=r['config'].use_volume, nuclei=len(t), projected=int(t.valid.sum()),
                deferred=int(t.deferred.sum()), returned=int((t.deferred & t.valid).sum()),
                assigned=int((t.assigned_patch>=0).sum()), unassigned=int((t.assigned_patch<0).sum()),
                unpaired_extras=int(((t.assigned_patch<0)&t.valid&t.partner_id.isna()).sum()),
                near_edge=int(near.sum()),empty=int(p.occupancy.eq(0).sum()),vacant=int(p.vacant.sum()),
                multiple=int(p.occupancy.ge(2).sum()), pairs=int(q.best.sum()),likely=int(q.likely.sum()),
                lateral=int(t.method.eq('3D lateral divider').sum()),
                transfers=int(t.method.eq('3D vacancy transfer').sum()))



def run(registration=Registration(), review=Review(), *, names=NAMES, primary=None):
    """Run one configuration. Every experimental intervention is opt-in."""
    settings_used = settings(registration,review)
    print(registration.label, '· deferred tracking',review.track_deep,'· 3D review',review.use_volume)
    rows, records, sources = [], {}, {}
    for name in names:
        ref = (surfaces.primary(name,registration) if primary is None else primary[name])
        if ref['registration'] != registration:
            raise ValueError('Requested registration differs from the selected input')
        r = review_record(name,ref,review)
        rows.append(metrics(name,r))
        records[name] = r
        sources[name] = dict(basal=str(r['basal']['folder']), primary=str(ref['basal']['folder']),
                             stage20=ref['apical_before']['basal_source'], apical=str(r['apical']['folder']),
                             apical_paths=str(r['route_file']))
    token = surfaces.basal.fit.digest([settings_used, sources])
    out = OUT/('run_'+token)
    out.mkdir(parents=True,exist_ok=True)
    summary = pd.DataFrame(rows)
    summary.to_csv(out/'summary.csv',index=False)
    (out/'manifest.json').write_text(json.dumps(dict(settings_used,records=sources),indent=2))
    for side,key in [('basal','nuclei'),('basal','patches'),('apical','pairs'),
                     ('basal','sheets'),('basal','deep'),('basal','volume_splits'),('basal','volume_moves')]:
        frames = [r[side][key].assign(organoid=k) for k,r in records.items() if key in r[side]]
        if frames:
            present = [f for f in frames if len(f)] or frames[:1]
            merged = pd.concat(present,ignore_index=True)
            merged.to_csv(out/(key+'.csv'),index=False)
    return records,summary,out


def assignment_changes(configurations):
    """Compare ownership by measured cell ID. Polygon IDs are local to each fit."""
    reference = configurations[False,False,False]
    changes = []
    for (translated, deep, volume_enabled), records in configurations.items():
        for name, record in records.items():
            t = record['basal']['nuclei']
            original = reference[name]['basal']['nuclei'].set_index('cell_id', verify_integrity=True)
            before = original.loc[t.cell_id, 'assigned_patch'].to_numpy()
            after = t.assigned_patch.to_numpy()
            t['assignment_change'] = np.select(
                [(before<0) & (after>=0), (before>=0) & (after<0)], ['gained','lost'], default='')
            columns = ['cell_id','assignment_change','valid','assigned_patch','containing_patch',
                       'projection_um','method','second_layer_flag','layer_evidence','partner_id']
            changed = (before>=0) != (after>=0)
            changes.append(t.loc[changed,columns].assign(
                organoid=name, registration=translated, deep=deep, volume=volume_enabled,
                reference_patch=before[changed]))
    return pd.concat(changes,ignore_index=True)


def compare(registration, *, names=NAMES):
    """Isolate all three interventions, including each one on the unshifted data."""
    configurations, results, links = {}, [], {}
    for reg in ([Registration(),registration] if registration.enabled else [registration]):
        ref = {k:surfaces.primary(k,reg) for k in names}
        for deep,vol in ((False,False),(True,False),(False,True),(True,True)):
            key = (reg.enabled,deep,vol)
            config = Review(track_deep=deep,use_volume=vol)
            records,metrics_table,folder = run(reg,config,names=names,primary=ref)
            configurations[key] = records
            results.append(metrics_table)
            links[folder.name] = settings(reg,config)
    out = OUT/('comparison_'+surfaces.basal.fit.digest(links))
    out.mkdir(parents=True,exist_ok=True)
    summary = pd.concat(results,ignore_index=True)
    summary.to_csv(out/'summary.csv',index=False)
    assignment_changes(configurations).to_csv(out/'assignment_changes.csv',index=False)
    (out/'runs.json').write_text(json.dumps(links,indent=2))
    return configurations,summary,out


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--offset-xyz-um',type=float,nargs=3,metavar=('X','Y','Z'),
                        help='Translate measured nucleus coordinates only, in µm. Default OFF')
    parser.add_argument('--track-deep',action='store_true',help='Track deferred nuclei last')
    parser.add_argument('--use-volume',action='store_true',help='Enable local Bcat sheet and path tests')
    parser.add_argument('--compare',action='store_true',help='Run all combinations of the review switches')
    parser.add_argument('--organoid',nargs='+',choices=NAMES,default=NAMES)
    args = parser.parse_args()
    reg = Registration(args.offset_xyz_um)
    if args.compare:
        _, summary, folder = compare(reg,names=args.organoid)
    else:
        _, summary, folder = run(reg,Review(args.track_deep,args.use_volume),names=args.organoid)
    print(summary.to_string(index=False))
    print(folder)

