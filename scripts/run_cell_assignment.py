"""Monolayer assignment on the final notebook 40 polygon network."""
import argparse
from dataclasses import replace
from time import perf_counter

import numpy as np
import pandas as pd

import run_bcat_repairs as repairs
from run_cell_apical import folder,io,NAMES,network
from organograph.segmentation import monolayer as mono


def inputs(name,rule='likely'):
    root = io.sources(name,io.selected(name))['14'][0]
    table = pd.read_csv(repairs.OUT/name/'40/checked/nuclei.csv',float_precision='round_trip')
    prior = io.basal(name,io.selected(name),'balanced')
    original = prior['nuclei']
    np.testing.assert_array_equal(original[['source_row','cell_id']],table[['source_row','cell_id']])
    np.testing.assert_allclose(original[['image_x_um','image_y_um','image_z_um']],
                               table[['nucleus_x','nucleus_y','nucleus_z']],atol=1.e-6)
    table['previous_owner'] = table.assigned_patch
    roles,partner = mono.layer_roles(table,prior['pairs'],rule=rule)
    table['partner_id'] = np.where(partner>=0,table.cell_id.to_numpy()[partner],'')
    table['role'] = roles
    table['prior_depth_flag'] = original.second_layer_flag
    table['deferred_distance_um'] = np.where(table.valid,np.nan,original.projection_um)
    with np.load(root/'evidence.npz') as z:
        cloud = z['cloud']
    return table,cloud,roles


def stats(t,npatches):
    keep = t.assigned_patch.ge(0)
    moved = t.shift_um.gt(0)
    return dict(patches=npatches,measured=keep.sum(),artificial_needed=npatches-keep.sum(),
                ordinary_excess=t.status.eq('excess').sum(),deep_excess=t.status.eq('deep excess').sum(),
                paired=t.status.eq('paired out').sum(),unprojected=t.status.eq('unprojected').sum(),
                deep_kept=(keep&t.second_layer_flag).sum(),moved=moved.sum(),over3=t.shift_um.gt(3).sum(),
                mean_move=t.shift_um[moved].mean(),max_move=t.shift_um.max(),signal=t.crossing_cost.sum(),
                total_move=t.shift_um.sum(),hops2=t.hops.eq(2).sum())


def survey(name):
    start = perf_counter()
    root = folder(name,'assignment','sweep')
    net = repairs.restore(name,'checked')
    t,cloud,roles = inputs(name)
    options = mono.Candidates(net,t,cloud,roles)
    print(name,'initialized',perf_counter()-start)
    p = mono.Matching()
    policies = dict(resident=p,local3=replace(p,max_shift=3),conservative=replace(p,value=6.,move_cost=1.),
                  preferred=p,strong=replace(p,value=13.,deep_value=4.),
                  flexible=replace(p,value=15.,deep_value=6.,move_cost=.4),
                  two=replace(p,two_hops=True),naive=replace(p,signal_cost=0.,move_cost=0.4))
    records = []
    for key,settings in policies.items():
        begin = perf_counter()
        result = options.solve(settings,local=key=='resident')
        duration = perf_counter()-begin
        result.to_csv(root/(key+'.csv'),index=False)
        records.append(dict(name=name,run=key,**stats(result,len(net.cells)),seconds=duration))
    df = pd.DataFrame(records)
    print(df.round(2).to_string(index=False))
    df.to_csv(root/'scores.csv',index=False)


MID = mono.Matching(value=13.,deep_value=4.5,move_cost=.56)
LIMITS = mono.ReviewThresholds(.18,.44,.215,.28,permissive_merge=True)
POLICIES = {
    'balanced':(replace(MID,value=14.,deep_value=4.25,move_cost=.52,column_cost=.32),
                replace(LIMITS,support=.205,coverage=.48,daughter_ratio=.29)),
    'moderate':(MID,LIMITS),
    'column':(replace(MID,column_cost=.68),LIMITS),
    'axis':(replace(MID,column_cost=1.6),LIMITS),
    'liberal':(replace(MID,column_cost=.68),mono.ReviewThresholds(.145,.36,.25,.23,permissive_merge=True)),
    'base':(mono.Matching(value=13.,deep_value=4.),mono.ReviewThresholds()),
    'sensitive':(mono.Matching(value=13.,deep_value=4.),mono.ReviewThresholds(.16,.38,.215,.27)),
    'fewer_moves':(mono.Matching(),mono.ReviewThresholds(.16,.38,.215,.27)),
    'flexible':(mono.Matching(value=15.,deep_value=6.,move_cost=.4),mono.ReviewThresholds(.16,.38,.215,.27)),
}


def review(name,policies,*,edit_only=None):
    from run_cell_apical import Ridges
    start = perf_counter()
    score = Ridges(name,'basal')
    source = repairs.restore(name,'checked')
    t,cloud,roles = inputs(name)
    field = repairs.rc.field(name)
    options = mono.Candidates(source,t,cloud,roles)
    if any(POLICIES[key][0].column_cost for key in policies):
        from run_cell_shape import sheets
        options.columns(*sheets(name))
    for key in policies:
        root = folder(name,'assignment',key)
        motion,threshold = POLICIES[key]
        def save(net,t,tag,log):
            t,index = mono.locate(net,t)
            dst = folder(name,'assignment',key,tag)
            seg = network(dst,net)
            t.to_csv(dst/'nuclei.csv',index=False)
            log.to_csv(dst/'proposals.csv',index=False)
            row = dict(name=name,run=key,step=tag,edits=int(log.accepted.sum()) if len(log) else 0,
                       **stats(t,len(net.cells)),**score.score(seg),seconds=perf_counter()-start)
            print(row,flush=True)
            return t,row
        shuffled = options.solve(motion)
        shuffled.to_csv(root/'shuffle.csv',index=False)
        if edit_only and key!=edit_only:
            continue
        net,split,log = mono.divide(source,shuffled,options,field,threshold)
        split,row1 = save(net,split,'split',log)
        net,merged,log = mono.consolidate(net,split,field,threshold)
        merged,row2 = save(net,merged,'merged',log)
        pd.DataFrame([row1,row2]).to_csv(root/'scores.csv',index=False)


def finalize(name,policy='balanced',*,vacancy=mono.VacancyPolicy()):
    """Save assignments, measured history, vacancies and synthetic surface endpoints."""
    from run_cell_apical import OUT,Ridges
    import json
    selected = OUT/name/'assignment'/policy
    root = selected/'merged'
    net = repairs.rc.study.fit.restore(root/'model.npz',repairs.OUT/name/'fine/partition.npz',
                                       repairs.rc.fit.shape(name,'basal'))
    repairs.rc.study.set_metric(net,name)
    net.evidence = repairs.rc.field(name,clip=True)
    net = repairs.rc.study.load_curves(net,root/'curves.npz')
    t = pd.read_csv(root/'nuclei.csv',float_precision='round_trip')
    ref = pd.read_csv(repairs.OUT/name/'40/checked/nuclei.csv',float_precision='round_trip')
    np.testing.assert_array_equal(t.cell_id,ref.cell_id)
    t[['previous_x','previous_y','previous_z']] = ref[list('xyz')]
    t['shuffle_patch'] = pd.read_csv(selected/'shuffle.csv').assigned_patch
    t['split_patch'] = pd.read_csv(selected/'split/nuclei.csv').assigned_patch
    net,zones,edges = mono.resolve_vacancies(net,t,repairs.rc.field(name),
                                              Ridges(name,'basal').alignment,vacancy)
    eligible = zones.loc[zones.eligible,'patch_id']
    audit,patches = mono.complete(net,t,name,eligible=eligible)
    zones.to_csv(selected/'vacancies.csv',index=False)
    edges.to_csv(selected/'vacancy_edges.csv',index=False)
    patches['absorbed'] = 0
    patches['strong_merge'] = False
    if len(edges):
        merged = edges[edges.accepted].groupby('neighbor')
        patches['absorbed'] = patches.patch_id.map(merged.size()).fillna(0).astype(int)
        patches['strong_merge'] = patches.patch_id.isin(merged.strong_edge.any().loc[lambda x:x].index)
    active = audit[audit.active].sort_values('assigned_patch').copy()
    patches['vacant'] = False
    patches['occupancy'] = 1
    patches['artificial'] = active.artificial.values
    patches['cell_id'] = active.cell_id.values
    patches['source_row'] = active.source_row.values
    patches['status'] = active.status.values
    patches['clearance_um'] = active.clearance_um.values
    # Compare pre-edit owners, since split daughter IDs differ between trials.
    controls = []
    for trial in POLICIES:
        path = selected.parent/trial/'shuffle.csv'
        if path.exists():
            u = pd.read_csv(path)
            np.testing.assert_array_equal(t.cell_id,u.cell_id)
            controls.append(u.assigned_patch.to_numpy()==t.shuffle_patch.to_numpy())
    audit.loc[~audit.artificial,'shuffle_agreement'] = np.mean(controls,axis=0)
    active = audit[audit.active].sort_values('assigned_patch')
    patches['shuffle_agreement'] = active.shuffle_agreement.values
    dst = folder(name,'final')
    network(dst,net)
    patches.to_csv(dst/'patches.csv',index=False)
    audit.to_csv(dst/'audit.csv',index=False)
    active.to_csv(dst/'nuclei.csv',index=False)
    meta = dict(name=name,policy=policy,vacancy=vars(vacancy),absorbed=int(patches.absorbed.sum()),
                controls=len(controls),point_count=len(t),
                measured=int((~active.artificial).sum()),artificial=int(active.artificial.sum()),
                excluded=int((~audit.active).sum()),moved=int(audit.moved.sum()),
                pairs=int(audit.role.eq('deeper partner').sum()),cells=len(patches))
    print(meta)
    (dst/'settings.json').write_text(json.dumps(meta,indent=2))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['survey','all','tune','final',*POLICIES])
    parser.add_argument('name',choices=NAMES)
    args = parser.parse_args()
    if args.stage=='final':
        finalize(args.name)
    elif args.stage=='survey':
        survey(args.name)
    elif args.stage=='tune':
        review(args.name,['moderate','column','axis','liberal'])
    else:
        review(args.name,POLICIES if args.stage=='all' else [args.stage])
