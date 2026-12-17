"""Score edits at physical locations defined on the notebook 39 basal fit."""
import numpy as np
import pandas as pd
import inspect_bcat_contours as baseline

NAMES = baseline.NAMES
previous = baseline.previous
OUT = baseline.OUT
result = baseline.result
# Review metadata only. The fitter never sees the location IDs.
FLAGS = {
    '61': {
        'missing': '460 491 419 903 289 97 787 717 523 366 910 861 347 874 825 597 863 430 591 883 363 902 828',
        'extra': '322/853 500/900 267/850 850/912 79/661 387/855 475/897 852/935 736/746 918/926 423/866 266/542',
        'placement': '122/534 460/768 680/873 258/694 463/674 333/567 797/934 464/911 347/448 448/579 440/736 392/681 286/547',
    },
    '31': {
        'missing': '1070 947 692 960 704 611 339 231 715 334 28 192 993 627 752',
        'extra': '651/1069 472/1052 556/184 284/919 488/855 57/1074 550/958 934/958 823/899 592/820',
        'placement': '218/1069 303/984 674/1018 1068/626 707/702 563/928 649/621 916/1015 339/865 397/654 662/842 575/211 398/662 798/117 212/823 49/864',
        'region': '924',
    },
    '25': {'control':'169 72 254'},
}


def reference(name):
    return baseline.result(name,*baseline.PREFERRED)


def cameras(name):
    r = reference(name)
    e = r['edges']
    seg = r['segments']
    pair = e[['cell_a','cell_b']].to_numpy()
    rows = []
    for kind, labels in FLAGS[name[-2:]].items():
        for label in labels.split():
            ids = list(map(int,label.split('/')))
            mask = np.isin(pair,ids).sum(1)==len(ids)
            complete = mask.any()
            if not complete:
                # The supplied A06_31 575/211 has only 211 in the reference.
                present = [k for k in ids if k in pair]
                if len(present)!=1:
                    raise ValueError(f'No unique anchor for {label}')
                mask = (pair==present[0]).any(1)
            sides = e.edge_id[mask].to_numpy()
            line = seg[np.isin(r['segment_edge'],sides)]
            length = np.linalg.norm(line[:,1]-line[:,0],axis=1)
            center = np.average(line.mean(1),axis=0,weights=length)
            rows.append(dict(kind=kind,location=label,complete=complete,edge=sides[0] if len(ids)>1 and complete else -1,
                             length=length.sum(),radius=15 if kind=='region' else 5 if len(ids)>1 and complete else 8,
                             **dict(zip('xyz',center))))
    return pd.DataFrame(rows)

def causes(name):
    """Replay the notebook 39 divider tests on its last straight geometry.

    This is a counterfactual for late edits. The actual history of the ID or
    interface comes from the ordered checkpoints.
    """
    import run_bcat_contours as rc
    from organograph.segmentation import membrane_repair as mr
    bc = rc.contours
    net = rc.resume(name,'fine','ends')
    field = rc.field(name)
    scale = mr._typical(net)
    r = reference(name)
    edges = r['edges'].set_index('edge_id')
    p = r['patches'].set_index('patch_id')
    steps = ['initial','pair1','pair2','size','exchange','confirmed','recheck']
    stages = {}
    for step in steps:
        e = pd.read_csv(OUT/name/'fine'/step/'edges.csv')
        stages[step] = {tuple(sorted(x)) for x in e[['cell_a','cell_b']].to_numpy()}

    def describe(c):
        area = p.at[c,'area']
        ratio = area/scale[c]
        proposals = list(bc._dividers(net,c,field,True))
        reasons = []
        for trial,change in proposals:
            child = change['cell_b']
            edge = change['new_edge']
            length,support,coverage = bc._wall(trial,edge,field)
            cells = {k for k in trial.cells if net.cells.get(k)!=trial.cells[k]}
            old,new = set(net.edges()),set(trial.edges())
            gain = bc._energy(net,cells,old-new,field)-bc._energy(trial,cells,new-old,field)
            small = min(trial.cell_shape(k)['area'] for k in (c,child))
            reason = 'passes on final geometry'
            if ratio<.72 and len(net.cells[c])<7:
                reason = 'area and degree gate'
            elif support<.55:
                reason = 'support below 0.55'
            elif length<2.8 or coverage<(.80 if ratio<1.16 else .62):
                reason = 'short or intermittent'
            elif small<max(10.,.30*scale[c]):
                reason = 'small daughter'
            elif not np.isfinite(gain) or gain<=.35:
                reason = 'geometry cost'
            reasons.append((reason=='passes on final geometry',support,coverage,gain,reason))
        _,score,cov,g,reason = max(reasons,default=(False,np.nan,np.nan,np.nan,'no admissible straight cut'))
        return dict(ratio=ratio,proposals=len(proposals),old_score=score,old_coverage=cov,
                    old_gain=g,diagnosis=reason)

    rows = []
    for v in cameras(name).itertuples():
        ids = tuple(sorted(map(int,v.location.split('/'))))
        seen = [s for s,pairs in stages.items() if ids in pairs or
                len(ids)==1 and any(ids[0] in pair for pair in pairs)]
        row = dict(location=v.location,kind=v.kind,first=seen[0] if seen else 'absent',
                   projected=p.reindex(ids).occupancy.sum(),area=p.reindex(ids).area.sum())
        if v.kind=='missing':
            row.update(describe(ids[0]))
        elif v.edge>=0:
            e = tuple(edges.loc[v.edge,['corner_a','corner_b']].astype(int))
            length,score,cov = bc._wall(net,e,field)
            degree = sum(len(net.cells[c]) for c in ids)-4
            if length<=2.25:
                reason = 'too short for pair review'
            elif score>=.47 or cov>=.72:
                reason = 'old wall treated as supported'
            elif v.kind=='extra':
                reason = 'union above seven sides' if degree>7 else 'weak wall retained'
            else:
                reason = 'weak divider remained after pair review'
            row.update(old_score=score,old_coverage=cov,union_sides=degree,diagnosis=reason)
        else:
            row['diagnosis'] = 'only 211 present' if not v.complete else 'surrounding network'
        rows.append(row)
    return pd.DataFrame(rows)

BASE = baseline.PREFERRED
PREFERRED = ('40','checked')
VARIANTS = {
    '40 · Recommended':PREFERRED,
    '39 · Reference':BASE,
    '40 · Bcat only, splits':('40','signal1'),
    '40 · Bcat only, pair review':('40','signal2'),
    '40 · With projection evidence':('40','first2'),
    '40 · Pairs before splits':('40','reverse2'),
    '40 · Spline fit':('40','spline'),
    '40 · Flexible splines':('40','flex'),
    '40 · Stiffer splines':('40','firm'),
    '40 · Wider search':('40','aligned'),
    '40 · Guarded splits':('40','guard1'),
    '40 · Guarded pair review':('40','guard2'),
    '40 · Joint alignment':('40','regular'),
    '40 · Second review and alignment':('40','repeated'),
    '40 · Faint wall review before smoothing':('40','sensitive'),
}
TRIALS = [BASE]+[('40',s) for s in (
    'signal1','signal2','first1','first2','reverse1','reverse2','spline','flex','firm',
    'wide1','wide2','aligned','guard1','guard2','regular','retry','repeated','sensitive','checked')]


def _edge_data(rec):
    from organograph.segmentation.curvature_validation import dense
    seg = rec['segments']
    x,w,i = dense(seg,step=.12)
    tangent = seg[:,1]-seg[:,0]
    tangent /= np.maximum(np.linalg.norm(tangent,axis=1,keepdims=True),1.e-10)
    ids = rec['segment_edge'][i]
    lengths = np.bincount(ids,weights=w)
    distance = w.cumsum()-np.r_[0.,lengths.cumsum()][ids]-.5*w
    return x,w,tangent[i],ids,np.minimum(distance,lengths[ids]-distance)


def summarize(name):
    """Use old physical locations even after local patch identifiers change."""
    from scipy.spatial import cKDTree
    check = baseline.RidgeCheck(name)
    check.camera = cameras(name)
    out = OUT/name/'40'
    old = reference(name)
    ref = old['nuclei']
    x0,w0,u0,idx0,dist0 = _edge_data(old)
    scores,rows,changes = [],[],[]
    for v,step in TRIALS:
        rec = result(name,v,step)
        t = rec['nuclei']
        np.testing.assert_array_equal(t[['cell_id','source_row','second_layer_flag']],
                                      ref[['cell_id','source_row','second_layer_flag']])
        np.testing.assert_equal(t[['ref_x','ref_y','ref_z']].to_numpy(),
                                ref[['ref_x','ref_y','ref_z']].to_numpy())
        keep = t.assigned_patch>=0
        if not t.assigned_patch[keep].is_unique or not t.containing_patch[keep].equals(t.assigned_patch[keep]):
            raise ValueError(f'Inconsistent assignments for {name} {step}')
        local = check.evaluate(rec['segments']).assign(variant=v,step=step,organoid=name)
        scores.append(local)
        x,w,u,idx,dist = _edge_data(rec)
        d,i = check.tree.query(x)
        hit = (d<=.5)&(abs(np.sum(u*check.axis[i],1))>.866)
        core = dist>1.
        stats = previous.stats(rec)
        stats.update(acute=baseline.acute(rec),core_cross=np.average(hit[core],weights=w[core]))
        rows.append(dict(**stats,**local.iloc[0].to_dict()))
        tree = cKDTree(x)
        for loc in check.camera.itertuples():
            row = dict(step=step,location=loc.location)
            if loc.edge>=0:
                mask = (idx0==loc.edge)&(dist0>min(.85,.18*loc.length))
                d,i = tree.query(x0[mask])
                similarity = abs(np.sum(u0[mask]*u[i],1))
                row.update(retained=np.average((d<.50)&(similarity>.866),weights=w0[mask]),
                           median_shift=np.median(d))
            if loc.kind=='missing':
                # Keep the original group's projected XYZ fixed. Count regions
                # at those same points using the pre-matching containment test.
                residents = ref.initial_patch==int(loc.location)
                owners = t.loc[residents,'initial_patch']
                row.update(fixed_points=len(owners),distinct_regions=owners[owners>=0].nunique())
            changes.append(row)
    summary = pd.DataFrame(rows)
    summary.to_csv(out/'summary.csv',index=False)
    score = pd.concat(scores,ignore_index=True)
    score.to_csv(out/'scores.csv',index=False)
    history = pd.DataFrame(changes).merge(score,on=['step','location'],validate='one_to_one')
    history.to_csv(out/'history.csv',index=False)
    return summary


def report(name,stage=None):
    out = OUT/name/'40'
    stage = stage or PREFERRED[1]
    x = pd.read_csv(out/'history.csv',dtype={'location':str})
    before = x.loc[x.step==BASE[1],['location','aligned']].rename(columns={'aligned':'before'})
    now = x.loc[x.step==stage].rename(columns={'aligned':'after'})
    diag = pd.read_csv(out/'causes.csv',dtype={'location':str})
    if (out/'replay.csv').is_file():
        diag = diag.merge(pd.read_csv(out/'replay.csv',dtype={'location':str}),
                          on='location',validate='one_to_one')
    rows = diag.merge(before,on='location').merge(now,on='location')
    if stage==PREFERRED[1]:
        rows = rows.merge(decisions(name),on='location',validate='one_to_one')
        # A local edit can erase a neighboring ID. Locate the first physical
        # change on the recommended branch, even for these indirect cases.
        if 'retained' in x:
            branch = x[x.step.isin(['guard1','guard2','regular','sensitive','checked'])]
            changed = branch[(branch.retained<.25) | (branch.distinct_regions>=2)]
            first = changed.drop_duplicates('location').set_index('location').step
            rows['first_change'] = rows.location.map(first)
    rows['change_pp'] = 100*(rows.after-rows.before)
    return rows

def replay(name):
    """Trace the last split and pair passes and verify the original checkpoints."""
    import json
    import run_bcat_contours as rc
    field = rc.field(name)
    split, pair = {}, {}
    net = rc.resume(name,'fine','exchange')

    def check(trial,step):
        with np.load(OUT/name/'fine'/step/'model.npz') as z:
            expected = json.loads(str(z['meta']))['cells']
            assert {int(k):tuple(ring) for k,ring in expected.items()}==trial.cells
            np.testing.assert_allclose(z['xyz'],[trial.xyz[k] for k in z['ids']],atol=1.e-7,rtol=0.)
    trial,_ = rc.contours.resolve_size(net,field,min_support=.55,revisit=True,trace=split)
    check(trial,'confirmed')
    net = rc.resume(name,'fine','confirmed')
    trial,_ = rc.contours.repartition(net,field,gain=.90,balanced=True,trace=pair)
    check(trial,'recheck')
    r = reference(name)
    edges = r['edges'].set_index('edge_id')
    notes = []
    for view in cameras(name).itertuples():
        row = dict(location=view.location)
        if view.kind=='missing':
            state = split.get(int(view.location),dict(reason='formed after split review'))
            why = state['reason']
            if why=='support or coverage':
                why = 'support below 0.55' if state['best']<.55 else 'coverage or length'
        elif view.edge>=0:
            e = tuple(edges.loc[view.edge,['corner_a','corner_b']].astype(int))
            state = pair.get(e,dict(reason='new edge in final pair pass'))
            why = state['reason']
            if why=='geometry or gain':
                why = ('invalid geometry' if not np.isfinite(state['best']) else
                       'gain below 0.90' if state['best']<=.90 else 'geometry veto')
        else:
            state = {}
            why = 'area review' if view.complete else 'only 211 present'
        best = state.get('best',np.nan)
        notes.append(dict(**row,gate=why,attempts=state.get('tested'),blocked=state.get('locked'),
                          best_split_support=best if view.kind=='missing' and np.isfinite(best) else np.nan,
                          best_pair_gain=best if view.edge>=0 and np.isfinite(best) else np.nan))
    return pd.DataFrame(notes)


def decisions(name):
    """Trace direct edits only, avoiding patch IDs that change after a merge."""
    out = OUT/name/'40'
    edges = reference(name)['edges'].set_index('edge_id')
    initial = pd.read_csv(out/'guard1/decisions.csv')
    initial = initial.loc[initial.level==0].set_index('a')
    pairs = []
    for step in ('guard2','sensitive'):
        frame = pd.read_csv(out/step/'decisions.csv')
        pairs.append({(int(row.u),int(row.v)):row.reason
                      for row in frame.loc[frame.kind=='pair'].itertuples()})
    rows = []
    for view in cameras(name).itertuples():
        row = dict(location=view.location)
        if view.kind=='missing':
            decision = initial.loc[int(view.location)]
            row.update(first_edit=decision.reason,rank=decision['rank'],threshold=decision.threshold,
                       separation=decision.separation,triangle=decision.triangle)
        elif view.edge>=0:
            corners = tuple(edges.loc[view.edge,['corner_a','corner_b']].astype(int))
            row.update(first_edit=pairs[0].get(corners),late_edit=pairs[1].get(corners))
        rows.append(row)
    return pd.DataFrame(rows)


def export():
    """Export all requested locations in the original order, including the unmatched ID."""
    tables = [report(n) for n in NAMES[1:]]
    frame = pd.concat(tables,ignore_index=True)
    core = ['organoid','kind','location','first','gate','attempts','blocked','best_split_support',
            'best_pair_gain','first_edit','late_edit','first_change','projected','fixed_points','distinct_regions',
            'retained','median_shift','before','after','change_pp']
    frame = frame[core+[c for c in frame.columns if c not in core]]
    frame = frame.rename(columns={'diagnosis':'test_on_final_straight_geometry'})
    frame.to_csv(OUT/'repairs.csv',index=False)
    return frame


def convergence(name):
    """Check the final iteration cap against a longer fit from identical starting curves."""
    from scipy.spatial import cKDTree
    from organograph.segmentation.membrane_splines import Splines
    import run_bcat_repairs as run
    model = Splines(run.restore(name,'sensitive'),run.rc.field(name))
    fit = model.solve(stiffness=.36,anchor=.071,steps=160)
    net,frozen = model.lift(fit.x)
    segments = np.concatenate([net.edge_line(e)[0] for e in net.edges()])
    original = result(name,*PREFERRED)['segments']
    check = baseline.RidgeCheck(name)
    distance,_ = cKDTree(original.mean(1)).query(segments.mean(1))
    row = dict(organoid=name,iterations=fit.nit,converged=fit.success,objective=fit.fun,
               frozen=len(frozen),aligned_checked=check.evaluate(original,local=False).iloc[0].aligned,
               aligned_extended=check.evaluate(segments,local=False).iloc[0].aligned,
               median_displacement=np.median(distance),p99=np.quantile(distance,.99),max_distance=distance.max())
    pd.DataFrame([row]).to_csv(OUT/name/'40/convergence.csv',index=False)


if __name__=='__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-geometry',action='store_true',help='Check the saved segments with libigl')
    parser.add_argument('--atlas',action='store_true',help='Render the two PDF comparisons')
    parser.add_argument('--replay',action='store_true',help='Replay the reference decisions')
    parser.add_argument('--score',action='store_true',help='Recompute all checkpoint summaries')
    parser.add_argument('--convergence',action='store_true',help='Test a longer final spline fit')
    args = parser.parse_args()
    for name in NAMES:
        folder = OUT/name/'40'
        if args.score:
            summarize(name)
            causes(name).to_csv(folder/'causes.csv',index=False)
        if args.convergence:
            convergence(name)
        if args.check_geometry:
            baseline.geometry_check(name,folder=folder)
        if 'control' in FLAGS[name[-2:]]:
            continue
        if args.replay:
            replay(name).to_csv(folder/'replay.csv',index=False)
        if args.atlas:
            import sys
            from organograph.plotting import contour_review
            contour_review.repair_atlas(sys.modules[__name__],name,folder/'views.pdf')
    export()
