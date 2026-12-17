"""Small, reversible changes to a fitted network with per-proposal stability checks."""
from dataclasses import replace
from itertools import combinations
import networkx as nx
import numpy as np
import pandas as pd

from . import local_reconstruction as local, tissue_walls as walls
from .local_reconstruction import na, topo, poly


def pair_review(matching):
    """Retain the complete evidence table. Count only independent perturbations."""
    out = matching[matching.test.eq('reference')].copy().reset_index(drop=True)
    by_pair = matching.groupby(['outer','inner'])
    out['selection_rate'] = [by_pair.get_group((r.outer,r.inner)).best.mean() for r in out.itertuples()]
    out['likely_rate'] = [by_pair.get_group((r.outer,r.inner)).likely.mean() for r in out.itertuples()]
    out['likely'] &= out.likely_rate>=.8
    out['conflicting'] = out.best & out.verdict.eq('Continuous lateral')
    return out


def _exchanges(net,c):
    """Try one and two consecutive T1 swaps. The second shares a junction with the first."""
    def order(n,edges):
        def priority(e):
            stats = n.edge_stats(e)
            return stats['support']+stats['length']/10
        return sorted(edges,key=priority)[:2]
    for e in order(net,topo.cycle_edges(net.cells[c])):
        try:
            alt,new = topo.t1(net,e)
        except ValueError:
            continue
        yield alt,1
        adjacent = [k for k in alt.edges() if k!=new and set(k)&set(new)]
        for k in order(alt,adjacent):
            try:
                trial,_ = topo.t1(alt,k)
                yield trial,2
            except ValueError:
                continue


def _intersect(net,c,region,wall):
    """Intersect the tracked tangent with this patch, retaining the two mesh sites."""
    chart = region.chart
    center = (np.array([wall.basal_x,wall.basal_y,wall.basal_z])-chart.origin)@chart.basis
    vec = np.array([wall.basal_tx,wall.basal_ty,wall.basal_tz])@chart.basis
    cycle = net.cells[c]
    points = np.array([net.xyz[k] for k in cycle])
    dist = ((points-chart.origin)@chart.basis-center)@[-vec[1],vec[0]]
    hit = np.flatnonzero((dist>0)!=(np.roll(dist,-1)>0))
    if len(hit)!=2 or min(np.diff(hit)[0],len(cycle)-np.diff(hit)[0])<2:
        return
    uv = (points-chart.origin)@chart.basis
    pos = []
    for i in hit:
        j = (i+1)%len(cycle)
        t = np.clip(dist[i]/(dist[i]-dist[j]),.12,.88)
        pos.append(uv[i]*(1-t)+uv[j]*t)
    return int(hit[0]),int(hit[1]),chart.lift(np.array(pos))


def _rim(net,cells):
    return {e for e in local._local_edges(net,cells) if not cells.issuperset(net.edges()[e])}


def _balanced(net,c,q,ids):
    p = replace(q.p,trials=2)
    yield from (args for args,_ in local._cuts(net,c,q.xyz[ids],q.flags[ids],q.depth[ids],
                                              net.area_targets[c],p))


def _recuts(q,c):
    """Pool a vacancy and its crowded neighbor and replace their common side."""
    net = q.net
    for edge in topo.cycle_edges(net.cells[c]):
        other, = set(net.edges()[edge])-{c}
        ids = np.flatnonzero(q.owner==other)
        if len(ids)<2 or q.protected[ids].any():
            continue
        try:
            merged = local.absorb(net,edge,other)
            for cut in _balanced(merged,other,q,ids):
                trial,info = poly.split_proposal(merged,other,*cut)
                child = info['cell_b']
                if child!=c:
                    for attr in ('cells','cell_normals','source_cells','area_targets'):
                        values = getattr(trial,attr)
                        values[c] = values.pop(child)
                incumbent = np.flatnonzero(q.assigned==other)
                if len(incumbent) and na.PatchRegion(trial,c).contains(q.xyz[incumbent])[0]:
                    trial.cells[other],trial.cells[c] = trial.cells[c],trial.cells[other]
                group,_ = poly._affected(net,trial)
                if 3<=len(group)<=6:
                    yield trial,group,0,None
        except ValueError:
            continue


def _proposals(q,c,ids,evidence,divide):
    """Keep proposals local including any neighboring cycles affected by a new junction."""
    net = q.net
    if not divide:
        yield from _recuts(q,c)
    for variant,swaps in [(net,0),*_exchanges(net,c)]:
        touched,_ = poly._affected(net,variant)
        if len(touched)>6 or c not in variant.cells:
            continue
        if swaps and c in touched:
            yield variant,touched,swaps,None
        if not divide or len(touched)>5:
            continue
        try:
            region = na.PatchRegion(variant,c)
            cut,prominence,coverage = local._ridge_cut(variant,c,q.xyz[ids],region,.35)
            candidates = [cut] if prominence>.01 and coverage>=.30 else []
            candidates.extend(_balanced(variant,c,q,ids))
            for row in evidence:
                if row.basal_status=='Interior' and row.basal_score>=.3:
                    candidates.append(_intersect(variant,c,region,row))
        except ValueError:
            continue
        for args in candidates:
            if args is None:
                continue
            try:
                trial,info = poly.split_proposal(variant,c,*args)
                group,_ = poly._affected(net,trial)
                group.remove(info['cell_b'])
                if 3<=len(group)<=6:
                    yield trial,group,swaps,info
            except ValueError:
                continue


def _edge_evidence(net,edge,field):
    chart = net.chart_for_edge(edge)
    line = np.array([net.xyz[j] for j in edge])
    uv = (line-chart.origin)@chart.basis
    prominence,coverage = local._ridge_profile(chart,field,uv[None])
    return float(prominence[0]),float(coverage[0])


def _distance(net,edge,row):
    a,b = (net.xyz[k] for k in edge)
    d = b-a
    t = np.array([row.basal_tx,row.basal_ty,row.basal_tz])
    x = np.array([row.basal_x,row.basal_y,row.basal_z])-a
    return (np.linalg.norm(x-d*np.clip(x@d/max(d@d,1.e-8),0.,1.)),
            abs(d@t)/max(np.linalg.norm(d),1.e-8))


def _tracking(net,edge,rows):
    best = 0.
    for r in rows:
        if r.verdict=='Transverse' or r.basal_status!='Interior':
            continue
        gap,cosine = _distance(net,edge,r)
        if gap<=1.8 and cosine>=.65:
            best = max(best,(.4+.6*r.basal_score)*cosine*np.exp(-.24*gap**2)
                       *(1. if r.verdict=='Continuous lateral' else .65))
    return best


def _options(q,c,rows,scale):
    ids = np.flatnonzero(q.owner==c)
    open_ids = [i for i in ids if q.assigned[i]<0 and not q.deferred[i]
                and not q.protected[i] and i not in q.partners]
    if len(ids)<2 or not open_ids or q.protected[ids].any():
        return False,'Protected, paired or deferred'
    if any(r.verdict=='Continuous lateral' and r.basal_status=='Existing edge' for r in rows) and len(ids)==2:
        return False,'Trace reaches existing edge'
    lateral = any(r.basal_status=='Interior' and (r.sheet=='lateral' or r.verdict=='Continuous lateral')
                  for r in rows)
    if not lateral and not (scale>=1.15 and max(q._evidence(ids).values(),default=0)>0):
        return False,'Insufficient independent evidence'
    if scale<.72:
        return False,'Very small even after adjustment'
    return True,'Search'


def _assignment(q,net,group,c,info,xyz,links):
    """Recompute containment for the full group. Preserve assigned owners and measured locations."""
    changed = local._members(net,group,xyz,q.owner,group)
    owner = q.owner.copy()
    for patch,(_,ids) in changed.items():
        owner[ids] = patch
    moved = np.flatnonzero(owner!=q.owner)
    if (q.assigned[moved]>=0).any() or q.protected[moved].any():
        raise ValueError('Existing owner would change')
    if not len(moved) or any(i in links or q.deferred[i] for i in moved):
        raise ValueError('No eligible recovery')
    if info is not None:
        child = info['cell_b']
        # The measured owner must retain the parent ID, whichever side of the cut it occupies.
        if set(moved)-set(changed[child][1]) or not (q.owner[moved]==c).all():
            raise ValueError('Split would redistribute another polygon')
        if not len(changed[c][1]):
            raise ValueError('Empty parent')
    else:
        child = c
        if (owner[moved]!=child).any() or c in q.assigned:
            raise ValueError('No vacant destination')
    if len(moved)!=1 or len(changed[child][1])!=1:
        raise ValueError('Ambiguous replacement')
    i = int(moved[0])
    if changed[child][0].boundary_distance(xyz[i])[0]<.35:
        raise ValueError('Too close to the new edge')
    return owner,child,i


def _fit_candidate(q,source,c,seed,cells,swaps,info,xyz,rows,links,before):
    trial = seed.clone()
    trial.p,trial.evidence,trial.basal_excess = source.p,source.evidence,source.basal_excess
    group = set(cells)
    if info is not None:
        group.add(info['cell_b'])
    if _rim(source,cells)!=_rim(trial,group):
        raise ValueError('Perimeter changed')
    trial = local._fit(trial,group,xyz,q.owner,group,steps=(.45,.25))
    if info is not None:
        child = info['cell_b']
        incumbent = np.flatnonzero(q.assigned==c)
        if len(incumbent)!=1:
            raise ValueError('No parent owner')
        if na.PatchRegion(trial,child).contains(xyz[incumbent])[0]:
            trial.cells[c],trial.cells[child] = trial.cells[child],trial.cells[c]
    owner,child,i = _assignment(q,trial,group,c,info,xyz,links)
    for k in group:
        shape = trial.cell_shape(k)
        if k not in (child,c) and trial.cell_shape(k)['cost']<=source.cell_shape(k)['cost']+.2:
            continue
        if (shape['area']<max(10.,.30*trial.area_targets[k]) or shape['shape_index']>4.65
                or len(trial.cells[k])>8 or local.crowd._aspect(trial,k)>2.65):
            raise ValueError('Implausible child or neighbor')
    benefit = before-local._score(trial,group)-.55*swaps
    support = coverage = strength = 0.
    if info is not None:
        wall = info['new_edge']
        shared = [r for r in rows if i in (r.i,r.j) and owner[r.i]!=owner[r.j]]
        if any(r.verdict=='Transverse' for r in shared):
            raise ValueError('Contradicts stack')
        support,coverage = _edge_evidence(trial,wall,source.basal_excess)
        strength = _tracking(trial,wall,shared)
        shape = source.cell_shape(c)
        regular = (5<=shape['sides']<=7 and shape['shape_index']<=3.95 and
                   local.crowd._aspect(source,c)<=1.55)
        visible = any(q._separate(r.i,r.j) for r in shared)
        if (support<.025 or coverage<.4) and (regular or strength<.5 or not visible):
            raise ValueError('No sustained basal ridge')
        if strength<.25 and not (support>=.06 and coverage>=.60 and visible):
            raise ValueError('Trace and cut disagree')
        if q.flags[i] and strength<.45 and not visible:
            raise ValueError('Unsupported deep owner')
        benefit += 4.*strength+2.*coverage+min(.9,5.*support)+float(visible)-1.5
    else:
        fresh = set(trial.edges())-set(source.edges())
        coverage = np.mean([trial.edge_stats(e)['support'] for e in fresh])
        if coverage<.55 or benefit<1. or q.flags[i]:
            raise ValueError('Weak replacement geometry')
    return dict(trial=trial,owner=owner,child=child,extra=i,gain=benefit,coverage=coverage,
                prominence=support,tracking=strength,swaps=swaps)


def _variant(q,paths,key):
    delta,trim,weight = walls.TESTS[key]
    base = q.net.clone()
    base.p = replace(base.p,geometry_weight=base.p.geometry_weight*weight)
    if trim:
        diff = paths['shifts'][int(trim>0)]
        if hasattr(base.evidence,'sample_chart'):
            from .refined_evidence import PerturbedEvidence
            base.evidence = PerturbedEvidence(base.evidence,diff,True)
            base.basal_excess = PerturbedEvidence(base.basal_excess,diff,False)
        else:
            base.evidence = (base.evidence+diff).clip(0,1)
            base.basal_excess = base.basal_excess+diff
    # Linearized projection of a small translation into the local tangent planes.
    normals = np.array([base.cell_normals[k] if k in base.cells else np.zeros(3) for k in q.owner])
    xyz = q.xyz.copy()
    if any(delta):
        import igl
        valid = q.t.valid.to_numpy()
        surf = base.geometry.surface
        shifted = q.xyz+delta-(normals@delta)[:,None]*normals
        xyz[valid] = igl.point_mesh_squared_distance(shifted[valid],surf.v,surf.f.astype(np.int64))[2]
    return base,xyz


def _label(occupied,ratio,sides,support,weakest,weak_ridge,nearby,shape):
    if occupied:
        return 'Projected occupant, no owner'
    if ratio<.68 and weakest<.45 and weak_ridge and (sides<=5 or ratio<.50):
        return 'Possible fragment'
    if nearby and (weakest<.52 or shape>4.18 or sides<=4) and weak_ridge:
        return 'Check shared boundary'
    if support>=.68 and .65<=ratio<=1.65 and 5<=sides<=7 and shape<=4.2:
        return 'Possible missing nucleus'
    return 'Ambiguous'


def vacancies(q,paths):
    """Diagnoses only. Neither discard measured nuclei nor manufacture missing owners."""
    rows = []
    graph = nx.Graph()
    graph.add_edges_from(q.net.edges().values())
    excess = set(q.owner[(q.assigned<0)&q.t.valid.to_numpy()])-{-1}
    cases = sorted(q.net.cells.keys()-set(q.assigned))
    views = {k:_variant(q,paths,k)[0] for k in ('reference','shallower','deeper')}
    for c in cases:
        adj = nx.single_source_shortest_path_length(graph,c,cutoff=2)
        near = sorted(excess&adj.keys()-{c},key=lambda k:(adj[k],k))
        sides = topo.cycle_edges(q.net.cells[c])
        shape = q.net.cell_shape(c)
        ratio = shape['area']/q.net.area_targets[c]
        for key,net in views.items():
            stats = [net.edge_stats(e) for e in sides]
            k = np.argmin([r['support'] for r in stats])
            weakest = stats[k]['support']
            support = np.average([r['support'] for r in stats],weights=[r['length'] for r in stats])
            prom,cov = _edge_evidence(net,sides[k],net.basal_excess)
            neighbor = next(j for j in net.edges()[sides[k]] if j!=c)
            label = _label(c in q.owner,ratio,len(sides),support,weakest,prom<.025 and cov<.4,
                           bool(near),shape['shape_index'])
            rows.append(dict(parent=c,test=key,category=label,sides=len(sides),area_ratio=ratio,
                             support=support,weakest=weakest,neighbor=neighbor,prominence=prom,
                             nearest=near[0] if near else -1,hops=adj[near[0]] if near else -1))
    return pd.DataFrame(rows)


def _signature(net,group,extra):
    return (extra,tuple(sorted(tuple(sorted(pair)) for pair in net.edges().values()
                               if set(pair)<=group)))


def _search(q,c,rows,paths,matching,divide):
    """Refit each topology against an independently relaxed no-change configuration."""
    ids = np.flatnonzero(q.owner==c)
    seeds = [p for p in _proposals(q,c,ids,rows['reference'],divide)
             if (p[3] is not None)==divide]
    audit,results = [],{}
    for key in walls.TESTS:
        base,xyz = _variant(q,paths,key)
        source_key = key if key in rows else 'reference'
        pairs = matching[matching.test.eq(source_key)&matching.best]
        links = set(pairs.outer)|set(pairs.inner)
        memo = {}
        for j,(seed,cells,swaps,info) in enumerate(seeds):
            line = dict(parent=c,test=key,proposal=j,swaps=swaps,group_size=len(cells),
                        group=','.join(map(str,sorted(cells))),winner=False,gain=np.nan,extra=-1,
                        tracking=np.nan,coverage=np.nan,prominence=np.nan,reason='No gain')
            audit.append(line)
            try:
                signature = tuple(sorted(cells))
                if signature not in memo:
                    memo[signature] = local._reference(base,cells,xyz,q.owner)
                fit = _fit_candidate(q,base,c,seed,cells,swaps,info,xyz,rows[source_key],
                                     links,memo[signature])
                line.update({k:fit[k] for k in ('gain','extra','coverage','prominence','tracking')})
                line['reason'] = 'Scored'
            except ValueError as exc:
                line['reason'] = str(exc)
                continue
            if np.isfinite(fit['gain']) and fit['gain']>=1. and (key not in results or
                                                              fit['gain']>results[key]['gain']):
                fit.update(index=len(audit)-1,signature=_signature(fit['trial'],cells|{fit['child']},fit['extra']))
                results[key] = fit
        if key in results:
            audit[results[key]['index']]['winner'] = True
    if 'reference' not in results:
        return None,audit
    win = results['reference']
    for key,fit in results.items():
        audit[fit['index']]['agrees'] = fit['signature']==win['signature']
    win['stability'] = sum(f['signature']==win['signature'] for f in results.values())/len(walls.TESTS)
    return win,audit


def reconstruct(q,evidence,matching,areas,paths):
    """Process disjoint edits. Stability is the frequency of the same adjacencies and owner."""
    q.pairs = pair_review(matching)
    q.partners = {}
    for pair in q.pairs[q.pairs.best].itertuples():
        q.partners[pair.outer] = pair.inner
        q.partners[pair.inner] = pair.outer
    q.net.area_targets.update(dict(zip(areas.patch,areas.expected)))
    grouped = {k:list(df.itertuples()) for k,df in evidence[evidence.patch>=0].groupby(['patch','test'])}
    decisions,proposals = [],[]
    cases = list(q.targets)+sorted(q.net.cells.keys()-set(q.assigned))
    frozen = set()
    for c in cases:
        rows = {k:grouped.get((c,k),[]) for k in evidence.test.unique()}
        divide = c in q.targets
        ratio = q.net.cell_shape(c)['area']/q.net.area_targets[c]
        case = dict(parent=c,kind='Split' if divide else 'Reconnect',area_ratio=ratio,accepted=False,
                    alternatives=0,stability=np.nan,child=-1,extra=-1,gain=np.nan,reason='No nearby surplus')
        decisions.append(case)
        if c in frozen:
            case.update(reason='Overlaps accepted fit')
            continue
        if divide:
            search,case['reason'] = _options(q,c,rows['reference'],ratio)
            if not search:
                continue
        elif c in q.owner or not any((q.owner==k).sum()>1 for k in local.ring(q.net,c)):
            continue
        win,log = _search(q,c,rows,paths,matching,divide)
        proposals.extend(log)
        case.update(alternatives=sum(r['test']=='reference' for r in log),
                    winning_runs=sum(r['winner'] for r in log),reason='No eligible improvement')
        if win is None:
            continue
        case.update({k:win[k] for k in ('gain','stability','extra','child','swaps','coverage','tracking')})
        if win['stability']<.8:
            case.update(reason='Sensitive to perturbation')
            continue
        touched,_ = poly._affected(q.net,win['trial'])
        if touched&frozen:
            case.update(reason='Overlaps accepted fit')
            continue
        frozen.update(touched)
        q.net,q.owner = win['trial'],win['owner']
        i = win['extra']
        q.assigned[i] = win['child']
        q.t.loc[i,['method','recovered']] = ['Joint tissue '+case['kind'].lower(),True]
        case.update(accepted=True,reason='Stable improvement')
    return pd.DataFrame(decisions),pd.DataFrame(proposals)


def challenge(base,rec,evidence,matching,paths,count=3):
    """Hide a shared side on a copy. No original endpoints enter the local fit."""
    from . import reconstruction_validation as validation
    rows = []
    eligible = validation._eligible(base)
    ref = evidence[(evidence.test=='reference')&(evidence.patch==-2)]
    edge_table = rec['basal']['edges'].set_index('edge_id')
    for row in ref.itertuples():
        e = edge_table.loc[row.control_edge]
        c,d = int(e.cell_a),int(e.cell_b)
        if c not in eligible or d not in eligible:
            continue
        i,j = eligible[c],eligible[d]
        edge = tuple(sorted((int(e.corner_a),int(e.corner_b))))
        q = validation._copy(base)
        # Recompute endpoint classification against the corrupted contour.
        try:
            validation._remove(q,edge,c,d,i,j)
        except ValueError:
            continue
        q.net.area_targets[c] = q.targets[c]
        cases = {}
        for r in evidence[(evidence.i==row.i)&(evidence.j==row.j)&(evidence.patch==-2)].itertuples():
            status = 'Weak or interrupted'
            if r.basal_score>=.22:
                status = 'Interior'
                for side in topo.cycle_edges(q.net.cells[c]):
                    gap,cosine = _distance(q.net,side,r)
                    if gap<1.25 and cosine>.72:
                        status = 'Existing edge'
                        break
            cases[r.test] = [r._replace(basal_status=status)]
        win,log = _search(q,c,cases,paths,matching,True)
        error = np.nan
        if win:
            hidden = na._edge_sites(base.net,edge,np.linspace(0,1,25))
            error = validation._distance(win['trial'],c,win['child'],hidden)
        rows.append(dict(parent=c,removed=d,proposal=win is not None,edge_error_um=error,
                         stability=win['stability'] if win else 0.,repeats=len({k['test'] for k in log}),
                         recovered=bool(win and win['stability']>=.8 and error<=1.5 and win['extra']==j)))
        if len(rows)>=count:
            break
    return pd.DataFrame(rows)


def replay(before,after,evidence,paths):
    """Repeat notebook 30's accepted cuts and intact-outline vetoes from the unedited mesh."""
    from . import reconstruction_validation as validation
    base = local.Review(before)
    final = local.restore(after)
    log = []
    edits = after['basal']['edits']
    for original in edits[edits.accepted|edits.reason.str.startswith('Intact outline')].itertuples():
        c = original.parent
        for key in walls.TESTS:
            q = validation._copy(base)
            q.net,xyz = _variant(q,paths,key)
            moving = q.owner==c
            q.xyz[moving] = xyz[moving]
            for row in evidence[(evidence.test==key)&(evidence.patch==c)].itertuples():
                q.sheets[row.i,row.j] = row
            trial = q.split(c)
            error = np.nan
            same = not original.accepted and not trial['accepted']
            if original.accepted and trial['accepted']:
                wall = next(e for e,cs in final.edges().items() if set(cs)=={c,original.child})
                error = validation._distance(q.net,c,trial['child'],
                                             na._edge_sites(final,wall,np.linspace(0,1,25)))
                same = trial['new_owner']==original.new_owner and error<=1.5
            log.append(dict(parent=c,test=key,original_split=original.accepted,
                            split=trial['accepted'],edge_error_um=error,agrees=same,
                            coverage=trial['wall_coverage'],reason=trial['reason']))
    return pd.DataFrame(log)

