"""Membrane-only topology revision using local surface frames and depth evidence."""
import numpy as np
import pandas as pd

from . import (bcat_polygons as poly, joint_topology as topo, nucleus_assignment as na,
               saddle_refinement as saddle, reconstruction_validation as validation)


def context(net,c):
    """Estimate expected area from other polygons and get an independent local frame."""
    hood = {j for e in topo.cycle_edges(net.cells[c]) for j in net.edges()[e] if j!=c}
    target = np.median([net.cell_shape(k)['area'] for k in hood])
    metric = net.shape_metric
    center = np.mean([net.xyz[j] for j in net.cells[c]],0)
    vid = metric.tree.query(center)[1]
    d = metric.field['direction'][vid]
    stretch = metric.ratio[vid]
    return pd.DataFrame([dict(target=target,stretch=stretch,dx=d[0],dy=d[1],dz=d[2])],index=[c])


def dividers(net,c,field,extra=False):
    """Compare shape priors on the same dense chord bank. Depth 6.5–8 µm is excluded."""
    geom = context(net,c)
    bank = saddle.proposals(net,c,geom,field,step=.56)
    if bank is None:
        return None
    small,adjusted,plain = np.array([row[3:] for row in bank['cuts']]).T
    n = len(net.cells[c])
    degree = np.array([j-i+2 for i,j,*_ in bank['cuts']])
    sides = np.maximum(5-degree,0)**2 + np.maximum(5-(n+4-degree),0)**2
    distance = bank['clearance']
    response = bank['rise']+.19*bank['cov']+.06*bank['signal']
    optimized = response[:,0]
    multi = .6*optimized+.4*response[:,1:].mean(1)
    penalty = .012*sides+.08*np.maximum(0.,1.4-distance)
    penalty += .10*np.maximum(0.,1.-small/(.5*geom.at[c,'target']))
    feasible = bank['inside'] & (distance>.8) & (small>=max(7.,.20*geom.at[c,'target']))
    # A weak directional preference lets strong ordinary cells stay compact.
    # Also test endpoint evidence to avoid a short chord hugging one old side.
    length = np.linalg.norm(bank['ends'][:,1]-bank['ends'][:,0],axis=1)
    ends = saddle._sample(bank['chart'],bank['uv'],field)
    junction = np.nan_to_num(ends[:,:,0]).clip(0,1).min(1)
    hybrid = .75*optimized+.25*multi-.030*(.75*plain+.25*adjusted)
    scores = {'shape':-.14*plain, 'ordinary':optimized-.035*plain,
              'directional':optimized-.035*adjusted, 'depth':multi-.035*adjusted,
              'hybrid':hybrid, 'junction':hybrid+.090*junction+.01*np.minimum(length,8.),
              'signal':optimized-.012*adjusted, 'regular':hybrid-.035*plain}
    if extra:
        # A lost wall often combines two neighboring sides. Prefer cuts through
        # a long span and check the predicted angles on each side of the junction.
        xy = np.array([net.xyz[j] for j in net.cells[c]])
        frame = saddle._coords(net,c,geom,.55)
        chords = (bank['ends'][:,1]-bank['ends'][:,0])@frame
        sides_xy = (np.roll(xy,-1,axis=0)-xy)@frame
        ab = np.asarray([r[:2] for r in bank['cuts']])
        axis = sides_xy[ab]
        span = np.linalg.norm(axis,axis=2)
        size = np.sqrt(.5*net.cell_shape(c)['area']*2/(3*np.sqrt(3)))
        relative = np.linalg.norm(chords,axis=1)/max(.1,size)
        alignment = np.sum(saddle.walls.unit(axis)*saddle.walls.unit(chords)[:,None],axis=-1)
        shift = (bank['ends']-xy[ab])@frame
        fraction = np.linalg.norm(shift,axis=2)/span.clip(.01)
        shape = np.maximum(0.,relative-1.10)**2
        shape += .60*np.mean(alignment**2,axis=1)+.90*np.mean((fraction-.5)**2,axis=1)
        shape += .45*np.mean(np.maximum(0.,1.4-span/size)**2,axis=1)
        scores.update(short=scores['regular']-.08*shape,
                      centered=scores['regular']-.27*shape,
                      prior=-.12*plain-.27*shape)
    rank = {method:np.where(feasible,v-penalty,-np.inf) for method,v in scores.items()}
    return bank,rank


def insert(net,c,bank,idx):
    i,j = bank['cuts'][idx][:2]
    edges = topo.cycle_edges(net.cells[c])
    trial,info = poly.split_proposal(net,c,i,j,bank['ends'][idx])
    for edge,k in zip([edges[i],edges[j]],info['new_corners']):
        na._subdivide_curve(net,trial,edge,k)
    affected,_ = poly._affected(net,trial)
    topo._feasible(trial,affected)
    local = {e for a in affected if a in trial.cells for e in topo.cycle_edges(trial.cells[a])}
    if poly.crossing_edges(trial,local):
        raise ValueError('Intersection')
    for cell in affected & trial.cells.keys():
        na.PatchRegion(trial,cell)
    return trial,info['cell_b']


def dimmed(net,edge,field,strength):
    """Attenuate a stripe across the interior of a known side on a private copy."""
    truth = na._edge_sites(net,edge,np.linspace(0.,1.,51))
    vertices = net.geometry.surface.v
    axis = truth[-1]-truth[0]
    center = truth.mean(0)
    region = net.shape_metric.tree.query_ball_point(center,.65*np.linalg.norm(axis)+3.)
    region = np.asarray(region,int)
    x = vertices[region]
    t = ((x-truth[0])@axis)/(axis@axis)
    dist = np.linalg.norm(x[:,None]-truth,axis=-1).min(1)
    flank = (dist>1.3)&(dist<2.35)&(t>.1)&(t<.9)
    baseline = np.nanmedian(field[region[flank]],0) if flank.sum()>3 else np.zeros(field.shape[1])
    baseline = np.nan_to_num(baseline).clip(0,.35)
    mask = np.clip(np.minimum(t,1.-t)/.16,0,1)*np.clip((1.45-dist)/.70,0,1)
    data = field.copy()
    data[region] -= (1.-strength)*mask[:,None]*np.maximum(data[region]-baseline,0.)
    return data


def challenge(net, field, K, *, seed=127, count=60, strength=1., extra=False):
    """Hide a known shared wall, suppress both junctions, predict then measure distance."""
    rng = np.random.default_rng(seed)
    pool = []
    for edge,cs in net.edges().items():
        if not all(5<=len(net.cells[c])<=7 for c in cs):
            continue
        st = net.edge_stats(edge)
        if st['length']<2.6 or st['support']<.70:
            continue
        vid = net.shape_metric.tree.query(np.mean([net.xyz[j] for j in edge],0))[1]
        pool.append((edge,K[vid]))
    rng.shuffle(pool)
    pool.sort(key=lambda t:t[1]>=-.001)
    rows = []
    selected = 0
    for edge,curvature in pool:
        if curvature<-.001 and selected>=count//2:
            continue
        try:
            trial,detail = poly.merge_proposal(net,edge)
            c = detail['cell_a']
            if not trial.cell_shape(c)['valid']:
                continue
            image = field if strength==1. else dimmed(net,edge,field,strength)
            candidates = dividers(trial,c,image,extra)
        except ValueError:
            continue
        selected += 1
        methods = (('short','centered','prior') if extra else
                   ('shape','ordinary','directional','depth','hybrid','junction','signal','regular'))
        for method in methods:
            row = dict(i=edge[0], j=edge[1], K=curvature, method=method, error_um=np.nan,
                       hit=False, score=np.nan, coverage=np.nan)
            rows.append(row)
            if candidates is None:
                continue
            bank,rank = candidates
            k = rank[method].argmax()
            if not np.isfinite(rank[method][k]):
                continue
            row.update(score=rank[method][k],coverage=bank['cov'][k,0])
            if method=='regular':
                row.update({a:b for a,b in proposal_row(trial,c,field,candidates).items() if a!='K'})
            try:
                new,child = insert(trial,c,bank,k)
                truth = na._edge_sites(net,edge,np.linspace(0,1,25))
                error = validation._distance(new,c,child,truth)
                row.update(error_um=error,hit=bool(error<=1.5))
            except ValueError:
                continue
        if selected>=count:
            break
    return pd.DataFrame(rows)


def proposal_row(net,c,field,bank_rank=None):
    """Measure evidence for the best internal divider without any owner information."""
    shape = net.cell_shape(c)
    metric = net.shape_metric
    vid = metric.tree.query(np.mean([net.xyz[j] for j in net.cells[c]],0))[1]
    target = context(net,c).at[c,'target']
    row = dict(patch=c, K=metric.field['k'][vid].prod(), sides=len(net.cells[c]),
               support=np.mean([net.edge_stats(e)['support'] for e in topo.cycle_edges(net.cells[c])]),
               size=shape['area']/target,q=shape['shape_index'],score=-np.inf)
    choice = dividers(net,c,field) if bank_rank is None else bank_rank
    if choice is None:
        return row
    bank,rank = choice
    i = rank['regular'].argmax()
    if not np.isfinite(rank['regular'][i]):
        return row
    # Compare endpoint locations chosen with and without the stronger compactness prior.
    ends = bank['ends'][i]
    def distance(k):
        xy = bank['ends'][rank[k].argmax()]
        return min(np.linalg.norm(xy[a]-ends,axis=1).mean() for a in ([0,1],[1,0]))
    row.update(score=rank['regular'][i],coverage=bank['cov'][i,0],rise=bank['rise'][i,0],
               depth_rise=np.median(bank['rise'][i,1:]), depth_coverage=np.median(bank['cov'][i,1:]),
               clearance=bank['clearance'][i],smaller=bank['cuts'][i][3]/target,
               difference=distance('ordinary'),depth_difference=distance('depth'),
               length=np.linalg.norm(ends[1]-ends[0]))
    return row


def survey(net,field):
    rows = []
    for c in sorted(net.cells):
        try:
            rows.append(proposal_row(net,c,field))
        except poly.ChartError as exc:
            rows.append(dict(patch=c,reason=str(exc),score=-np.inf))
    return pd.DataFrame(rows)


def controls(d):
    """Presumed intact negatives, for calibration only. No occupants are consulted."""
    return ((d.q<4.2)&(d.support>=.8)&d['size'].between(.72,1.28)&d.sides.between(5,7))


def accept(d,threshold):
    """Guard against peeling a thin sliver or inserting a chord along a nearby peak."""
    coherent = (d.difference<.9)&(d.depth_difference<1.5)
    sustained = (d.coverage>=.60)&(d.depth_coverage>=.40)&(d.depth_rise>.018)
    large = (d['size']>=1.30)|((d.q>4.35)&(d['size']>=1.12))
    return (d.score>=threshold)&(d.smaller>=.33)&sustained&coherent&large


def repair(net, field, opportunities, threshold,positions=None):
    """Change topology before any assignment, rechecking each affected neighborhood."""
    rows = []
    for c in opportunities.loc[accept(opportunities,threshold)].sort_values('score',ascending=False).patch:
        c = int(c)
        record = dict(patch=c,accepted=False)
        rows.append(record)
        try:
            choice = dividers(net,c,field)
            if choice is None:
                record['reason'] = 'No divider'
                continue
            row = proposal_row(net,c,field,choice)
            record.update(row)
            if not accept(pd.DataFrame([row]),threshold).iloc[0]:
                record['reason'] = 'Neighbors changed'
                continue
            bank,rank = choice
            trial,child = insert(net,c,bank,rank['regular'].argmax())
            if positions is not None:
                # This optional veto is applied only after the membrane-only proposal.
                # Both ordinary and deep nuclei count, without changing their positions.
                occupants = np.flatnonzero(na.PatchRegion(net,c).contains(positions))
                pts = positions[occupants]
                clear = []
                for a in (c,child):
                    region = na.PatchRegion(trial,a)
                    margin = [region.boundary_distance(x)[0] for x in pts[region.contains(pts)]]
                    clear.append(max(margin,default=0.))
                record['min_margin'] = min(clear)
                if min(clear)<.35:
                    record['reason'] = 'Insufficient independent occupants'
                    continue
            if max(len(trial.cells[a]) for a in (c,child))>8:
                record['reason'] = 'Degree'
                continue
            # This stage exports straight edges for the existing assignment pipeline.
            # Rebuild subsegments in their new charts and validate the reconstructed graph.
            trial.saved_curves.clear()
            affected,_ = poly._affected(net,trial)
            if topo._intersects(trial,affected):
                raise ValueError('Surface crossing')
            for cell in affected & trial.cells.keys():
                na.PatchRegion(trial,cell)
            net = trial
            record.update(child=child,accepted=True,reason='Surface and volume')
        except ValueError as exc:
            record['reason'] = str(exc)
    return net, pd.DataFrame(rows) if rows else pd.DataFrame(columns=['patch','child','accepted','reason'])

