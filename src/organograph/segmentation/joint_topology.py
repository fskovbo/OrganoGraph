"""Local changes of connectivity, with a common polygon and assignment objective."""
from collections import Counter, defaultdict
from copy import copy
from itertools import combinations

import numpy as np
import pandas as pd

from . import bcat_polygons as poly
from . import joint_fit as joint
from .bcat_anomaly import _aspect
from .nucleus_assignment import PatchRegion, _edge_sites


def cycle_edges(cycle):
    return [tuple(sorted((a,b))) for a,b in zip(cycle,cycle[1:]+cycle[:1])]


def _replace(cycle,old,vertices):
    i=cycle.index(old)
    return cycle[:i]+tuple(vertices)+cycle[i+1:]


def contract(net,edge):
    """Replace two trivalent junctions by a four-way contact on their shared edge."""
    edge=tuple(sorted(edge))
    a,b=edge
    incident=net.edges().get(edge,[])
    one={c for c,cycle in net.cells.items() if a in cycle}
    two={c for c,cycle in net.cells.items() if b in cycle}
    if len(incident)!=2 or len(one)!=3 or len(two)!=3 or set(incident)!=one&two:
        raise ValueError('Contraction requires two isolated triple junctions')
    if min(len(net.cells[c]) for c in incident)<4:
        raise ValueError('Cannot contract the side of a triangle')
    trial=net.clone()
    k=trial.add_corner(_edge_sites(net,edge,[.5])[0],new=True)
    for c in one|two:
        cycle=trial.cells[c]
        if a in cycle and b in cycle:
            cycle=_replace(cycle,b,())
        trial.cells[c]=_replace(cycle,a if a in cycle else b,(k,))
    return trial,k,tuple(sorted(one^two))


def opposite_pairs(net,k):
    arms={}
    for c,cycle in net.cells.items():
        if k in cycle:
            i=cycle.index(k)
            arms[c]=(cycle[i-1],cycle[(i+1)%len(cycle)])
    if len(arms)!=4:
        raise ValueError('Expected one four-way junction')
    return arms,[pair for pair in combinations(sorted(arms),2) if not set(arms[pair[0]])&set(arms[pair[1]])]


def insert_junction(net,k,pair,length=1.2):
    """Resolve a four-way contact with a short wall shared by the requested pair."""
    arms,choices=opposite_pairs(net,k)
    a,b=sorted(pair)
    if (a,b) not in choices or any(set(cs)=={a,b} for cs in net.edges().values()):
        raise ValueError('New neighbors must be opposite and previously unconnected')
    left={arms[a][0],arms[b][1]}
    right={arms[a][1],arms[b][0]}
    if len(left|right)!=4:
        raise ValueError('Repeated junction arm')
    origin=net.xyz[k]
    chart=net.node_charts[k]
    direction=sum(poly._unit(net.xyz[x]-origin) for x in sorted(left))-sum(
        poly._unit(net.xyz[x]-origin) for x in sorted(right))
    uv=(origin-chart.origin)@chart.basis
    points=chart.lift(uv+np.array([[.5],[-.5]])*length*poly._unit(direction@chart.basis))
    if not np.isfinite(points).all():
        raise poly.ChartError('Proposed junctions outside chart')
    trial=net.clone()
    u,v=[trial.add_corner(x,new=True) for x in points]
    for c,links in arms.items():
        if c==a:
            vertices=(u,v)
        elif c==b:
            vertices=(v,u)
        elif set(links)==left:
            vertices=(u,)
        elif set(links)==right:
            vertices=(v,)
        else:
            raise ValueError('Inconsistent junction orientation')
        trial.cells[c]=_replace(net.cells[c],k,vertices)
    trial.new_edges.add((u,v))
    return trial,(u,v)


def t1(net,edge):
    """Exchange neighbors by contracting an edge and opening the other diagonal."""
    middle,k,opposite=contract(net,edge)
    return insert_junction(middle,k,opposite)


def _divider(net,c,region,nuclei,long_edge=None):
    """Rank valid dividers by ridge contrast, separated seeds and balanced children."""
    cycle=net.cells[c]
    edges=cycle_edges(cycle)
    n=len(edges)
    if n<5:
        raise ValueError('Too few sides for a divider')
    chart=region.chart
    centers=(nuclei-chart.origin)@chart.basis
    sites=[_edge_sites(net,e,[.27,.5,.73]) for e in edges]
    candidates=[]
    for i,j in combinations(range(n),2):
        if j-i<2 or n-(j-i)<2 or (long_edge and long_edge not in (edges[i],edges[j])):
            continue
        side_loss=sum(max(5-d,0)**2+max(d-7,0)**2 for d in (j-i+2,n-j+i+2))
        for a in sites[i]:
            for b in sites[j]:
                candidates.append((i,j,a,b,side_loss))
    if not candidates:
        raise ValueError('No separated endpoint sites')
    ends=np.array([[a,b] for _,_,a,b,_ in candidates])
    xy=(ends-chart.origin)@chart.basis
    delta=xy[:,1]-xy[:,0]
    length=np.linalg.norm(delta,axis=1)
    unit=np.column_stack((-delta[:,1],delta[:,0]))/length[:,None].clip(1.e-6)
    mid=xy[:,0,None,:]+np.linspace(.1,.9,15)[:,None]*delta[:,None,:]
    inside=region.path.contains_points(mid.reshape(-1,2)).reshape(len(mid),-1).all(axis=1)
    samples=mid[:,:,None,:]+np.array([0.,-1.,1.])[:,None]*unit[:,None,None,:]
    values=chart.sample(samples.reshape(-1,2),net.evidence).reshape(len(xy),-1,3)
    ridge=np.nan_to_num(values[:,:,0]-.5*(values[:,:,1]+values[:,:,2]))
    observed=np.isfinite(values).all(axis=2).mean(axis=1)
    strength=np.nan_to_num(values[:,:,0]).mean(axis=1)
    split=np.zeros(len(length),bool)
    if len(centers)>=2:
        distances=np.einsum('ijk,ik->ij',centers-xy[:,0,None],unit)
        split=(distances.max(axis=1)>.55)&(distances.min(axis=1)<-.55)
    off_center=np.abs(np.sum((xy.mean(axis=1)-(region.center-chart.origin)@chart.basis)*unit,axis=1))
    mean=ridge.mean(axis=1)
    # A missing divider requires both strong independent interior evidence
    # and unusually large area. Never divide solely because of a deep extra.
    large=net.cell_shape(c)['area']>1.45*net.area_targets[c]
    supported=(mean>.022)&((ridge>.02).mean(axis=1)>=.3)&(strength>.19)
    ok=inside&(length>1.)&(observed>=.8)&(supported | (large & split & (mean>-.025)))
    if not ok.any():
        raise ValueError('No supported divider')
    score=(3.*mean+.7*strength+.5*split-.13*off_center-.14*np.array([t[-1] for t in candidates]))
    corners=(np.array([net.xyz[k] for k in cycle])-chart.origin)@chart.basis
    minimum=max(10.,.32*net.area_targets[c])
    for k in np.argsort(-score):
        if not ok[k]:
            continue
        i,j=candidates[k][:2]
        child1=np.vstack((xy[k,0],corners[i+1:j+1],xy[k,1]))
        child2=np.vstack((xy[k,1],corners[j+1:],corners[:i+1],xy[k,0]))
        if min(poly._signed_area(child1),poly._signed_area(child2))<minimum:
            continue
        trial,info=poly.split_proposal(net,c,i,j,ends[k])
        if min(trial.cell_shape(ch)['area'] for ch in (info['cell_a'],info['cell_b']))>=minimum:
            return trial
    raise ValueError('Divider makes a sliver')


def proposals(net,index,result,ev,locked,p):
    """Build bounded, deterministic shortlists. Safe patches are protected."""
    owner,_=index.locate(ev.ref)
    seeds=defaultdict(list)
    for i,c in enumerate(owner):
        if c>=0 and not ev.flag[i]:
            seeds[c].append(i)
    occupied=set(result.residents())
    shapes={c:net.cell_shape(c) for c in net.cells}
    stats={e:net.edge_stats(e) for e in net.edges()}
    by_cell={c:cycle_edges(cycle) for c,cycle in net.cells.items()}
    rare={c for c,s in shapes.items() if not 5<=s['sides']<=7 or s['shape_index']>4.25}
    suspect=rare|{c for c in net.cells if c not in occupied or len(seeds[c])>1}
    candidates=defaultdict(list)
    def add(kind,score,item,cells):
        if not set(cells)&set(locked):
            candidates[kind].append((float(score),kind,item))
    for c,shape in shapes.items():
        ratio=shape['area']/net.area_targets[c]
        score=ratio+min(2.,_aspect(net,c)-1.)+.8*max(len(seeds[c])-1,0)+max(0,len(net.cells[c])-7)
        if len(seeds[c])>1 or ratio>1.45 or len(net.cells[c])>7:
            add('split',score,c,[c])
        lengths=[stats[e]['length'] for e in by_cell[c]]
        k=int(np.argmax(lengths))
        relative=lengths[k]/max(np.median(lengths),.1)
        if relative>1.7 and (ratio>1.18 or c in suspect):
            add('long_edge_insert',relative+score,(c,by_cell[c][k]),[c])
    for edge,cells in net.edges().items():
        if len(cells)!=2:
            continue
        a,b=cells
        s=stats[edge]
        small=min(shapes[c]['area']/net.area_targets[c] for c in cells)
        weak=1.-s['support']
        conflict=sum(c in suspect for c in cells)
        if (a not in occupied or b not in occupied) and (small<.78 or min(len(net.cells[c]) for c in cells)<5):
            if s['support']<.52:
                add('merge',weak+1.-small+.4*conflict,edge,cells)
        if s['length']<2.6 and (conflict or weak>.4 or s['length']<.95):
            add('T1',weak+.6*conflict+1./(.4+s['length']),edge,cells)
        if s['length']<1.6 and s['support']<.55:
            add('junction_remove',weak+.45*conflict+1./(.4+s['length']),edge,cells)
        if conflict and s['support']<.46 and s['length']>1.:
            add('merge_resplit',weak+.45*conflict+.1*s['length'],edge,cells)
    degree=Counter(k for t in net.cells.values() for k in t)
    for k,d in degree.items():
        if d==4:
            arms,pairs=opposite_pairs(net,k)
            for pair in pairs:
                add('junction_insert',2.,(k,pair),arms)
    # Two short edges on the same patch can have a favorable joint flip
    # even if neither flip improves the objective in isolation.
    short={e for _,_,e in candidates['T1']}
    for c in sorted(suspect):
        for a,b in combinations(sorted(short.intersection(by_cell[c])),2):
            if not set(a)&set(b):
                add('double_T1',2.-stats[a]['support']-stats[b]['support'],(a,b),
                    net.edges()[a]+net.edges()[b])
    queue=[]
    for kind,items in candidates.items():
        queue.extend(sorted(items,reverse=True)[:p.trials_per_kind])
    return sorted(queue,reverse=True),seeds


def propose(kind,item,net,index,seeds,ev):
    if kind=='T1':
        return t1(net,item)[0]
    if kind=='junction_remove':
        return contract(net,item)[0]
    if kind=='junction_insert':
        return insert_junction(net,*item)[0]
    if kind=='double_T1':
        return t1(t1(net,item[0])[0],item[1])[0]
    if kind=='merge':
        return poly.merge_proposal(net,item)[0]
    if kind=='merge_resplit':
        merged,info=poly.merge_proposal(net,item)
        a,b=info['cell_a'],info['cell_b']
        region=PatchRegion(merged,a)
        trial=_divider(merged,a,region,ev.ref[seeds[a]+seeds[b]])
        # The two new children have one common union of source IDs.
        return trial
    c,edge=(item,None) if kind=='split' else item
    return _divider(net,c,index.regions[c],ev.ref[seeds[c]],edge)


def _local_geo(net,cells,p):
    """Terms that can change when altering the specified union of cells."""
    present=cells & net.cells.keys()
    edges={e for c in present for e in cycle_edges(net.cells[c])}
    nodes={k for c in present for k in net.cells[c]}
    # Outside contacts of nodes on the perimeter remain unchanged, but include
    # their full degree when evaluating a junction penalty.
    return (sum(net.cell_shape(c)['cost'] for c in present)
            +sum(net.edge_stats(e)['cost'] for e in sorted(edges))
            +sum(net.anchor_cost(k) for k in nodes)
            +net.p.extra_cell_penalty*len(present)+joint.junction_energy(net,p,nodes))


def _updated_options(net,cells,index,assignment,ev,p,locks):
    updated=copy(index)
    updated.regions=index.regions.copy()
    choices=assignment.options.copy()
    for c in cells:
        if c in net.cells:
            region=PatchRegion(net,c)
            updated.regions[c]=region
            choices[c]=joint.offers(net,c,region,ev,p)
        else:
            updated.regions.pop(c,None)
            choices.pop(c,None)
    return updated,joint.solve(choices,ev,p,locked=locks)


def _feasible(net,cells):
    for c in cells & net.cells.keys():
        cycle=net.cells[c]
        shape=net.cell_shape(c)
        if len(set(cycle))!=len(cycle) or not shape['valid'] or not np.isfinite(shape['cost']):
            raise poly.ChartError('Invalid patch geometry')
        for e in cycle_edges(cycle):
            if len(set(net.edges()[e]))!=2 or len(net.edges()[e])!=2:
                raise poly.ChartError('Junction would open a seam')


def _intersects(net,cells):
    # Include outside edges near the edit, not just pairs of changed edges.
    local={e for c in cells & net.cells.keys() for e in cycle_edges(net.cells[c])}
    faces=set()
    for e in local:
        _,idx=net.edge_line(e)
        faces.update(idx)
    nearby=set(local)
    for e in net.edges():
        if e not in local and not faces.isdisjoint(net.chart_for_edge(e).faces):
            nearby.add(e)
    return bool(poly.crossing_edges(net,nearby))


def _evaluate(net,trial,index,result,ev,locks,p,fee):
    cells,_=poly._affected(net,trial)
    if not cells or cells & locks.keys():
        raise ValueError('Protected or unchanged patch')
    old,new=set(net.used_corners()),set(trial.used_corners())
    gone,added=old-new,new-old
    _feasible(trial,cells)
    # A true split introduces new corners, a merge removes them. Also fit
    # adjacent surviving endpoints when they are internal to the changed area.
    movable={k for c in cells & net.cells.keys() for k in net.cells[c] if k in new}
    movable.difference_update(k for c in net.cells.keys()-cells for k in net.cells[c])
    base_geo=_local_geo(net,cells,p)
    test_geo=_local_geo(trial,cells,p)
    if not np.isfinite(base_geo+test_geo):
        raise ValueError('Unsupported local chart')
    # Reassign first, then move the local corners with the new memberships.
    _,provisional=_updated_options(trial,cells,index,result,ev,p,locks)
    if movable or added:
        trial.optimize(movable|added,steps=(.48,.24),cell_cost=joint.fit_cost(provisional,ev,p))
    _feasible(trial,cells)
    idx,assigned=_updated_options(trial,cells,index,result,ev,p,locks)
    trial_cost=_local_geo(trial,cells,p)+assigned.cost+fee
    actual=base_geo+result.cost-trial_cost
    if not np.isfinite(actual) or actual<p.min_gain:
        return None,actual,actual
    # The unedited connectivity gets a competing refit using the same step sizes.
    reference=net.clone()
    if gone or movable:
        reference.optimize(gone|movable,steps=(.48,.24),cell_cost=joint.fit_cost(result,ev,p))
    _feasible(reference,cells)
    _,r_assign=_updated_options(reference,cells,index,result,ev,p,locks)
    gain=min(actual,_local_geo(reference,cells,p)+r_assign.cost-trial_cost)
    if not np.isfinite(gain) or gain<p.min_gain:
        return None,gain,actual
    if _intersects(trial,cells):
        raise poly.ChartError('Crossing after refit')
    joint.validate_assignment(idx,assigned,ev)
    return (trial,idx,assigned,cells),gain,actual


def improve(net,index,result,ev,locks,p,progress=None):
    """Alternate local topology trials and assignment/coordinate refinement.

    Reuse unmodified candidate lists, but solve the entire matching problem
    after every local refit. This permits exchanges across multiple patches.
    """
    logs=[]
    history=[]
    edited=set()
    units=0
    start=joint.energy(net,result,p)
    for iteration in range(1,p.topology_rounds+1):
        queue,seeds=proposals(net,index,result,ev,locks,p)
        changed=set()
        count=0
        gain_sum=0.
        for priority,kind,item in queue:
            if count>=p.max_edits:
                break
            row=dict(iteration=iteration,kind=kind,target=str(item),priority=priority,
                     accepted=False,gain=np.nan,actual_gain=np.nan,reason='',affected='',
                     assigned_delta=0,edit_units=2 if kind in ('double_T1','merge_resplit') else 1)
            logs.append(row)
            try:
                # The queue is a snapshot. A neighboring change invalidates its old sites.
                if kind in ('split','long_edge_insert'):
                    target={item if kind=='split' else item[0]}
                elif kind=='junction_insert':
                    target=set(item[1])
                else:
                    edges=item if kind=='double_T1' else [item]
                    target={c for edge in edges for c in net.edges().get(edge,())}
                if not target or target & changed or not target<=net.cells.keys():
                    row['reason']='neighborhood already changed'
                    continue
                trial=propose(kind,item,net,index,seeds,ev)
                cells,_=poly._affected(net,trial)
                row['affected']=','.join(map(str,sorted(cells)))
                if cells&changed:
                    row['reason']='neighborhood already changed'
                    continue
                update,gain,actual=_evaluate(net,trial,index,result,ev,locks,p,p.edit_penalty*row['edit_units'])
                row.update(gain=gain,actual_gain=actual)
                if update is None:
                    row['reason']='insufficient gain'
                    continue
                before=int((result.owner>=0).sum())
                net,index,result,cells=update
                changed.update(cells)
                edited.update(cells)
                count+=1
                units+=row['edit_units']
                gain_sum+=actual
                row.update(accepted=True,reason='accepted',assigned_delta=int((result.owner>=0).sum())-before)
            except ValueError as exc:
                row['reason']=str(exc)
        joint.validate_geometry(net)
        score=joint.energy(net,result,p,units)
        if not np.isclose(start['total']-gain_sum,score['total'],atol=1.e-5,rtol=1.e-8):
            raise RuntimeError('Local and global objective changes disagree')
        history.append(dict(iteration=iteration,edits=count,edit_units=units,phase='topology',
                            before=start['total'],**score))
        if progress:
            progress(iteration,count,score['total'])
        if not count:
            break
        net,result,index,_,coord=joint.joint_geometry(net,result,index,ev,p,steps=(.15,),locks=locks,edits=units)
        history.extend(dict(iteration=iteration,phase='joint refit',edits=0,edit_units=units,**row) for row in coord)
        start=coord[-1]
    columns = ['iteration','kind','target','priority','accepted','gain','actual_gain',
               'reason','affected','assigned_delta','edit_units']
    return net,result,index,edited,pd.DataFrame(logs,columns=columns),pd.DataFrame(history)
