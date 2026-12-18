"""Bcat-only basin detection and fitting of shared basal contours (µm)."""
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter1d

from . import bcat_polygons as poly, joint_fit, membrane_alignment as ma


def weak_signal(surface, channels, quality, *, scale=4., cap=2.5):
    """Rescale weak, repeatable structure without raising the background.

    Use intrinsic moments in the two depth halves. A high correlation alone
    cannot unlock a flat patch. Keep the original quality for later auditing.
    """
    if cap < 1:
        raise ValueError('Gain cap must be at least one')
    a, b = np.clip(channels.T, -.2, 1.4)
    def smooth(x):
        return surface.smooth(x, scale)
    x, y = smooth(a), smooth(b)
    std = np.sqrt(np.maximum(0., .5*(smooth(a*a)+smooth(b*b)-x*x-y*y)))
    corr = (smooth(a*b)-x*y)/np.maximum(std**2, 1.e-6)
    reliable = np.nan_to_num(np.clip((corr-.08)/.25, 0, 1)*np.clip((std-.035)/.05, 0, 1))
    gain = 1.+reliable*(np.clip(.31/np.maximum(np.nan_to_num(std),.01), 1., cap)-1)
    return dict(gain=gain, deviation=std, consistency=corr, original_quality=quality,
                seed_quality=np.fmax(quality, .3*reliable))


def collapse_degenerate(surface, labels, evidence, issues):
    """Absorb basins with fewer than three neighbors across their weakest side."""
    labels = labels.copy()
    for issue in issues:
        cell = issue['cell']
        pair = labels[surface.edges]
        ids = (pair==cell).sum(axis=1)==1
        other = np.where(pair[ids,0]==cell,pair[ids,1],pair[ids,0])
        candidates = np.unique(other[other>=0])
        if len(candidates) not in (1,2):
            raise ValueError(f'Cannot collapse basin {cell} with {len(candidates)} neighbors')
        strength = np.nan_to_num(evidence[surface.edges[ids]]).mean(1)
        def support(k):
            select = other==k
            return np.average(strength[select],weights=surface.dual_length[ids][select])
        labels[labels==cell] = min(candidates,key=support)
    return labels

@dataclass(frozen=True)
class Search:
    """Profile spacing and search distances are expressed in physical µm."""
    radius: float = 2.2
    step: float = .12
    samples: int = 19
    displacement: float = .046
    tilt: float = .14
    bend: float = 1.15
    slope: float = .85
    min_gain: float = .022
    asymmetric: bool = True
    peak_weight: float = 0.

    def __post_init__(self):
        settings = (self.radius,self.step,self.samples,self.displacement,self.tilt,
                    self.bend,self.slope,self.min_gain)
        if (not np.isfinite(settings).all() or not 0 < self.step <= .3 or
                not 0 <= self.peak_weight <= 1 or self.radius < 2*self.step or not 0 <= self.bend <= self.radius or
                min(self.displacement,self.tilt,self.slope,self.min_gain)<0 or
                not isinstance(self.samples,int) or self.samples<5):
            raise ValueError('Invalid contour sampling or deflection bounds')


def strips(net, field, p):
    """Transport a transverse Bcat strip onto each shared side's tangent plane."""
    keys = list(net.edges())
    t = np.linspace(.08,.92,p.samples)
    r = int(np.ceil(p.radius/p.step))
    flank = int(round(1./p.step))
    offset = np.arange(-r-flank-1,r+flank+2)*p.step
    raw, spans, axis, length = [], [], [], []
    for edge in keys:
        chart = net.chart_for_edge(edge)
        a,b = [(net.xyz[k]-chart.origin)@chart.basis for k in edge]
        u = poly._unit(b-a)
        n = np.array([-u[1],u[0]])
        center = a+t[:,None]*(b-a)
        spans.append(ma._spans(net,edge,chart,u,n,center))
        xy = center[:,None]+offset[:,None]*n
        raw.append(chart.sample(xy.reshape(-1,2),field).reshape(len(t),-1))
        axis.append(chart.basis@n)
        length.append(np.linalg.norm(b-a))
    # Emphasize the ridge center, not absolute brightness. Darker shoulders
    # on both sides distinguish a wall from a transverse crossing.
    y = gaussian_filter1d(np.asarray(raw),.13/p.step,axis=2,truncate=2.)
    left, right = (v[...,None] for v in np.moveaxis(np.asarray(spans),-1,0))
    d = np.arange(-r,r+1)*p.step
    free = np.minimum(left+d,right-d)
    q = np.arange(len(d))+flank+1
    w = np.rint(np.clip(.47*free,.60,1.)/p.step).astype(int)
    a = np.take_along_axis(y,q-w,axis=2)
    b = np.take_along_axis(y,q+w,axis=2)
    middle = y[:,:,q]
    rise = middle-.70*np.maximum(a,b)-.15*(a+b)
    score = .56*middle.clip(0,1.22)+.65*rise.clip(-.4,.62)
    score = np.where((free>.37)&np.isfinite(score),score,-.25)
    return dict(edges=np.asarray(keys), t=t, axis=np.asarray(axis), length=np.asarray(length),
                d=d, score=score)


def _paths(data, shifts):
    """Sample all candidate paths on each strip by linear interpolation."""
    d = data['d']
    x = np.clip((shifts-d[0])/(d[1]-d[0]), 0, len(d)-1)
    lo = np.minimum(x.astype(int), len(d)-2)
    u = x-lo
    i = np.arange(len(data['t']))
    for start in range(0,len(data['edges']),96):
        y = data['score'][start:start+96]
        values = y[:,i,lo]*(1-u)+y[:,i,lo+1]*u
        yield start, values


def coherent_targets(data, p):
    """Seek a supported line as a whole before moving the shared endpoints."""
    t = data['t']
    a = np.arange(-int(p.radius/(2*p.step)),int(p.radius/(2*p.step))+1)*2*p.step
    u,v = (q.ravel() for q in np.meshgrid(a,a))
    shifts = (1-t)*u[:,None]+t*v[:,None]
    penalty = p.displacement*(shifts**2).mean(1)
    pos, weight = [], []
    for start, values in _paths(data,shifts):
        length = data['length'][start:start+len(values),None].clip(1)
        slope = (u-v)/length
        # Coherence matters more than a single bright crossing or endpoint.
        merit = values.mean(2)-penalty-p.tilt*slope**2
        best = np.where(abs(slope)<.85, merit, -np.inf).argmax(1)
        support = values[np.arange(len(values)),best]
        confidence = np.clip((support-.13)/.48,0,1)
        confidence *= np.clip((confidence.mean(1,keepdims=True)-.12)/.5,0,1)
        weight.append(confidence)
        pos.append(shifts[best])
    return dict(data,pos=np.vstack(pos),weight=np.vstack(weight))


def align(net, field, p=Search(), *, iterations=2, boundary=frozenset()):
    """Robust shared-corner motion followed by finer sub-sample centering."""
    if net.saved_curves:
        raise ValueError('Align the straight network before bending')
    guard = ma.PreserveOwners(net,np.empty((0,3)),np.empty(0,int),min_edge=.72,project=True)
    opt = ma.Parameters(anchor=.048,coupling=.032,compactness=.34,brace=.55,huber=.60,
                        protect_peaks=True,max_shift=1.15,step=.115,samples=p.samples)
    for it in range(iterations+1):
        if it<iterations:
            data = coherent_targets(strips(net,field,p),p)
        else:
            data = ma.profiles(net,field,opt)
        ids, delta = ma.motion(net,data,opt)
        net = ma.apply_motion(net,ids,delta,limit=2.65,guard=guard,boundary=boundary)
        yield net


def choose_arcs(data, p):
    """Bound endpoint slopes and sag of a smooth shared cubic, including the straight null."""
    t = data['t']
    # Offset = 4 t(1-t) [midpoint + skew (2t-1)]. No endpoint drift.
    mid = np.arange(-int(p.bend/p.step),int(p.bend/p.step)+1)*p.step
    skew = np.arange(-6,7)*2*p.step if p.asymmetric else np.zeros(1)
    a,b = (q.ravel() for q in np.meshgrid(mid,skew))
    shift = 4*t*(1-t)*(a[:,None]+b[:,None]*(2*t-1))
    straight, = np.flatnonzero((a==0)&(b==0))
    for start,values in _paths(data,shift):
        length = data['length'][start:start+len(values),None].clip(.01)
        slope = 4*(abs(a)+abs(b))/length
        delta = values-values[:,straight:straight+1]
        # Clipping alone can make every shoulder of a bright ridge equivalent.
        change = (1-p.peak_weight)*delta.clip(-.45,.45).mean(2)+p.peak_weight*delta.mean(2)
        merit = change-.035*slope**2-.026*a*a-.013*b*b
        allowed = ((slope<=p.slope)&(np.max(abs(shift),axis=1)<=p.bend)
                   &((delta<-.12).mean(2)<.18)&((values>.20).mean(2)>.35))
        best = np.where(allowed,merit,-np.inf).argmax(1)
        for i,k in enumerate(best):
            if allowed[i,k] and merit[i,k]>p.min_gain:
                yield start+i, a[k], b[k], merit[i,k]


def arc(net, key, mid, skew):
    chart = net.chart_for_edge(key)
    a,b = [(net.xyz[k]-chart.origin)@chart.basis for k in key]
    n = poly._unit(np.array([a[1]-b[1],b[0]-a[0]]))
    t = np.linspace(0,1,1+max(6,int(np.ceil(np.linalg.norm(b-a)/.65))))[:,None]
    nodes = chart.lift(a+t*(b-a)+4*t*(1-t)*(mid+skew*(2*t-1))*n)
    if not np.isfinite(nodes).all():
        raise poly.ChartError('Arc left the local surface')
    seg,faces = zip(*[chart.line(x,y) for x,y in zip(nodes,nodes[1:])])
    return np.concatenate(seg),np.concatenate(faces)


def bend(net, data, p=Search(), *, minimum=0., boundary=frozenset()):
    """Store each curve once, clipped to real mesh faces, with local conflict rollback."""
    if net.saved_curves or list(net.edges())!=list(map(tuple,data['edges'])):
        raise ValueError('Bend the same straight network used for strip sampling')
    trial = net.clone()
    log = {}
    for i,mid,skew,gain in choose_arcs(data,p):
        key = tuple(data['edges'][i])
        if key in boundary:
            continue
        try:
            trial.saved_curves[key] = arc(net,key,mid,skew)
        except poly.ChartError:
            continue
        log[key] = dict(i=key[0],j=key[1],mid_um=mid,skew_um=skew,gain=gain)
    while True:
        bad = poly.crossing_edges(trial)
        if minimum:
            bad.update(_acute_bends(net,trial,minimum))
        errors = joint_fit.PatchIndex(trial).errors
        bad.update(e for e in trial.saved_curves if errors.keys() & set(trial.edges()[e]))
        undo = bad & trial.saved_curves.keys()
        if not undo:
            break
        for e in undo:
            del trial.saved_curves[e],log[e]
    joint_fit.validate_geometry(trial,boundary=boundary)
    joint_fit.validated_index(trial)
    return trial,list(log.values())



def _dividers(net, cell, field, balanced):
    """Rank possible junction pairs in a common tangent chart of the union."""
    from matplotlib.path import Path
    from .joint_topology import cycle_edges
    from .nucleus_assignment import _edge_sites

    cycle = net.cells[cell]
    n = len(cycle)
    corners = np.array([net.xyz[k] for k in cycle])
    center = corners.mean(0)
    chart = net.geometry.chart(center,np.linalg.norm(corners-center,axis=1).max()+2.,
                               net.cell_normals[cell])
    uv = (corners-center)@chart.basis
    sites, ids = [], []
    for i,edge in enumerate(cycle_edges(cycle)):
        length = np.linalg.norm(net.xyz[edge[0]]-net.xyz[edge[1]])
        if length<1.6:
            continue
        count = min(16, 1+int((length-1.6)/.60))
        sites.extend(_edge_sites(net,edge,np.linspace(.8/length,1.-.8/length,count) if count>1 else [.5]))
        ids.extend([i]*count)
    ids = np.asarray(ids,int)
    a,b = np.triu_indices(len(ids),k=1)
    dist = ids[b]-ids[a]
    ok = (dist>=2)&(dist<=n-2)
    if not ok.any():
        return
    a,b,dist = a[ok],b[ok],dist[ok]
    points = np.array(sites)[np.stack([a,b],1)]
    ends = (points-center)@chart.basis
    delta = ends[:,1]-ends[:,0]
    length = np.linalg.norm(delta,axis=1)
    perp = delta[:,::-1]*[-1.,1.]/length[:,None].clip(.01)
    t = np.linspace(.09,.91,19)
    line = ends[:,0,None]+delta[:,None]*t[:,None]
    inside = Path(uv).contains_points(line[:,2:-2].reshape(-1,2)).reshape(len(a),-1).all(1)
    samples = line[:,:,None]+np.array([0.,-.92,.92])[:,None]*perp[:,None,None]
    x = chart.sample(samples.reshape(-1,2),field).reshape(len(a),len(t),3)
    y = np.nan_to_num(x,nan=0.).clip(0,1.3)
    central = y[:,:,0]
    contrast = central-y[:,:,1:].mean(2)
    strength = .48*central+.75*contrast.clip(-.4,.65)
    response = .50*strength.mean(1)+.50*np.mean(strength.clip(-.2,.65),axis=1)
    coverage = ((contrast>.08)&(central>.20)).mean(1)
    sides = np.maximum(3-dist,0)**2 + np.maximum(3-n+dist,0)**2
    merit = response+.15*coverage-.022*sides-.008*abs(2*dist-n)
    valid = inside & (length>1.8) & (coverage>.40) & (response>.195)
    if balanced:
        # Bright boundary fragments can otherwise exhaust the shortlist.
        # Integrate the area bounded by each chord and its intervening sides.
        def cross(x,y):
            return x[...,0]*y[...,1]-x[...,1]*y[...,0]
        u,v = ids[a],ids[b]
        area = np.r_[0.,cross(uv,np.roll(uv,-1,axis=0)).cumsum()]
        child = (cross(ends[:,0],uv[u+1])+area[v]-area[u+1]
                 +cross(uv[v],ends[:,1])+cross(ends[:,1],ends[:,0]))
        small = .5*np.minimum(child,area[-1]-child)
        valid &= small>=np.maximum(8.,.095*area[-1])
        merit -= .12*np.maximum(0.,1.-small/max(1.,.165*area[-1]))
    seen = set()
    for k in np.argsort(-merit):
        key = (int(ids[a[k]]),int(ids[b[k]]))
        if valid[k] and key not in seen:
            seen.add(key)
            yield poly.split_proposal(net,cell,*key,points=points[k])
            if len(seen)>=(4 if balanced else 3):
                return


def _wall(net, edge, field):
    """Length-integrated support relative to two flanks, with a weak-wall cost."""
    chart = net.chart_for_edge(edge)
    a,b = [(net.xyz[k]-chart.origin)@chart.basis for k in edge]
    length = np.linalg.norm(b-a)
    n = poly._unit((b-a)[::-1]*[-1.,1.])
    t = np.linspace(.05,.95,21)
    xy = a+t[:,None]*(b-a)
    x = chart.sample((xy[:,None]+np.array([0.,-1.,1.])[:,None]*n).reshape(-1,2),field)
    x = np.nan_to_num(x.reshape(-1,3),nan=0.).clip(0,1.25)
    contrast = x[:,0]-x[:,1:].mean(1)
    merit = .48*x[:,0]+.75*contrast.clip(-.4,.65)
    score = .5*(merit+merit.clip(-.2,.65))
    return length, score.mean(), np.mean((contrast>.08)&(x[:,0]>.20))


def _energy(net, cells, edges, field):
    energy = 0.
    for cell in cells & net.cells.keys():
        shape = net.cell_shape(cell)
        if not shape['valid'] or shape['area']<6:
            return np.inf
        # A soft, bounded degree penalty allows unusual shapes in compressed regions.
        energy += .20*shape['cost']
    for edge in edges:
        length, score, _ = _wall(net,edge,field)
        if length < .55:
            return np.inf
        energy += length*(.29-score)
    return energy


def repartition(net, field, *, gain=.65, max_support=.47, balanced=True, allow_merge=False,
                trace=None, boundary=frozenset()):
    """Re-cut adjacent pairs without a nucleus term. Keep the outside ring fixed."""
    from .joint_topology import cycle_edges
    from .nucleus_assignment import PatchRegion

    rim = {k for e in boundary for k in e}
    def weak():
        for edge,owners in net.edges().items():
            if any(not rim.isdisjoint(net.cells[c]) for c in owners):
                continue
            length, score, coverage = _wall(net,edge,field)
            if trace is not None:
                reason = 'short side' if length<=2.25 else 'existing support'
                trace[edge] = dict(reason=reason, support=score, coverage=coverage,
                                   tested=0, locked=0, best=-np.inf)
            if length>2.25 and score<max_support and coverage<.72:
                yield length*(.54-score),edge

    current = net
    log, locked = [],set()
    for _,edge in sorted(weak(),reverse=True):
        state = trace[edge] if trace is not None else None
        pair = current.edges().get(edge)
        if not pair or locked.intersection(pair):
            if state is not None:
                state['reason'] = 'locked pair' if pair else 'neighbor changed'
            continue
        if state is not None:
            state['reason'] = 'invalid union'
        try:
            union, detail = poly.merge_proposal(current,edge)
            parent = detail['cell_a']
            if not 5<=len(union.cells[parent])<=13:
                continue
            union.cell_normals[parent] = poly._unit(sum(current.cell_normals[c] for c in pair))
            proposals = list(_dividers(union,parent,field,balanced))
            if allow_merge and len(union.cells[parent])<=7:
                proposals.append((union,detail))
        except ValueError:
            continue
        best = gain
        accepted = None
        if state is not None:
            state['reason'] = 'locked neighbor' if proposals else 'no candidate cut'
        for trial, change in proposals:
            cells = {c for c in set(trial.cells)|set(current.cells) if trial.cells.get(c)!=current.cells.get(c)}
            if cells & locked:
                if state is not None:
                    state['locked'] += 1
                continue
            if state is not None:
                state['tested'] += 1
                state['reason'] = 'geometry or gain'
            def walls(network):
                return {e for c in cells & network.cells.keys() for e in cycle_edges(network.cells[c])}
            old, new = walls(current),walls(trial)
            try:
                before = _energy(current,cells,old-new,field)
                after = _energy(trial,cells,new-old,field)
                # Compare one wall against another. Removing a wall altogether
                # requires extra evidence that both its children were fragments.
                improvement = before-after-(.6 if change['kind']=='merge' else 0.)
                if state is not None and np.isfinite(improvement):
                    state['best'] = max(state['best'],improvement)
                if not np.isfinite(improvement) or improvement<=best:
                    continue
                for c in cells & trial.cells.keys():
                    PatchRegion(trial,c)
                # The changed lines must not cross any line on the original sheet.
                if poly.crossing_edges(trial,selected=new):
                    continue
            except ValueError:
                continue
            accepted = trial, cells, change
            best = improvement
        if accepted is not None:
            if state is not None:
                state['reason'] = accepted[2]['kind']
            current, cells, change = accepted
            locked.update(cells)
            log.append(dict(a=pair[0],b=pair[1],gain=best,kind=change['kind'],
                            parent=parent,child=change['cell_b']))
    joint_fit.validate_geometry(current,boundary=boundary)
    joint_fit.validated_index(current)
    return current,log


def resolve_size(net, field, *, min_support=.50, revisit=False, trace=None, boundary=frozenset()):
    """Review small fragments and interior ridges with perimeter and area controls."""
    from .joint_topology import cycle_edges
    from .nucleus_assignment import PatchRegion

    edits = []
    current = net
    rim = {k for e in boundary for k in e}
    areas = {c:net.cell_shape(c)['area'] for c in net.cells}
    typical = {c:np.median([areas[d] for e in cycle_edges(cycle)
                            for d in net.edges()[e] if d!=c]) for c,cycle in net.cells.items()}
    for c in sorted(areas,key=areas.get):
        if not rim.isdisjoint(net.cells[c]):
            continue
        if revisit or c not in current.cells or areas[c]>=.43*typical[c] or len(current.cells[c])>5:
            continue
        best = -.35
        accepted = None
        for e in cycle_edges(current.cells[c]):
            a,b = current.edges()[e]
            if not rim.isdisjoint(current.cells[a]+current.cells[b]):
                continue
            if b==c:
                a,b = b,a
            if len(current.cells[a])+len(current.cells[b])>12:
                continue
            try:
                length, strength, coverage = _wall(current,e,field)
                if strength>.30 or coverage>.48:
                    continue
                trial,change = poly.merge_proposal(current,e)
                cells = {k for k in current.cells if trial.cells.get(k)!=current.cells[k]}
                keep = change['cell_a']
                if len(trial.cells[keep])<4 or trial.cell_shape(keep)['area']>1.65*typical[c]:
                    continue
                old,new = set(current.edges()),set(trial.edges())
                gain = _energy(current,cells,old-new,field)-_energy(trial,cells,new-old,field)
                if gain<=best or not np.isfinite(gain):
                    continue
                for cell in cells & trial.cells.keys():
                    PatchRegion(trial,cell)
                accepted = trial,change
                best = gain
            except ValueError:
                continue
        if accepted:
            current,change = accepted
            edits.append(dict(kind='merge',a=change['cell_a'],b=change['cell_b'],gain=best))
    for c in sorted(areas,key=areas.get,reverse=True):
        state = None
        if trace is not None:
            trace[c] = state = dict(reason='changed by earlier edit', tested=0, best=-np.inf)
        if not rim.isdisjoint(net.cells[c]) or c not in current.cells or current.cells[c]!=net.cells[c]:
            continue
        if areas[c]<(.72 if revisit else 1.16)*typical[c] and len(current.cells[c])<7:
            if state is not None:
                state['reason'] = 'area and degree gate'
            continue
        if state is not None:
            state['reason'] = 'no candidate cut'
        accepted = None
        best = .35
        try:
            proposals = list(_dividers(current,c,field,True))
        except ValueError:
            continue
        for trial,change in proposals:
            child = change['cell_b']
            e = change['new_edge']
            try:
                length, strength, coverage = _wall(trial,e,field)
                if state is not None:
                    state['tested'] += 1
                    if strength>state['best']:
                        state.update(best=strength,coverage=coverage,reason='support or coverage')
                if revisit and areas[c]<1.16*typical[c] and (strength<.54 or coverage<.80):
                    continue
                if length<2.8 or strength<min_support or coverage<.62:
                    continue
                if state is not None:
                    state['reason'] = 'size or geometry cost'
                target = typical[c]
                if min(trial.cell_shape(k)['area'] for k in (c,child))<max(10.,.30*target):
                    continue
                cells = {k for k in trial.cells if trial.cells[k]!=current.cells.get(k)}
                old,new = set(current.edges()),set(trial.edges())
                gain = _energy(current,cells,old-new,field)-_energy(trial,cells,new-old,field)
                if gain<=best or not np.isfinite(gain):
                    continue
                for cell in cells:
                    PatchRegion(trial,cell)
                accepted = trial,child,length,strength,coverage
                best = gain
            except ValueError:
                continue
        if accepted:
            current,child,length,strength,coverage = accepted
            if state is not None:
                state['reason'] = 'split'
            edits.append(dict(kind='split',a=c,b=child,gain=best,length=length,
                              strength=strength,coverage=coverage))
    joint_fit.validate_geometry(current,boundary=boundary)
    joint_fit.validated_index(current)
    return current, edits



def _wedges(net):
    return np.array([(ring[j-1],k,ring[(j+1)%len(ring)]) for ring in net.cells.values()
                     for j,k in enumerate(ring)])


def open_angles(net, ids, delta, minimum):
    """Project proposed corner moves away from acute wedges in local tangent DOFs."""
    lookup = np.full(max(ids)+1,-1,int)
    lookup[ids] = np.arange(len(ids))
    ring = lookup[_wedges(net)]
    uv = np.array([net.node_charts[k].basis for k in ids])
    xyz = np.array([net.xyz[k] for k in ids])
    step = delta.copy()
    # Angular gradients use 3D chords before the final exact lift.
    for _ in range(7):
        a,b,c = (xyz+np.einsum('ijk,ik->ij',uv,step))[ring.T]
        u,v = a-b,c-b
        l,r = (np.linalg.norm(q,axis=1)[:,None].clip(1.e-6) for q in (u,v))
        u,v = u/l,v/r
        cos = np.sum(u*v,axis=1)[:,None].clip(-1,1)
        gap = (np.deg2rad(minimum)-np.arccos(cos))[:,0]
        active = gap>1.e-4
        if not active.any():
            break
        # Derivative of arccos(dot(u,v)) for unit outgoing directions.
        sin = np.sqrt(1.-cos**2).clip(.001)
        du,dv = (u*cos-v)/(l*sin),(v*cos-u)/(r*sin)
        grad = np.stack([du,-du-dv,dv],axis=1)[active]
        ix = ring[active]
        grad = np.einsum('ijk,ijkl->ijl',grad,uv[ix])
        amount = .72*gap[active]/np.sum(grad**2,axis=(1,2)).clip(.01)
        np.add.at(step,ix,amount[:,None,None]*grad)
        step *= np.minimum(1.,.72/np.linalg.norm(step,axis=1,keepdims=True).clip(.001))
    return step


def polish(net, field, *, minimum=54., boundary=frozenset()):
    """Recenter the modified dividers and discourage near-tangencies at junctions."""
    guard = ma.PreserveOwners(net,np.empty((0,3)),np.empty(0,int),min_edge=.75,project=True)
    opt = ma.Parameters(anchor=.065,coupling=.04,compactness=.47,brace=.55,huber=.54,
                        max_shift=1.30,step=.115,samples=19)
    for it in range(2):
        data = (coherent_targets(strips(net,field,Search()),Search()) if it==0
                else ma.profiles(net,field,opt))
        ids,delta = ma.motion(net,data,opt)
        delta = open_angles(net,ids,delta,minimum)
        net = ma.apply_motion(net,ids,delta,limit=3.,guard=guard,boundary=boundary)
        yield net


def _acute_bends(net,trial,minimum):
    """Do not introduce a narrow cusp by curving two adjacent sides together."""
    directions = {}
    for e in net.edges():
        if e not in trial.saved_curves:
            continue
        seg = trial.saved_curves[e][0]
        directions[e] = poly._unit(seg[0,1]-seg[0,0])
        directions[e[::-1]] = poly._unit(seg[-1,0]-seg[-1,1])
    bad = set()
    for a,b,c in _wedges(net):
        if (b,a) not in directions and (b,c) not in directions:
            continue
        old_u,old_v = poly._unit(net.xyz[a]-net.xyz[b]),poly._unit(net.xyz[c]-net.xyz[b])
        u,v = directions.get((b,a),old_u),directions.get((b,c),old_v)
        if u@v>max(np.cos(np.deg2rad(minimum)),old_u@old_v)+1.e-6:
            bad.update((tuple(sorted((b,a))),tuple(sorted((b,c)))))
    return bad


def exchange(net, field, *, gain=.65, boundary=frozenset()):
    """Test a four-cell T1 neighbor swap around weak shared sides."""
    from .joint_topology import t1, cycle_edges
    from .nucleus_assignment import PatchRegion

    rim = {k for e in boundary for k in e}
    def weak():
        for edge,owners in net.edges().items():
            if any(not rim.isdisjoint(net.cells[c]) for c in owners):
                continue
            length, score, coverage = _wall(net,edge,field)
            if length<10 and score<.35 and coverage<.48:
                yield length*(.48-score),edge

    current = net
    log, locked = [],set()
    for _,edge in sorted(weak(),reverse=True):
        if edge not in current.edges() or locked.intersection(current.edges()[edge]):
            continue
        try:
            trial, corners = t1(current,edge)
            cells = {c for c in trial.cells if trial.cells[c]!=current.cells[c]}
            if cells & locked or any(len(trial.cells[c])<4 for c in cells):
                continue
            trial.optimize(corners=corners, steps=(.8,.55,.3,.16))
            old,new = set(current.edges()),set(trial.edges())
            before = _energy(current,cells,old-new,field)
            after = _energy(trial,cells,new-old,field)
            change = before-after
            if not np.isfinite(change) or change<gain:
                continue
            if _wall(trial,corners,field)[1]<.28:
                continue
            for c in cells:
                PatchRegion(trial,c)
            affected = {e for c in cells for e in cycle_edges(trial.cells[c])}
            if poly.crossing_edges(trial,selected=affected):
                continue
        except ValueError:
            continue
        a,b = current.edges()[edge]
        i,j = trial.edges()[corners]
        log.append(dict(a=a,b=b,new_a=i,new_b=j,gain=change))
        locked.update(cells)
        current = trial
    joint_fit.validate_geometry(current,boundary=boundary)
    joint_fit.validated_index(current)
    return current,log


def refit_ends(net, edge):
    """Let a proposed divider recover the two bends lost to a straight union."""
    trial = net.clone()
    trial.optimize(corners=edge,steps=(.90,.70,.55,.30,.20,.12))
    return trial


def relax_dividers(net, field, *, boundary=frozenset()):
    """Local endpoint search for inferred walls, with the surrounding ring fixed."""
    from .joint_topology import cycle_edges
    from .nucleus_assignment import PatchRegion

    current = net
    log = []
    rim = {k for e in boundary for k in e}
    for edge in sorted(net.new_edges & net.edges().keys()):
        if not rim.isdisjoint(edge):
            continue
        cells = {c for c,ring in net.cells.items() if set(edge).intersection(ring)}
        walls = {e for c in cells for e in cycle_edges(net.cells[c])}
        moved = {e for e in walls if set(e)&set(edge)}
        try:
            trial = refit_ends(current,edge)
            gain = _energy(current,cells,moved,field)-_energy(trial,cells,moved,field)
            if not np.isfinite(gain) or gain<.12:
                continue
            def opening(network,c):
                xyz = np.stack([network.xyz[k] for k in network.cells[c]])
                d = np.roll(xyz,-1,axis=0)-xyz
                u = d/np.linalg.norm(d,axis=1,keepdims=True)
                return np.min(np.sum(u*np.roll(u,1,axis=0),axis=1))
            if any(opening(trial,c)<min(-.7071,opening(current,c)) for c in cells):
                continue
            for c in cells:
                PatchRegion(trial,c)
            if poly.crossing_edges(trial,selected=walls):
                continue
        except ValueError:
            continue
        log.append(dict(i=edge[0],j=edge[1],gain=gain))
        current = trial
    joint_fit.validate_geometry(current,boundary=boundary)
    joint_fit.validated_index(current)
    return current,log
