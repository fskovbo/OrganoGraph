"""Robust alignment of shared polygon sides to transverse Bcat intensity profiles."""
from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve

from . import bcat_polygons as poly, joint_fit
from ..projection.lateral import unit, dot


@dataclass(frozen=True)
class Parameters:
    adaptive: bool = True
    joint: bool = True
    max_shift: float = 1.4
    anchor: float = .14
    coupling: float = .13
    step: float = .2
    samples: int = 11
    huber: float = .38
    iterations: int = 2
    bend: float = 0.
    compactness: float = 0.
    protect_peaks: bool = False
    brace: float = 0.
    crest_only: bool = False
    compressed_profiles: bool = False


def shape_jacobian(xy):
    """Derivative of P / sqrt(A) with respect to the vertices of a positive cycle."""
    prev, after = np.roll(xy,1,axis=0), np.roll(xy,-1,axis=0)
    area = poly._signed_area(xy)
    length = np.linalg.norm(xy-prev,axis=1).sum()
    dp = unit(xy-prev)+unit(xy-after)
    da = .5*(after-prev)[:,::-1]*[1.,-1.]
    return length/np.sqrt(area),(dp-.5*(length/area)*da)/np.sqrt(area)


def shape_system(net,lookup,bases):
    """Linearize a soft polygon compactness penalty in the decompressed frame."""
    rows,cols,data,rhs = [],[],[],[]
    for cell,cycle in net.cells.items():
        xyz = np.array([net.xyz[k] for k in cycle])
        axes = poly._basis(net.cell_normals[cell])
        if net.shape_metric is not None:
            transform,_ = net.shape_metric(net,cell)
            if transform is not None:
                axes = axes@transform
        q,g = shape_jacobian((xyz-xyz.mean(0))@axes)
        n = len(cycle)
        target = np.sqrt(4*n*np.tan(np.pi/n))
        idx = lookup[list(cycle)]
        grad = np.einsum('ij,ijk->ik',g@axes.T,bases[idx])
        # A poorly reconstructed cell must not drag all its neighbors with it.
        weight = np.sqrt(min(1.,.55/max(.01,q-target)))
        data.extend(weight*grad.ravel())
        rows.extend([len(rhs)]*2*n)
        cols.extend((2*idx[:,None]+np.arange(2)).ravel())
        rhs.append(weight*(target-q))
    return sparse.csr_matrix((data,(rows,cols)),shape=(len(rhs),2*len(bases))),np.array(rhs)


def _spans(net, edge, chart, u, n, xy):
    """Distance to the first other side in each direction along each profile."""
    verts = []
    for c in net.edges()[edge]:
        ring = net.cells[c]
        verts.extend([(i,j) for i,j in zip(ring, ring[1:]+ring[:1]) if {i,j}!=set(edge)])
    a, b = np.array([[(net.xyz[k]-chart.origin)@chart.basis for k in e] for e in verts]).transpose(1,0,2)
    along = ((xy[:,None]-a)@u)
    denom = (b-a)@u
    f = along/np.where(abs(denom)>1.e-6,denom,np.nan)
    w = (a-xy[:,None])@n+f*((b-a)@n)
    w = np.where((f>=0)&(f<=1),w,np.nan)
    return np.stack([np.where(sign*w>.05,sign*w,10.).min(1) for sign in (-1,1)],1)


def peaks(values, span, p, *, scale=1.):
    """Sub-sample peak, rise, width and confidence per transverse profile."""
    count = len(values)
    i = np.arange(count)[:,None]
    center = values.shape[1]//2
    radius = int(round(p.max_shift/p.step))
    offset = np.arange(-radius,radius+1)
    shift = offset*p.step
    index = center+offset
    left = span[:,0,None]+shift
    right = span[:,1,None]-shift
    flank = np.clip(.46*np.minimum(left,right),.65*scale,1.25*scale) if p.adaptive else np.ones_like(left)
    delta = np.rint(flank/p.step).astype(int)
    # Light smoothing of individual intensity profiles retains close parallel ridges.
    y = .25*values[:,:-2]+.5*values[:,1:-1]+.25*values[:,2:]
    q = index-1
    val = y[i,q]
    base = np.maximum(y[i,q-delta],y[i,q+delta])
    rise = val-base
    strength = np.clip(rise, -.2,.55)+.13*np.clip(val,0,1.3)
    allowed = (np.minimum(left,right)>.50*scale) if p.adaptive else np.ones_like(strength,bool)
    if p.crest_only:
        # A saturated ridge can otherwise select a shoulder closer to the old side.
        allowed &= (val>=y[i,q-1]) & (val>=y[i,q+1]) & (val>base)
    score = np.where(allowed&np.isfinite(strength),strength-.085*shift**2,-np.inf)
    pick = score.argmax(1)
    rows = np.arange(count)
    # Interpolate a concave peak. A monotone flank is not a membrane center.
    a,b,c = [y[rows,q[pick]+d] for d in (-1,0,1)]
    uv = .5*(c-a)/np.maximum(2*b-a-c,1.e-6)
    result = shift[pick]+p.step*np.clip(uv,-.5,.5)
    amplitude = rise[rows,pick]
    above = y>(b-.5*amplitude)[:,None]
    coord = np.arange(y.shape[1])-q[pick,None]
    left = np.where((coord<0)&~above,coord,-y.shape[1]).max(1)
    right = np.where((coord>0)&~above,coord,y.shape[1]).min(1)
    width = p.step*(right-left-1)
    weight = np.clip((amplitude-.02)/.23,0,1)*np.clip((b-.16)/.40,0,1)
    weight *= np.clip(.065/(np.maximum(a,c)-b+.065).clip(.01),.1,1.)
    ok = np.isfinite(score[rows,pick]+weight+result)
    return np.where(ok,result,0.), np.where(ok,weight,0.), np.where(ok,width,np.nan)


def profiles(net, field, p, keys=None):
    """Measure all sides in the original tangent charts, independently of occupancy."""
    edges = list(net.edges()) if keys is None else list(keys)
    t = np.linspace(.13,.87,p.samples)
    radius = int(round(p.max_shift/p.step))+int(np.ceil(1.25/p.step))+2
    offsets = np.arange(-radius,radius+1)*p.step
    raw, spans, axis, length = [], [], [], []
    for edge in edges:
        chart = net.chart_for_edge(edge)
        a,b = [(net.xyz[k]-chart.origin)@chart.basis for k in edge]
        u = unit(b-a)
        n = np.array([-u[1],u[0]])
        center = a+t[:,None]*(b-a)
        if p.adaptive:
            spans.append(_spans(net,edge,chart,u,n,center))
        xy = center[:,None]+offsets[:,None]*n
        raw.append(chart.sample(xy.reshape(-1,2),field).reshape(len(t),-1))
        axis.append(chart.basis@n)
        length.append(np.linalg.norm(b-a))
    y = np.concatenate(raw)
    span = np.concatenate(spans) if p.adaptive else np.full((len(y),2),10.)
    scale = 1.
    if p.compressed_profiles and net.shape_metric is not None:
        # A profile running across a compressed cell should sample its flanks
        # closer to the crest. A parallel profile keeps its physical spacing.
        metric = net.shape_metric
        midpoints = np.array([.5*(net.xyz[i]+net.xyz[j]) for i,j in edges])
        ids = metric.tree.query(midpoints)[1]
        projection = np.einsum('ij,ij->i',metric.field['direction'][ids],np.asarray(axis))
        ratio = np.maximum(1.,metric.ratio[ids])
        scale = np.maximum(.5,1./np.sqrt(1+(ratio**2-1)*projection**2))
        scale = np.repeat(scale,len(t))[:,None]
    pos, weight, width = peaks(y,span,p,scale=scale)
    shape = (len(edges),len(t))
    return dict(edges=np.asarray(edges), t=t, axis=np.asarray(axis), length=np.asarray(length),
                pos=pos.reshape(shape), weight=weight.reshape(shape), width=width.reshape(shape))


def motion(net, data, p):
    """Joint robust least squares on the shared graph, two tangent DOFs per corner."""
    ids = np.array(net.used_corners())
    lookup = np.full(ids.max()+1,-1,int)
    lookup[ids] = np.arange(len(ids))
    edges = lookup[data['edges']]
    t = data['t']
    uv = np.stack([net.node_charts[k].basis for k in ids])
    # A displacement at a corner contributes to all of its incident walls.
    project = np.einsum('ed,eidk->eik',data['axis'],uv[edges])
    weights = np.array([1-t,t]).T
    block = project[:,None]*weights[:,:,None]
    cols = (2*edges[:,:,None]+np.arange(2)).reshape(-1,4)
    row = np.arange(len(edges)*len(t)).reshape(len(edges),len(t),1)
    A = sparse.coo_matrix((block.ravel(), (np.broadcast_to(row, (*row.shape[:2],4)).ravel(),
                            np.broadcast_to(cols[:,None], (*row.shape[:2],4)).ravel())),
                          shape=(row.size, 2*len(ids))).tocsr()
    # Coherence is measured in XYZ, even when adjacent charts rotate.
    diff = uv[edges]*np.array([1.,-1.])[None,:,None,None]
    diff = diff.transpose(0,2,1,3).reshape(-1,4)
    D = sparse.coo_matrix((diff.ravel(),(np.arange(len(diff)).repeat(4),
                          np.repeat(cols,3,axis=0).ravel())),shape=(len(diff),A.shape[1])).tocsr()
    penalty = p.anchor*sparse.eye(A.shape[1],format='csr')
    if p.joint:
        penalty += p.coupling*(D.T@D)
        if p.brace:
            short = np.clip((2.25-data['length'])/1.5,0,1)**2
            penalty += p.brace*(D.T@D.multiply(np.repeat(short,3)[:,None]))
    gradient = 0.
    if p.compactness:
        J,residual = shape_system(net,lookup,uv)
        penalty += p.compactness*(J.T@J)
        gradient = p.compactness*(J.T@residual)
    target = data['pos'].ravel()
    weight = (data['weight'] * np.sqrt(data['length'].clip(.3,8.))[:,None]/len(t)).ravel()
    x = np.zeros(A.shape[1])
    for _ in range(4):
        residual = target-A@x
        robust = weight*np.minimum(1.,p.huber/np.maximum(abs(residual),1.e-6))
        H = A.T@A.multiply(robust[:,None]) + penalty
        if not p.joint:
            # One independent 2D fit per junction, with neighboring corners fixed.
            entries = H.tocoo()
            take = entries.row//2 == entries.col//2
            H = sparse.csr_matrix((entries.data[take], (entries.row[take],entries.col[take])), shape=H.shape)
        x = spsolve(H.tocsc(), A.T@(robust*target)+gradient)
    return ids, x.reshape(-1,2)


def apply_motion(net, ids, delta, limit=1.6, *, trace=None, guard=None, boundary=frozenset()):
    """Backtrack only failing neighborhoods. Keep the rest of the graph moving."""
    trial = net.clone()
    anchors = np.array([net.anchors[k] for k in ids])
    uv = np.array([net.coordinates[k] for k in ids])
    step = delta.copy()
    if guard is not None and guard.project:
        step = guard.clip_steps(net,ids,step)
    if boundary:
        step[np.isin(ids, list({k for edge in boundary for k in edge}))] = 0.
    baseline = {c:net.cell_shape(c)['area'] for c in net.cells}
    for iteration in range(15):
        pts = uv+step
        bound = np.maximum(limit,np.linalg.norm(uv,axis=1))
        pts *= np.minimum(1.,bound/np.linalg.norm(pts,axis=1).clip(.001))[:,None]
        bad = set()
        for k,pos,anchor,moving in zip(ids,pts,anchors,np.any(step!=0,axis=1)):
            if not moving:
                trial.xyz[k],trial.coordinates[k] = net.xyz[k],net.coordinates[k]
                continue
            x = trial.node_charts[k].lift(pos)[0]
            if not np.isfinite(x).all() or np.linalg.norm(x-anchor)>1.25*limit:
                bad.add(k)
                continue
            trial.xyz[k],trial.coordinates[k] = x,pos
        for c,ring in trial.cells.items():
            shape = trial.cell_shape(c)
            if not shape['valid'] or shape['area']<min(6.,baseline[c]*.68):
                bad.update(ring)
        if trace is not None:
            trace.append(dict(iteration=iteration, invalid_cell_nodes=len(bad)))
        for e in trial.edges():
            try:
                trial.edge_line(e)
            except poly.ChartError:
                bad.update(e)
        for e in poly.crossing_edges(trial):
            bad.update(e)
        if guard is not None:
            bad.update(guard.failures(trial))
        if trace is not None:
            trace[-1].update(total_nodes=len(bad))
        if not bad:
            joint_fit.validate_geometry(trial,boundary=boundary)
            return trial
        if iteration>=5:
            # A frozen junction can conflict with its moving neighbors. Extend
            # the fixed patch ring until all seams of the original fit close.
            bad = {k for ring in trial.cells.values() if bad.intersection(ring) for k in ring}
        step[np.isin(ids,list(bad))] *= .5 if iteration<5 else 0.
    raise poly.ChartError('Could not retain a valid surface during joint motion')


def fit(net, field, p, *, guides=None, influence=0., guard=None, boundary=frozenset()):
    """Return each iteration independently for paired comparisons."""
    base = net
    for _ in range(p.iterations):
        data = profiles(net,field,p)
        if guides is not None and influence:
            combine(data,base,net,guides,influence,p.protect_peaks)
        ids,delta = motion(net,data,p)
        net = apply_motion(net,ids,delta,guard=guard,boundary=boundary)
        yield net,data



def combine(data, original, net, guides, influence, protect_peaks=False):
    """Add independent 3D offsets to a local profile. Downweight divergent traces."""
    np.testing.assert_array_equal(data['edges'],guides['edges'])
    t = data['t']
    axis = data['axis']
    def interp(x):
        row = np.reshape(x,(len(axis),-1))
        return np.array([np.interp(t,guides['t'],values) for values in row])
    n = guides['normal'].reshape(len(axis),-1,3)
    direction = dot(n,axis[:,None])
    target = interp(guides['offset']*direction.ravel())
    moved = np.array([[net.xyz[k]-original.xyz[k] for k in e] for e in data['edges']])
    target -= dot(moved,axis[:,None]) @ np.stack([1-t,t])
    # Agreement with the surface observation limits capture by a parallel wall.
    distance = abs(target-data['pos'])
    weight = interp(guides['confidence'])*influence
    weight *= np.exp(-.6*distance**2)*np.minimum(1.,1./abs(target).clip(.01))
    if protect_peaks:
        # Distant 3D maxima have little authority where the surface peak is sharp.
        strong = data['weight']*np.clip(1.7-np.nan_to_num(data['width'],nan=2.),.15,1.)
        weight *= (1.-.83*strong)*np.exp(-1.5*strong*distance**2)
    total = data['weight']+weight
    data['pos'] = (data['pos']*data['weight']+target*weight)/total.clip(1.e-6)
    data['weight'] = total.clip(0.,1.4)


def bend(net, field, p):
    """Test one smooth signed deflection per side. The two endpoints remain fixed."""
    if p.bend<=0:
        return net, []
    data = profiles(net,field,p)
    t = data['t']
    basis = 4*t*(1-t)
    trial = net.clone()
    log = []
    for edge,pos,weight,length in zip(data['edges'],data['pos'],data['weight'],data['length']):
        if length<3. or weight.mean()<.28:
            continue
        limit = min(p.bend,.105*length)
        shift = np.clip(np.sum(weight*basis*pos)/(.8+np.sum(weight*basis**2)), -limit,limit)
        if abs(shift)<.14 or np.sum(weight[(pos*shift)>0])<.70*weight.sum():
            continue
        key = tuple(edge)
        chart = net.chart_for_edge(key)
        a,b = [(net.xyz[k]-chart.origin)@chart.basis for k in key]
        n = unit(np.array([a[1]-b[1],b[0]-a[0]]))
        def curve(t,depth):
            return a+t[:,None]*(b-a)+(4*depth*t*(1-t))[:,None]*n
        center = chart.sample(curve(t,shift),field)
        straight = chart.sample(curve(t,0.),field)
        gain = np.nan_to_num(center-straight).clip(-.35,.35)
        if gain.mean()<.024 or np.mean(gain<-.08)>.16:
            continue
        nodes = chart.lift(curve(np.linspace(0,1,7),shift))
        if not np.isfinite(nodes).all():
            continue
        try:
            pieces,faces = zip(*[chart.line(u,v) for u,v in zip(nodes,nodes[1:])])
        except poly.ChartError:
            continue
        trial.saved_curves[key] = (np.concatenate(pieces),np.concatenate(faces))
        log.append(dict(i=key[0],j=key[1],bend_um=shift,mean_gain=gain.mean()))
    conflicts = poly.crossing_edges(trial)
    for edge in conflicts:
        if edge in net.saved_curves:
            trial.saved_curves[edge] = net.saved_curves[edge]
        else:
            trial.saved_curves.pop(edge,None)
    joint_fit.validate_geometry(trial)
    return trial,[r for r in log if (r['i'],r['j']) not in conflicts]


class PreserveOwners:
    """Zero tolerance for a change of containment, even for an unassigned projection."""
    def __init__(self,net,positions,owners,margin=.5,min_edge=0.,project=False):
        from scipy.spatial import cKDTree
        self.positions = np.asarray(positions)
        self.owner = np.asarray(owners)
        self.tree = cKDTree(positions)
        self.margin = margin
        self.edges = np.array(list(net.edges()))
        self.floor = np.minimum(self.lengths(net),min_edge)
        self.project = project
        self.cells = np.array(sorted(net.cells))
        self.checked = {}
        self.members = {c:np.flatnonzero(self.owner==c) for c in self.cells}
        self.quality = {}
        for c in self.cells:
            s = net.cell_shape(c)
            self.quality[c] = (s['shape_index'],s['area'])
        self.minimum = np.full(len(owners),margin)
        rows,_,dist = self.distances(net)
        np.minimum.at(self.minimum,rows,dist*.96)
        self.validate(net)

    def lengths(self,net):
        return np.linalg.norm([net.xyz[j]-net.xyz[i] for i,j in self.edges],axis=1)

    def clip_steps(self,net,ids,step):
        """Project the proposed motion onto linearized side length constraints.

        Share the correction between the two adjacent tangent frames. A small
        clearance compensates for the subsequent nonlinear lift to the mesh.
        """
        lookup = np.full(ids.max()+1,-1,int)
        lookup[ids] = np.arange(len(ids))
        pair = lookup[self.edges]
        xyz = np.array([net.xyz[k] for k in ids])
        uv = np.array([net.node_charts[k].basis for k in ids])
        line = xyz[pair[:,1]]-xyz[pair[:,0]]
        size = np.linalg.norm(line,axis=1)
        g = np.einsum('ed,eidk->eik',unit(line),uv[pair])*np.array([-1.,1.])[:,None]
        inv_mass = 1./np.sum(g*g,axis=(1,2)).clip(.05)
        delta = step.copy()
        for _ in range(8):
            deficit = self.floor+.025-size-np.sum(delta[pair]*g,axis=(1,2))
            active = deficit>1.e-5
            if not active.any():
                break
            move = (.85*deficit[active]*inv_mass[active])[:,None,None]*g[active]
            np.add.at(delta,pair[active],move)
        return delta

    def distances(self,net):
        # Triangle-clipped lines preserve nonplanar bends and shared endpoints.
        chunks,labels = [],[]
        for j,key in enumerate(self.edges):
            try:
                line,_ = net.edge_line(tuple(key))
            except poly.ChartError:
                continue
            chunks.append(line)
            labels.extend([j]*len(line))
        line = np.concatenate(chunks)
        u = line[:,0]
        vec = line[:,1]-u
        near = self.tree.query_ball_point(u+.5*vec,.5*np.linalg.norm(vec,axis=1)+self.margin)
        rows = np.concatenate(near).astype(int)
        idx = np.repeat(np.arange(len(near)),list(map(len,near)))
        d,v = self.positions[rows]-u[idx],vec[idx]
        frac = (dot(d,v)/dot(v,v).clip(1.e-12)).clip(0,1)
        return rows,np.asarray(labels)[idx],np.linalg.norm(d-frac[:,None]*v,axis=1)

    def failures(self,net):
        from .nucleus_assignment import PatchRegion
        rows,idx,dist = self.distances(net)
        bad = set(self.edges[idx[dist<self.minimum[rows]-1.e-7]].ravel())
        if np.any(self.floor):
            bad.update(self.edges[self.lengths(net)<self.floor-1.e-7].ravel())
        for c,(q,area) in self.quality.items():
            cycle = net.cells[c]
            key = np.array([net.xyz[j] for j in cycle]).tobytes()
            if self.checked.get(c)==key:
                continue
            shape = net.cell_shape(c)
            if (not shape['valid'] or shape['shape_index']>max(4.35,q+.16)
                    or not .72*area<shape['area']<1.38*area):
                bad.update(cycle)
                continue
            # A large step can jump over a point without reducing its final clearance.
            try:
                region = PatchRegion(net,c)
                near = np.asarray(self.tree.query_ball_point(region.center,region.radius+1.e-5),int)
                seen = np.sort(near[region.contains(self.positions[near])])
                if not np.array_equal(seen,self.members[c]):
                    bad.update(cycle)
                    continue
            except ValueError:
                bad.update(cycle)
                continue
            self.checked[c] = key
        return bad

    def validate(self,net):
        index = joint_fit.validated_index(net)
        owner,hits = index.locate(self.positions)
        if not (hits==1).all() or not np.array_equal(owner,self.owner):
            raise ValueError(f'Projection changed patches at rows {np.where(self.owner!=owner)[0][:10]}')

    def check_bends(self,net,trial,log):
        """Suppress local bends that cut into previously clear nucleus margins."""
        corrections = {(r['i'],r['j']):r for r in log}
        rows,idx,dist = self.distances(trial)
        def undo(key):
            if key in corrections:
                if key in net.saved_curves:
                    trial.saved_curves[key] = net.saved_curves[key]
                else:
                    trial.saved_curves.pop(key,None)
                del corrections[key]
        for e in self.edges[idx[dist<self.minimum[rows]-1.e-7]]:
            undo(tuple(e))
        # A small bend can still pass over a projection with tiny initial clearance.
        index = joint_fit.PatchIndex(trial)
        owner,hits = index.locate(self.positions)
        shifted = (owner!=self.owner)|(hits!=1)
        uncertain = set(self.owner[shifted])|set(owner[shifted])|set(index.errors)
        for key in list(corrections):
            if uncertain.intersection(net.edges()[key]):
                undo(key)
        joint_fit.validate_geometry(trial)
        self.validate(trial)
        return list(corrections.values())

