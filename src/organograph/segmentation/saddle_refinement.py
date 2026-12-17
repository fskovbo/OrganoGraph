"""Local Bcat refitting in principal-curvature coordinates, on the original mesh."""
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.linalg import eigh
from scipy.spatial import cKDTree

from . import local_reconstruction as local, tissue_walls as walls
from .local_reconstruction import na, topo, poly
from .bcat_anomaly import polygon_aspect


def principal(xyz,normal):
    """Fit a Monge patch. A convex sphere with outward normals has positive curvature."""
    basis = poly._basis(normal)
    x,y = ((xyz-xyz.mean(0))@basis).T
    height = (xyz-xyz.mean(0))@normal
    matrix = np.column_stack((x*x/2,x*y,y*y/2,x,y,np.ones(len(x))))
    if len(x)<8 or np.linalg.matrix_rank(matrix)<6:
        raise ValueError('Insufficient surface for principal directions')
    a,b,c,u,v,_ = np.linalg.lstsq(matrix,height,rcond=None)[0]
    tangents = basis+normal[:,None]*[u,v]
    k,axes = eigh(-np.array([[a,b],[b,c]])/np.sqrt(1+u*u+v*v),tangents.T@tangents)
    return k,tangents@axes


def metric(direction,normal,stretch):
    """Area-preserving correction in this cell's tangent frame."""
    compressed = poly._unit(direction-normal*(normal@direction))
    return np.stack((compressed*np.sqrt(stretch),np.cross(normal,compressed)/np.sqrt(stretch)),1)


def geometry(net,areas):
    """Estimate the frame on the connected side of a fold containing the polygon."""
    scale = areas.set_index('patch')
    rows = []
    for c,ring in net.cells.items():
        origin = np.mean([net.xyz[j] for j in ring],0)
        normal = net.cell_normals[c]
        local_xyz = net.geometry.chart(origin,10.,normal).xyz-origin
        nearby = (abs(local_xyz@normal)<4.)&(np.linalg.norm(local_xyz,axis=1)<=10.)
        k,axes = principal(local_xyz[nearby],normal)
        patch = scale.loc[c]
        # An inward offset d changes the two lengths approximately by (1 - d*k).
        # Stay well short of focal points. Only remove the directional distortion.
        d = np.clip(.32*patch.thickness_um,3.,7.) if np.isfinite(patch.thickness_um) else 5.
        stretch = np.clip((1-d*k[0])/max(.5,1-d*k[1]),1.,3.) if k[0]<0<k[1] else 1.
        xyz = np.array([net.xyz[j] for j in net.cells[c]])-origin
        uv = xyz@metric(axes[:,0],normal,1.)
        width = np.ptp(uv,axis=0)
        rows.append(dict(patch=c,k_min=k[0],k_max=k[1],K=k.prod(),stretch=stretch,
                         dx=axes[0,0],dy=axes[1,0],dz=axes[2,0],
                         width_ratio=width[1]/width[0],aspect=polygon_aspect(uv),
                         corrected=polygon_aspect(xyz@metric(axes[:,0],normal,stretch)),
                         target=patch.expected,ratio=patch.area/patch.expected,
                         donor=patch.donor,thickness=patch.thickness_um))
    return pd.DataFrame(rows).set_index('patch')


def sample_bands(basal,vol,field,grid):
    """Track four narrow Bcat bands in physical coordinates, with per-band local gain."""
    position = basal['sample_xyz'].astype(float,copy=True)
    guide = -basal['normals']
    observed = np.ones(len(guide),bool)
    near = cKDTree(position).query(position,k=60)[1]
    samples = []
    for k in range(1,17):
        vector = walls.unit(walls.lateral.sample(field,position,vol,grid))
        guide = np.where((walls.dot(guide,vector)>.2)[:,None],walls.unit(.3*guide+.7*vector),guide)
        position += .5*guide
        intensity = walls._sample(vol,position)
        if k>=5:
            observed &= np.isfinite(intensity)
        samples.append(np.where(observed,intensity,np.nan))
    bands = []
    for start in (2,5,8,12):
        a = np.array(samples[start:start+4])
        ok = np.isfinite(a).sum(0)
        values = np.nansum(a,axis=0)/ok.clip(1)
        pool = np.where(ok[near]>=3,values[near],np.nan)
        pool[:,0] = values
        low,high = np.nanpercentile(pool,[20,90],axis=1)
        bands.append(np.where(ok>=3,((values-low)/np.maximum(high-low,450.)).clip(0,2.),np.nan))
    return np.stack(bands,1)


def _sample(chart,uv,field):
    """Reuse triangle lookup across the optimized signal and all depth bands."""
    faces,w = chart.barycentric(uv.reshape(-1,2))
    ids = chart.vertex_ids[chart.triangles[faces]]
    return np.einsum('nk,nkd->nd',w,field[ids]).reshape(*uv.shape[:-1],field.shape[1])


def contrast(chart,ends,field):
    """Robust line contrasts against both sides. Exclude the two junctions."""
    d = ends[:,1]-ends[:,0]
    n = walls.unit(np.stack((-d[:,1],d[:,0]),1))
    center = ends[:,0,None]+np.linspace(.13,.87,15)[:,None]*d[:,None]
    xy = center[:,:,None]+np.array([0.,-.95,.95,-1.45,1.45])[:,None]*n[:,None,None]
    samples = _sample(chart,xy,field)
    values = samples[:,:,0]
    flank = .5*(samples[:,:,1:3]+samples[:,:,3:5])
    delta = values-flank.max(axis=2)
    rise = np.where(np.isfinite(delta),delta.clip(-.10,.35),-.10)
    return rise.mean(1),(delta>.045).mean(1),np.nan_to_num(values).clip(0,1.2).mean(1)


def _coords(net,c,geom,factor):
    p = geom.loc[c]
    return metric(p[['dx','dy','dz']].to_numpy(float),net.cell_normals[c],p.stretch**factor)


def _cost(uv):
    """Vectorized shape cost for a family of polygons in one tangent chart."""
    vec = np.roll(uv,-1,axis=1)-uv
    length = np.linalg.norm(vec,axis=2)
    area = .5*np.sum(uv[:,:,0]*vec[:,:,1]-uv[:,:,1]*vec[:,:,0],axis=1)
    q = length.sum(1)/np.sqrt(area.clip(.01))
    turn = np.arccos(np.clip(walls.dot(walls.unit(vec),walls.unit(np.roll(vec,1,axis=1))),-1,1))
    angle = np.mean(((turn-2*np.pi/uv.shape[1])/.85)**2,axis=1)
    return area,np.maximum(0,q-3.78)**2+.35*angle


def proposals(net,c,geom,field,*,factor=1.,step=.48):
    """Search all chord orientations, independent of the current number of nuclei."""
    region = na.PatchRegion(net,c)
    chart = region.chart
    edges = topo.cycle_edges(net.cells[c])
    n = len(edges)
    nodes = np.array([net.xyz[k] for k in net.cells[c]])
    frames = [_coords(net,c,geom,x) for x in (0.,factor)]
    coords = [(nodes-chart.origin)@axes for axes in frames]
    sites = []
    for edge in edges:
        length = np.linalg.norm(net.xyz[edge[1]]-net.xyz[edge[0]])
        f = np.linspace(.62,length-.62,max(2,int(length/step)+1))/max(length,.01)
        sites.append(na._edge_sites(net,edge,f) if length>=1.24 else np.empty((0,3)))
    target = geom.at[c,'target']
    cuts = []
    for i,j in combinations(range(n),2):
        if min(j-i,n-j+i)<2 or not (len(sites[i]) and len(sites[j])):
            continue
        x,y = np.meshgrid(np.arange(len(sites[i])),np.arange(len(sites[j])),indexing='ij')
        ends = np.stack((sites[i][x.ravel()],sites[j][y.ravel()]),axis=1)
        scores = []
        for axes,uv in zip(frames,coords):
            xy = (ends-chart.origin)@axes
            middle = np.broadcast_to(uv,(len(ends),*uv.shape))
            left = np.concatenate((xy[:,:1],middle[:,i+1:j+1],xy[:,1:]),1)
            right = np.concatenate((xy[:,1:],middle[:,j+1:],middle[:,:i+1],xy[:,:1]),1)
            a,loss_a = _cost(left)
            b,loss_b = _cost(right)
            scores.append(loss_a+loss_b)
        length = np.linalg.norm(ends[:,0]-ends[:,1],axis=1)
        smaller = np.minimum(a,b)
        viable = (smaller>max(6.,.15*target))&(length>=2.)
        balance = .18*np.log(a.clip(1)/b.clip(1))**2
        loss = np.minimum(scores[0],scores[1])+balance
        for k in np.flatnonzero(viable):
            cuts.append((i,j,ends[k],smaller[k],loss[k],scores[0][k]+balance[k]))
    if not cuts:
        return None
    ends = np.array([r[2] for r in cuts])
    uv = (ends-chart.origin)@chart.basis
    line = uv[:,0,None]+np.linspace(.06,.94,11)[:,None]*(uv[:,1,None]-uv[:,0,None])
    inside = region.path.contains_points(line.reshape(-1,2)).reshape(-1,11).all(1)
    # Distance to the actual old perimeter, including curved surface segments.
    a = region.uv
    vec = np.roll(a,-1,axis=0)-a
    points = line[:,2:-2,None]-a
    frac = (walls.dot(points,vec)/walls.dot(vec,vec).clip(1.e-10)).clip(0,1)
    clearance = np.linalg.norm(points-frac[...,None]*vec,axis=-1).min(-1).mean(-1)
    # Chunk barycentric lookup on unusually large outlines.
    table = [contrast(chart,v,field) for v in np.array_split(uv,1+len(uv)//1000)]
    rise,cov,signal = [np.concatenate(a) for a in zip(*table)]
    return dict(cuts=cuts,uv=uv,ends=ends,chart=chart,inside=inside,rise=rise,cov=cov,
                signal=signal,clearance=clearance,field=field)


def _follow(bank,indices):
    """Track one translating line across bands, penalizing displacement and rapid bends."""
    uv = bank['uv'][indices]
    d = uv[:,1]-uv[:,0]
    n = walls.unit(np.stack((-d[:,1],d[:,0]),1))
    shifts = np.arange(-5,6)*.25
    offsets = uv[:,None]+shifts[None,:,None,None]*n[:,None,None]
    rise,cov,signal = contrast(bank['chart'],offsets.reshape(-1,2,2),bank['field'][:,1:])
    response = (rise+.19*cov+.06*signal).reshape(len(uv),len(shifts),4)
    value = response-.07*shifts[None,:,None]**2
    jump = np.abs(shifts[:,None]-shifts)
    penalty = np.where(jump>.5,np.inf,.4*jump**2)
    cumulative,parents = value[:,:,0],[]
    for k in range(1,4):
        trial = cumulative[:,:,None]-penalty
        parents.append(trial.argmax(1))
        cumulative = trial.max(1)+value[:,:,k]
    ix = np.arange(len(uv))
    best = [cumulative.argmax(1)]
    for previous in reversed(parents):
        best.append(previous[ix,best[-1]])
    pick = np.stack(best[::-1],axis=1)
    def gather(a):
        return np.take_along_axis(a.reshape(response.shape),pick[:,None,:],axis=1)[:,0]
    return gather(value),gather(cov),shifts[pick]


def _votes(q,c,bank,rows):
    """Reward agreement with a measured wall. Never require a projected nucleus on each side."""
    chart = bank['chart']
    ids = np.flatnonzero(q.owner==c)
    xy = (q.xyz[ids]-chart.origin)@chart.basis
    ends = bank['uv']
    d = walls.unit(ends[:,1]-ends[:,0])
    cross = np.column_stack((-d[:,1],d[:,0]))
    dist = np.einsum('nkd,nd->nk',xy-ends[:,0,None],cross)
    room = np.min(abs(dist),axis=1) if len(ids) else np.ones(len(d))
    separates = np.zeros(len(d),bool)
    evidence = np.zeros(len(d))
    for l,r in combinations(range(len(ids)),2):
        i,j = ids[l],ids[r]
        opposite = dist[:,l]*dist[:,r]<0.
        separates |= opposite
        row = rows.get((i,j))
        vote = np.full(len(d),.025*float(q._separate(i,j)))
        if row is not None:
            mid = np.array([row.basal_x,row.basal_y,row.basal_z])
            along = np.array([row.basal_tx,row.basal_ty,row.basal_tz])
            u = bank['ends'][:,0]
            line = bank['ends'][:,1]-u
            pos = np.clip(walls.dot(mid-u,line)/walls.dot(line,line).clip(.01),0.,1.)
            offset = np.linalg.norm(mid-u-pos[:,None]*line,axis=1)
            aligned = abs(walls.unit(line)@along)
            vote += .085*row.basal_score*aligned**2*np.exp(-.4*offset**2)
            vote += .023*(row.sheet=='lateral')
            if row.verdict=='Transverse' or row.sheet=='stack':
                vote -= .17
            if row.basal_status=='Existing edge' and row.verdict=='Continuous lateral':
                vote -= .055
        if q.partners.get(i)==j:
            vote -= .12
        evidence += opposite*vote
    return room,separates,evidence.clip(-.20,.12)


def rank(q,c,bank,rows):
    """Rank by a sustained rise in both the optimized projection and the narrow bands."""
    cuts = bank['cuts']
    net = q.net
    cycle = topo.cycle_edges(net.cells[c])
    n = len(cycle)
    count = np.array([j-i+2 for i,j,*_ in cuts])
    sides = (count<5).astype(float)+(n+4-count<5)
    neighbors = np.array([len(net.cells[next(k for k in net.edges()[e] if k!=c)]) for e in cycle])
    degree_cost = np.array([max(neighbors[i]-6,0)+max(neighbors[j]-6,0) for i,j,*_ in cuts])
    small,loss,plain = np.array([r[3:] for r in cuts]).T
    room,separated,votes = _votes(q,c,bank,rows)
    response = bank['rise']+.19*bank['cov']+.06*bank['signal']
    optimized = response[:,0]
    depth = response[:,1:]
    penalty = .014*sides+.009*degree_cost+.09*np.maximum(0,1.-small/15.)
    penalty += .035*(~separated)+.06*np.maximum(0.,1-room/.7)
    penalty += .095*np.maximum(0.,1.5-bank['clearance'])
    viable = bank['inside']&(room>.20)&(loss<6.)&(bank['clearance']>1.)
    rank0 = .6*optimized+.4*depth.mean(1)+votes-penalty-.021*loss
    shortlist = np.flatnonzero(viable)
    shortlist = shortlist[np.argsort(-rank0[shortlist])[:120]]
    straight = depth.copy()
    shifts = np.zeros_like(depth)
    coverage = bank['cov'][:,1:].copy()
    if len(shortlist):
        tracked,coverage[shortlist],shifts[shortlist] = _follow(bank,shortlist)
        depth[shortlist] = .25*straight[shortlist]+.75*tracked
    viable[:] = False
    viable[shortlist] = True
    # Drop each depth band in turn and vary the weight of the curvature prior.
    scores = []
    for bands,weight in [(depth,1.),*[(np.delete(depth,k,axis=1),1.) for k in range(4)],
                         (depth,.6),(depth,1.4)]:
        value = .54*optimized+.46*bands.mean(1)+votes-penalty-.021*weight*loss
        scores.append(np.where(viable,value,-np.inf))
    score = np.array(scores)
    iso = np.where(viable&(plain<6.),score[0]+.021*(loss-plain),-np.inf)
    return dict(score=score[0],winners=score.argmax(1),isotropic=iso,room=room,separated=separated,
                votes=votes,small=small,loss=loss,plain=plain,optimized=optimized,depth=depth.mean(1),
                coverage=coverage,shifts=shifts)


def attributes(bank,ranking,j):
    """Use unordered endpoints so reversing the chord has no effect on reproducibility."""
    p = bank['ends'][j]
    winners = bank['ends'][ranking['winners']]
    direct = np.linalg.norm(winners-p,axis=2).mean(1)
    reverse = np.linalg.norm(winners-p[::-1],axis=2).mean(1)
    i,k = bank['cuts'][j][:2]
    attrs = {a:ranking[a][j] for a in ('score','room','separated','votes','small','loss','plain','optimized','depth')}
    return dict(attrs,i=i,j=k,coverage=bank['cov'][j,0],rise=bank['rise'][j,0],
                supported_bands=int((ranking['coverage'][j]>=.47).sum()),
                drift=np.mean(abs(ranking['shifts'][j])),gap=bank['clearance'][j],
                consistent=int((np.minimum(direct,reverse)<1.15).sum()),
                isotropic=ranking['isotropic'][j],best_isotropic=ranking['isotropic'].max(),
                **{f'{side}_{axis}':v for side,xyz in zip('ab',p) for axis,v in zip('xyz',xyz)})


def edge_signal(net,edge,field,move=None):
    """Use a common frame for all alternatives to a shared side."""
    chart = net.chart_for_edge(edge)
    xyz = np.array([net.xyz[k] for k in edge])[None]
    if move is not None:
        k,positions = move
        xyz = np.repeat(xyz,len(positions),axis=0)
        xyz[:,edge.index(k)] = positions
    uv = (xyz-chart.origin)@chart.basis
    rise,cov,signal = contrast(chart,uv,field)
    return rise+.19*cov+.20*signal


def _vertex(q,k,dist,coords,field):
    """Move a shared junction only if its incident polygons retain every projection."""
    net = q.net
    edges = [e for e in net.edges() if k in e]
    cells = {c for e in edges for c in net.edges()[e]}
    if k not in net.node_charts:
        net.node_charts[k] = net.geometry.chart(net.xyz[k],4.)
    chart = net.node_charts[k]
    angles = np.arange(12)*np.pi/6.
    pos = np.vstack([[0.,0.],dist*np.stack((np.cos(angles),np.sin(angles)),axis=1)])
    uv = net.coordinates[k]+pos
    points = chart.lift(uv)
    points[0] = net.xyz[k]
    feasible = np.isfinite(points).all(1)&(np.linalg.norm(uv,axis=1)<1.65)
    points[~feasible] = points[0]
    motion = np.sum(uv**2,axis=1)
    cost = .11*motion
    support = np.zeros((len(points),field.shape[1]))
    for e in edges:
        other = net.xyz[next(j for j in e if j!=k)]
        size = np.linalg.norm(other-points,axis=1)
        feasible &= size>=min(size[0],.65)
        cost += .12*size
        support += edge_signal(net,e,field,(k,points))*np.sqrt(size[0])
        ids = np.flatnonzero(np.isin(q.owner,net.edges()[e]))
        if len(ids):
            chart_e = net.chart_for_edge(e)
            vec = (points-other)@chart_e.basis
            offset = (q.xyz[ids]-other)@chart_e.basis
            t = (vec@offset.T/walls.dot(vec,vec)[:,None].clip(.01)).clip(0,1)
            margin = np.linalg.norm(offset-t[...,None]*vec[:,None],axis=2)
            feasible &= (margin>=np.minimum(.28,margin[0]-.005)).all(1)
            cost += .85*np.sum(np.maximum(0.,.70-margin)**2,axis=1)
    for c in cells:
        ring = net.cells[c]
        polygon = np.array([net.xyz[j] for j in ring])
        xyz = np.broadcast_to(polygon,(len(points),*polygon.shape)).copy()
        xyz[:,ring.index(k)] = points
        xyz -= polygon.mean(0)
        area,base = _cost(xyz@coords[c][0])
        _,adjusted = _cost(xyz@coords[c][1])
        feasible &= area>=max(.76*area[0],min(8.,area[0]))
        cost += .22*np.minimum(base,adjusted)+.36*np.log(area.clip(1)/net.area_targets[c])**2
    # Reserve 6.5–8 µm to measure agreement outside the refitting band.
    delta = support-support[:1]
    benefit = .68*delta[:,0]+.32*delta[:,1:4].mean(1)-(cost-cost[0])
    feasible &= (benefit>.045)&(delta[:,0]>-.03)&(delta[:,1:4].mean(1)>-.07)
    for i in np.argsort(-benefit):
        if not feasible[i]:
            continue
        trial = net.clone()
        trial.xyz[k] = points[i]
        trial.coordinates[k] = uv[i]
        try:
            topo._feasible(trial,cells)
            local._members(trial,cells,q.xyz,q.owner,set())
        except ValueError:
            continue
        q.net = trial
        return float(benefit[i])
    return 0.


def refit(q,patches,geom,field,*,factor=1.,fixed=()):
    """Move only junctions incident on the selected region. The outside rim is fixed."""
    corners = {k for c in patches for k in q.net.cells[c]}-set(fixed)
    cells = {c for c,cycle in q.net.cells.items() if corners.intersection(cycle)}
    coords = {c:(_coords(q.net,c,geom,0.),_coords(q.net,c,geom,factor)) for c in cells}
    for c in cells:
        q.net.area_targets[c] = geom.at[c,'target']
    for step in (.95,.52,.28):
        for k in sorted(corners):
            _vertex(q,k,step,coords,field)


def perimeter(net,c,field):
    edges = topo.cycle_edges(net.cells[c])
    length = [np.linalg.norm(net.xyz[i]-net.xyz[j]) for i,j in edges]
    signal = np.array([edge_signal(net,e,field)[0] for e in edges])
    return np.average(signal,weights=length,axis=0)


def scan(q,patches,geom,field,rows):
    """Measure all eligible chord proposals and keep the best per patch for review."""
    log = []
    for c in patches:
        row = dict(parent=c,occupancy=int((q.owner==c).sum()),alternatives=0)
        log.append(row)
        bank = proposals(q.net,c,geom,field)
        if bank is None:
            continue
        ranked = rank(q,c,bank,rows)
        row['alternatives'] = int(np.isfinite(ranked['score']).sum())
        if row['alternatives']:
            row.update(attributes(bank,ranked,ranked['score'].argmax()))
    df = pd.DataFrame(log)
    for key in ('score','coverage','supported_bands','separated','consistent','votes','room','small'):
        if key not in df:
            df[key] = np.nan
    return df


def _split(q,c,proposal,*,claim):
    """Insert a measured divider without dragging the old shared sides or moving nuclei."""
    net = q.net
    points = np.array([[getattr(proposal,side+'_'+axis) for axis in 'xyz'] for side in 'ab'])
    edges = topo.cycle_edges(net.cells[c])
    i,j = int(proposal.i),int(proposal.j)
    trial,info = poly.split_proposal(net,c,i,j,points)
    for e,k in zip((edges[i],edges[j]),info['new_corners']):
        na._subdivide_curve(net,trial,e,k)
    child = info['cell_b']
    affected,_ = poly._affected(net,trial)
    topo._feasible(trial,affected)
    halves = local._members(trial,affected,q.xyz,q.owner,{c,child})
    if any(trial.cell_shape(k)['area']<6. for k in (c,child)):
        raise ValueError('Sliver')
    if c in q.assigned[halves[child][1]]:
        trial.cells[c],trial.cells[child] = trial.cells[child],trial.cells[c]
        halves[c],halves[child] = halves[child],halves[c]
    if c not in q.assigned[halves[c][1]]:
        raise ValueError('No established owner')
    region,ids = halves[child]
    assigned = -1
    if claim:
        if len(ids)!=1:
            raise ValueError('New side lacks a unique owner')
        extra = ids[0]
        if (extra in q.partners or q.protected[extra] or q.deferred[extra] or
                q.assigned[extra]>=0 or q.t.volume_flag[extra]=='stack'):
            raise ValueError('Owner needs layer review')
        # A point already close to an old side can be far from the new divider.
        # Keep the original-edge margin in the audit rather than moving the point.
        line,_ = trial.edge_line(info['new_edge'])
        vec = line[:,1]-line[:,0]
        offset = q.xyz[extra]-line[:,0]
        segment = np.clip(walls.dot(vec,offset)/walls.dot(vec,vec).clip(1.e-10),0.,1.)
        if np.linalg.norm(offset-vec*segment[:,None],axis=1).min()<.25:
            raise ValueError('Uncertain projection')
        assigned = int(extra)
    q.net = trial
    q.owner[ids] = child
    if assigned>=0:
        q.assigned[assigned] = child
        q.t.loc[assigned,['method','recovered']] = ['Curvature-supported wall',True]
    return child,assigned,info['new_edge']


def masked_edges(q,geom,field,exclude=(),count=32,seed=64):
    """Compare two matched searches on copies with a well-supported side removed."""
    from . import reconstruction_validation as validation
    valid = validation._eligible(q)
    pool = [(e,c,d) for e,(c,d) in sorted(q.net.edges().items())
            if c in valid and d in valid and c not in exclude and d not in exclude
            and min(geom.at[c,'K'],geom.at[d,'K'])<0 and q.net.edge_stats(e)['support']>=.65]
    log = []
    for ix in np.random.default_rng(seed).permutation(len(pool)):
        e,c,d = pool[ix]
        if geom.at[d,'K']<geom.at[c,'K']:
            c,d = d,c
        sample = validation._copy(q)
        try:
            validation._remove(sample,e,c,d,valid[c],valid[d])
        except ValueError:
            continue
        # The removed edge, 3D pair classification and original contact endpoints
        # are hidden until after proposal selection.
        for mode,factor in [('Isotropic',0.),('Directional',1.)]:
            row = dict(parent=c,neighbor=d,mode=mode,score=np.nan,error_um=np.nan,
                       separated=False,recovered=False)
            log.append(row)
            try:
                bank = proposals(sample.net,c,geom,field,factor=factor)
                if bank is None:
                    continue
                ranking = rank(sample,c,bank,{})
                idx = np.argmax(ranking['score'])
                if not np.isfinite(ranking['score'][idx]):
                    continue
                proposal = pd.Series(attributes(bank,ranking,idx))
                row.update(score=proposal.score,separated=proposal.separated)
                copy = validation._copy(sample)
                child,_,_ = _split(copy,c,proposal,claim=False)
                truth = na._edge_sites(q.net,e,np.linspace(0,1,25))
                error = validation._distance(copy.net,c,child,truth)
                row.update(error_um=error,recovered=bool(error<=1.5 and copy.owner[valid[d]]==child))
            except ValueError:
                continue
        if len(log)>=count*2:
            break
    return pd.DataFrame(log)


def _match_lines(first,second):
    a,b = [np.array([[getattr(row,s+'_'+k) for k in 'xyz'] for s in 'ab']) for row in (first,second)]
    return min(np.linalg.norm(a-b,axis=1).mean(),np.linalg.norm(a-b[::-1],axis=1).mean())


def _sensitivity(q,child,extra):
    """Fixed-wall sensitivity to a small registration error along each XYZ axis."""
    region = na.PatchRegion(q.net,child)
    xyz = q.xyz[extra]
    shifts = np.vstack((np.eye(3),-np.eye(3)))*.3
    uv = (xyz+shifts-region.chart.origin)@region.chart.basis
    return region.boundary_distance(xyz)[0],int(region.path.contains_points(uv).sum())


def margins(q,original):
    """Measure all occupants, including those left on the existing side of a split."""
    rows = []
    for i,c in original.items():
        patch = q.owner[i]
        margin,retained = _sensitivity(q,patch,i)
        rows.append(dict(parent=c,cell_id=q.t.cell_id[i],patch=patch,assigned=q.assigned[i],
                         margin_um=margin,retained_shifts=retained,depth_um=q.t.projection_um[i],
                         depth_flag=q.t.second_layer_flag[i],partner=q.t.partner_id[i]))
    return pd.DataFrame(rows)


def decisions(q,parents,geom,field,rows,original,refitted,threshold):
    """Keep ambiguous geometry separate, especially when it would create another vacancy."""
    prior = original.set_index('parent')
    out = []
    initial = q.net
    for row in refitted.sort_values('score',ascending=False).itertuples():
        c = row.parent
        log = dict(parent=c,stage='Refit',child=-1,new_owner='',margin_um=np.nan,
                   retained_shifts=0,drift_um=np.nan,reason='Insufficient evidence')
        out.append(log)
        if not row.alternatives or not prior.at[c,'alternatives']:
            continue
        if initial.cells[c]!=q.net.cells[c]:
            fresh = scan(q,[c],geom,field,rows).iloc[0]
            if not fresh.alternatives or _match_lines(row,fresh)>1.:
                log.update(reason='Sensitive to neighboring split')
                continue
            row = fresh
        drift = _match_lines(row,prior.loc[c])
        log['drift_um'] = drift
        if row.score<.20 or row.coverage<.45 or row.supported_bands<3:
            continue
        if row.consistent<6 or drift>1.3:
            log.update(reason='Unstable line')
            continue
        if not row.separated:
            log.update(stage='Candidate',reason='No separated owner')
            continue
        if row.score<threshold or row.votes<=0 or row.small<10.:
            log.update(stage='Candidate',reason='Small child or marginal evidence')
            continue
        try:
            child,extra,_ = _split(q,c,row,claim=True)
        except ValueError as exc:
            log.update(stage='Candidate',reason=str(exc))
            continue
        margin,retained = _sensitivity(q,child,extra)
        log.update(stage='Supported',child=child,new_owner=q.t.cell_id[extra],
                   margin_um=margin,retained_shifts=retained,reason='Separated owner with a measured wall')
    return pd.DataFrame(out).set_index('parent').loc[list(parents)].reset_index()


def preview(q,log,refitted,geom,field,rows):
    """Recompute a candidate if a neighboring split inserted a shared junction."""
    for r in refitted.sort_values('score',ascending=False).itertuples():
        mask = log.parent.eq(r.parent)&log.stage.eq('Candidate')
        if not mask.any():
            continue
        fresh = scan(q,[r.parent],geom,field,rows).iloc[0]
        if (not fresh.alternatives or _match_lines(r,fresh)>1. or fresh.score<.20 or
                fresh.coverage<.45 or fresh.supported_bands<3):
            log.loc[mask,['stage','reason']] = ['Refit','Sensitive to neighboring split']
            continue
        try:
            child,_,_ = _split(q,r.parent,fresh,claim=False)
            log.loc[mask,'child'] = child
        except ValueError as exc:
            log.loc[mask,['stage','reason']] = ['Refit',str(exc)]
    return log


def report(net,refit,patches,field):
    result = []
    for c in patches:
        old,new = [perimeter(g,c,field) for g in (net,refit)]
        ring = net.cells[c]
        moves = [np.linalg.norm(net.xyz[k]-refit.xyz[k]) for k in ring]
        result.append(dict(parent=c,moved=int(np.sum(np.array(moves)>.01)),max_move_um=max(moves),
                    original=old[0],refit=new[0],gain=new[0]-old[0],near_gain=np.mean((new-old)[1:4]),
                    deep_gain=new[-1]-old[-1],original_area=net.cell_shape(c)['area'],
                    refit_area=refit.cell_shape(c)['area']))
    return pd.DataFrame(result)

