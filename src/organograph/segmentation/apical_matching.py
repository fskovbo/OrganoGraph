"""Area-aware matching of independent surfaces and basal-guided hole completion."""
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment


def adjacency(ids,edges):
    graph = {int(i):set() for i in ids}
    for a,b in edges:
        if a in graph and b in graph and a!=b:
            graph[a].add(b)
            graph[b].add(a)
    return graph


def regularity(sides,q):
    """The circle limit is 3.545 and a regular hexagon has q ≈ 3.72."""
    return np.exp(-.84*np.maximum(0,q-3.78)-.18*abs(sides-6))


def accepted(p):
    """Flag unresolved regions before collecting any basal correspondences."""
    geometry = (p.q<=5.05) & p.sides.between(4,8) & p.relative_area.between(.28,2.7)
    size = p.area_um2>=3.2
    contrast = (p.ridge_fraction>=.20) & (p.support>=.25) & (p.coverage>=.43)
    coherent = (p.weak_fraction<.45) & (p.observed>=.75)
    return np.select([~size,~geometry,~contrast,~coherent],
                     ['small','irregular','weak','incomplete'],default='fitted')


def secure(b,a,bg,ag,iou,distance,nuclear,*,strict,lookahead=True,inside=None,adaptive=False):
    """Assign each real polygon at most once. Never use an artificial marker as evidence.

    Each round solves a rectangular assignment including an explicit no-match
    alternative. Regular, well-supported fits reserve basal IDs first. Then
    rematch remaining polygons against the unoccupied IDs and locked neighbors.
    """
    base = b.index.to_numpy()
    apex = a.index.to_numpy()
    if any(x.shape!=(len(b),len(a)) for x in (iou,distance,nuclear)):
        raise ValueError('Pair scores and patch tables disagree')
    if not b.index.is_unique or not a.index.is_unique:
        raise ValueError('Duplicate patch ID')
    # Normalize distance by the physical radius of the proposed apical cell.
    radius = np.sqrt(a.area_um2.to_numpy()/np.pi).clip(1.05,4.)
    d = distance/radius
    if adaptive:
        # A long narrow transported outline can span a neck while its center
        # is far from the bulk of its area. Discount the center only when
        # the two actual polygons have substantial common area.
        severity = ((b.mapped_q.to_numpy()[:,None]-5.)/3.).clip(0,1)
        evidence = ((iou-.06)/.22).clip(0,1)
        d = d/(1.+3.*severity*evidence)
    close = np.exp(-.75*d*d)
    marker = np.where(np.isfinite(nuclear),np.exp(-.85*(nuclear/radius)**2),close)
    degree = abs(b.sides.to_numpy()[:,None]-a.sides.to_numpy())
    quality = np.sqrt(b.regularity.to_numpy()[:,None]*a.regularity.to_numpy())
    area = abs(np.log(b.projected_area.to_numpy()[:,None]/a.area_um2.to_numpy()))
    value = (.52*iou+.24*close+.14*marker+.06*quality+.04*np.exp(-area)
             -(.052 if strict else .009)*degree)
    eligible = ((iou>.035)|((d<1.30)&(marker>.35))) & (d<2.8)
    if adaptive:
        eligible |= (severity>.15)&(iou>=.16)
    if lookahead and not strict:
        # Offer neighboring alternatives to avoid consuming the only candidate
        # of a less regular polygon. An implausibly distant cell remains out.
        eligible |= ((d<1.78)&(distance<4.2)&((iou>.005)|(marker>.5)))
    if inside is not None:
        # A tracked point is an extra vote, never a compulsory assignment.
        if inside.shape!=value.shape:
            raise ValueError('Nucleus membership must match the candidate table')
        single = inside.sum(0)==1
        vote = inside*(.13+.14*single)
        value += vote
        eligible |= inside & (d<2.8) & (distance<6.)
    if strict:
        # A target is a landmark for an intact network. Its exact footprint
        # can only be kept when every incident contact is also compatible.
        eligible &= degree<=1
    fitted = a.reason.eq('fitted').to_numpy()
    used,links = {},{}
    rows = []
    for phase,(regular,minimum) in enumerate(((.70,.47),(.52,.34),(.32,.23),(0.,.135)),1):
        while True:
            ii = np.flatnonzero(~np.isin(base,list(used)))
            ready = a.regularity.to_numpy()>=regular
            jj = np.flatnonzero(fitted & (ready | lookahead) & ~np.isin(apex,list(links)))
            if not len(ii) or not len(jj):
                break
            v = np.where(eligible[np.ix_(ii,jj)], value[np.ix_(ii,jj)], -10.)
            def agreement(i,j):
                left = {used[k] for k in bg[base[i]] if k in used}
                right = ag[apex[j]].intersection(links)
                return len(left&right),len(left^right)
            for x,y in np.argwhere(v>0.):
                good,bad = agreement(ii[x],jj[y])
                if strict and bad:
                    v[x,y] = -10.
                else:
                    v[x,y] += .045*min(good,3)-.021*bad
            # Keep a provisional solution for the weaker cells but commit
            # only this phase's regular and confident pairs.
            if lookahead:
                v += np.where(v>.115,.14,0.)
            costs = np.vstack((v,np.full((len(jj),len(jj)),.115 if lookahead else minimum)))
            r,c = linear_sum_assignment(costs,maximize=True)
            if lookahead:
                v -= np.where(v>.115,.14,0.)
            proposals = [(v[x,y],int(ii[x]),int(jj[y])) for x,y in zip(r,c)
                         if x<len(ii) and ready[jj[y]] and v[x,y]>minimum]
            count = 0
            for score,i,j in sorted(proposals,key=lambda x:(-a.regularity.iloc[x[2]],-x[0],x[1])):
                good,bad = agreement(i,j)
                if strict and bad:
                    continue
                used[base[i]] = apex[j]
                links[apex[j]] = base[i]
                rows.append(dict(basal=base[i],apical=apex[j],phase=phase,order=len(rows),merit=score,
                                 iou=iou[i,j],distance_um=distance[i,j],nucleus_um=nuclear[i,j],
                                 degree_difference=degree[i,j],consistent=good,conflicts=bad))
                count += 1
            if count==0:
                break
    columns = ['basal','apical','phase','order','merit','iou','distance_um','nucleus_um',
               'degree_difference','consistent','conflicts']
    return pd.DataFrame(rows,columns=columns)



def pair_remaining(b,a,locked,iou,distance,nuclear):
    """Stress test for the cost of requiring an ID for every fitted polygon.

    Keep the accepted pairs intact. Additional IDs are always provisional,
    including when the least expensive available partner is nearby.
    """
    ii = ~b.index.isin(locked.basal)
    jj = a.reason.eq('fitted').to_numpy() & ~a.index.isin(locked.apical)
    overlap = iou[ii][:,jj]
    d = distance[ii][:,jj]
    n = nuclear[ii][:,jj]
    # Penalize long jumps. A measured track can support a large displacement.
    effective = np.minimum(d,np.where(np.isfinite(n),n+.8,np.inf))
    cost = effective**2/(1.+8*overlap)-4*overlap
    rows,cols = linear_sum_assignment(cost)
    extra = pd.DataFrame(dict(basal=b.index[ii][rows],apical=a.index[jj][cols],
                              phase=5,iou=overlap[rows,cols],distance_um=d[rows,cols],
                              nucleus_um=n[rows,cols]))
    return pd.concat([locked,extra],ignore_index=True)


def split_faces(cap,parts):
    """Split boundary triangles at interpolated ties, preserving every secured face.

    Each entry gives free face indices, their local vertex labels and a lookup
    of crossing XYZ by undirected edge. A secured face may acquire extra nodes
    on a side but its area and label stay fixed.
    """
    from .cell_caps import Cap
    changed = {}
    cut = {}
    nodes = []
    def add(x):
        nodes.append(x)
        return len(cap.xyz)+len(nodes)-1
    for ids,labels,cross in parts:
        if np.any(cap.patch[ids]>=0):
            raise ValueError('Attempted to replace a secured region')
        for key,x in cross.items():
            cut[key] = add(x)
        for i,v in zip(ids,labels):
            changed[i] = v
    faces,owner = [],[]
    def emit(a,b,c,k):
        faces.append((a,b,c))
        owner.append(k)
    boundary = np.zeros(len(cap.xyz),bool)
    if cut:
        boundary[np.array(list(cut)).ravel()] = True
    visit = (boundary[cap.faces].sum(1)>=2) | (cap.patch<0)
    for i in np.flatnonzero(visit):
        t = cap.faces[i]
        q = changed.get(i)
        mid = [cut.get(tuple(sorted((t[j],t[(j+1)%3])))) for j in range(3)]
        if all(x is None for x in mid):
            emit(*t,q[0] if q is not None else cap.patch[i])
        elif q is None:
            center = add(cap.xyz[t].mean(0))
            for j,m in enumerate(mid):
                a,b = t[j],t[(j+1)%3]
                if m is None:
                    emit(a,b,center,cap.patch[i])
                else:
                    emit(a,m,center,cap.patch[i])
                    emit(m,b,center,cap.patch[i])
        elif len(set(q))==2:
            j = next(k for k in range(3) if q[k]!=q[k-1] and q[k]!=q[(k+1)%3])
            a,b,c = t[j],t[(j+1)%3],t[j-1]
            u,v = mid[j],mid[j-1]
            emit(a,u,v,q[j])
            emit(u,b,c,q[j-1])
            emit(u,c,v,q[j-1])
        else:
            center = add(cap.xyz[t].mean(0))
            for j,m in enumerate(mid):
                emit(t[j],m,center,q[j])
                emit(t[j],center,mid[j-1],q[j])
    points = np.vstack((cap.xyz,np.asarray(nodes).reshape(-1,3)))
    f = np.vstack((cap.faces[~visit],np.asarray(faces,dtype=int).reshape(-1,3)))
    return Cap(points,f,np.r_[cap.patch[~visit],np.array(owner,int)])


def grow(graph,cost,seeds):
    """Connected competition on one open region with a reserved core per guide."""
    import heapq
    if len(set(seeds))!=len(seeds):
        raise ValueError('Duplicate seed')
    labels = np.full(cost.shape[1],-1,int)
    labels[seeds] = np.arange(len(seeds))
    queue = []
    def offer(i,k):
        for j in graph.indices[graph.indptr[i]:graph.indptr[i+1]]:
            if labels[j]<0:
                heapq.heappush(queue,(cost[k,j],k,j))
    for k,i in enumerate(seeds):
        offer(i,k)
    while queue:
        _,k,j = heapq.heappop(queue)
        if labels[j]<0:
            labels[j] = k
            offer(j,k)
    if (labels<0).any():
        raise ValueError('Unreachable component in residual mesh')
    return labels


def surface_partition(xyz,faces,ids,seeds,shapes,prior,signal,*,blend=.45,balance=0,center=False):
    """Grow cells with an intrinsic barrier and the shape of the basal perimeter.

    shapes contains centered, area-scaled basal rings rotated into the local
    apical frame. Bound the directional correction and use geodesics on turns.
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra
    v,t = np.unique(faces,return_inverse=True)
    t = t.reshape(faces.shape)
    x = xyz[v]
    seeds = np.searchsorted(v,seeds)
    if len(ids)==1:
        return np.full_like(t,ids[0]),{}
    pairs = np.unique(np.sort(t[:,[[0,1],[1,2],[2,0]]].reshape(-1,2),1),axis=0)
    a,b = pairs.T
    length = np.linalg.norm(x[a]-x[b],axis=1)
    strength = signal[v].clip(0,1.3)
    weights = length*(1.+.42*(strength[a]+strength[b])**2)
    graph = coo_matrix((weights,(a,b)),shape=(len(v),len(v))).tocsr()
    graph = graph+graph.T
    cost = dijkstra(graph,indices=seeds)
    size = np.sqrt(np.array([np.mean(np.sum(r*r,axis=1)) for r in shapes])).clip(.6,5.)
    for k,(seed,ring) in enumerate(zip(seeds,shapes)):
        delta = x-x[seed]
        r = np.linalg.norm(delta,axis=1)
        near = np.flatnonzero((r>0)&(cost[k]<5*size[k]))
        # Directional radius from a softly regularized support function. A
        # convex envelope suppresses spurious indentations in the basal prior.
        u = delta[near]/r[near,None]
        width = (u@ring.T).max(1)
        ratio = (width/size[k]).clip(.64,1.45)
        cost[k,near] /= 1.+blend*(ratio-1)
        cost[k] /= (size[k]/np.median(size)).clip(.65,1.45)**.45
        cost[k] *= np.where(prior[v]==ids[k],.91,1.)
    labels = grow(graph,cost,seeds)
    if center:
        # Keep the first, regular template cores closest to their registered
        # positions. Relax weaker guides toward the interior of their own area.
        from .shell_map import face_area,masses
        mass = masses(t,face_area(x,t))
        updated = seeds.copy()
        for k,seed in enumerate(seeds):
            region = np.flatnonzero(labels==k)
            centroid = np.average(x[region],weights=mass[region],axis=0)
            target = x[seed]+.54*(centroid-x[seed])
            d = np.linalg.norm(x[region]-target,axis=1)
            merit = d+.19*strength[region]+.11*cost[k,region]
            updated[k] = region[merit.argmin()]
        shift = dijkstra(graph,indices=updated)
        cost = .32*cost+.68*shift/(size[:,None]/np.median(size)).clip(.65,1.45)**.35
        seeds = updated
        labels = grow(graph,cost,seeds)
    if balance:
        from .shell_map import face_area,masses
        mass = masses(t,face_area(x,t))
        # A soft area constraint reduces slivers from unequal seed spacing.
        # The target is a blend of the mapped size and the local typical area.
        area = size**2
        desired = (area/np.median(area)).clip(.55,1.8)**.60
        desired *= mass.sum()/desired.sum()
        for _ in range(balance):
            actual = np.bincount(labels,weights=mass,minlength=len(ids))
            price = np.clip(np.log(actual/desired),-1.,1.)
            cost += (.33*price*np.sqrt(desired/np.pi))[:,None]
            labels = grow(graph,cost,seeds)
    # Continuous score ties make the new sides independent of mesh-edge directions.
    use = labels[a]!=labels[b]
    a,b = a[use],b[use]
    l,r = labels[a],labels[b]
    da = cost[r,a]-cost[l,a]
    db = cost[l,b]-cost[r,b]
    good = (da>0)&(db>0)
    f = np.where(good,da/(da+db).clip(1.e-10),.5).clip(.09,.91)
    points = x[a]+(x[b]-x[a])*f[:,None]
    return np.asarray(ids)[labels[t]],dict(zip(map(tuple,v[np.stack((a,b),1)]),points))
