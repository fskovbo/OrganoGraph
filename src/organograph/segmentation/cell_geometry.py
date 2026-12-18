"""Assemble and verify the shared, oriented faces of an epithelial cell layer."""
from dataclasses import dataclass

import numpy as np
from .shell_map import signed,face_area
from .cell_walls import lines,length


@dataclass
class Complex:
    vertices: np.ndarray
    faces: np.ndarray
    left: np.ndarray
    right: np.ndarray
    nbasal: int
    napical: int
    nseams: int
    levels: int

    def cell(self,patch):
        """Return the closed outward-oriented triangle list for an individual cell."""
        return np.vstack((self.faces[self.left==patch],self.faces[self.right==patch,::-1]))

    def compact(self,patch):
        """Return XYZ points and consistently oriented local triangles for a single cell."""
        if patch<0:
            raise KeyError(patch)
        faces = self.cell(patch)
        if not len(faces):
            raise KeyError(patch)
        ids,idx = np.unique(faces.ravel(),return_inverse=True)
        return self.vertices[ids],idx.reshape(-1,3)

    def volumes(self):
        val = signed(self.vertices-self.vertices.mean(0),self.faces)/3
        first = self.nbasal+self.napical
        return (np.bincount(self.left,val)-
                np.bincount(self.right[first:],val[first:],minlength=self.left.max()+1))

    def parts(self):
        first = self.nbasal+self.napical
        return np.r_[np.full(self.nbasal,-2),np.full(self.napical,-1),
                     np.arange(len(self.faces)-first)//(2*self.nseams)]


def assemble(basal,apical,seams,coeff=None,*,levels=10):
    """Weld triple lines, cap rims and the internal walls exactly once each."""
    if levels<1:
        raise ValueError('Need at least one layer')
    x = lines(seams,np.linspace(0.,1.,levels+1),coeff)
    n = x.shape[1]
    x[-1] = seams.apical
    if not (np.array_equal(basal.xyz[:n],x[0]) and np.array_equal(apical.xyz[:n],x[-1])):
        raise ValueError('Cap rims and wall coordinates differ')
    v = np.vstack((x.reshape(-1,3),basal.xyz[n:],apical.xyz[n:]))
    b = np.where(basal.faces<n,basal.faces,basal.faces+n*levels)
    a = np.where(apical.faces<n,apical.faces+n*levels,
                 apical.faces+n*levels+len(basal.xyz)-n)[:,::-1]
    i,j = seams.edges.astype(np.int64).T
    # Rim i to j is CCW in the left basal cap. Each internal wall is
    # CCW as seen from outside the left cell and reversed for the right.
    strip = np.stack((i,i+n,j+n,i,j+n,j),1).reshape(-1,3)
    f = np.vstack([b,a]+[strip+t*n for t in range(levels)])
    u,w = seams.owners.T
    left = np.r_[basal.patch,apical.patch,np.tile(u.repeat(2),levels)]
    right = np.r_[np.full(len(b)+len(a),-1),np.tile(w.repeat(2),levels)]
    return Complex(v,f,left,right,len(b),len(a),len(i),levels)


def cell_metrics(basal,apical,seams,coeff=None,*,levels=10,vertices=None):
    """Surface area by exact clipped triangles, rim lengths and height summaries."""
    ab,aa = basal.areas(),apical.areas()
    x = lines(seams,np.linspace(0.,1.,levels+1),coeff) if vertices is None else vertices
    ids = np.unique(seams.owners)
    def sum_sides(val):
        return sum(np.bincount(i,val,minlength=len(ab)) for i in seams.owners.T)
    def stats(cap,area):
        weight = face_area(cap.xyz,cap.faces)
        y = cap.xyz[cap.faces].mean(1)
        return np.column_stack([np.bincount(cap.patch,weight*r)/area.clip(1.e-10) for r in y.T])
    cb,ca = stats(basal,ab),stats(apical,aa)
    i,j = seams.edges.T
    size = length(x[:,i]-x[:,j])
    h = length(np.diff(x,axis=0)).sum(0)
    chord = length(x[-1]-x[0])
    w = size.mean(axis=0)
    denom = sum_sides(w).clip(1.e-10)
    def avg(v):
        return sum_sides(w*(v[i]+v[j])*.5)/denom
    mean = avg(h)
    center = np.stack([np.column_stack([avg(axis) for axis in layer.T]) for layer in x])
    weighted_height = length(np.diff(center,axis=0)).sum(0)
    values = dict(basal_area_um2=ab,apical_area_um2=aa,
                  basal_perimeter_um=sum_sides(size[0]),apical_perimeter_um=sum_sides(size[-1]),
                  straight_height_um=avg(chord),centroid_gap_um=length(ca-cb),
                  height_um=mean,center_height_um=weighted_height,rim_sd_um=np.sqrt(np.maximum(0.,avg(h**2)-mean**2)))
    return {k:v[ids] for k,v in values.items()}


def intersections(net,*,target=320000,region=None):
    """Report actual intersecting faces using CGAL, including cap collisions.

    Partition bounding intervals into overlapping slabs for bounded memory.
    A pair is tested together in at least one slab, including across slab cuts.
    """
    from igl.copyleft.cgal import remesh_self_intersections
    x = net.vertices[:,np.ptp(net.vertices,axis=0).argmax()]
    select = np.arange(len(net.faces)) if region is None else np.flatnonzero(region)
    if len(select)==0:
        return np.empty((0,2),int)
    bounds = x[net.faces[select]]
    low,high = bounds.min(1),bounds.max(1)
    cuts = np.quantile(low,np.linspace(0,1,int(np.ceil(len(low)/target))+1))
    found = []
    for a,b in zip(cuts[:-1],cuts[1:]):
        slab = select[(high>=a)&(low<=b)]
        ids,idx = np.unique(net.faces[slab].ravel(),return_inverse=True)
        pair = remesh_self_intersections(net.vertices[ids],idx.reshape(-1,3),detect_only=True)[2]
        if len(pair):
            found.append(slab[pair])
    if not found:
        return np.empty((0,2),int)
    return np.unique(np.sort(np.vstack(found),axis=1),axis=0)


def conflicts(net,pair):
    """Count collisions on each part and identify every affected patch."""
    parts = net.parts()[pair]
    basal = (parts==-2).any(1)
    apical = (parts==-1).any(1)
    def affected(p):
        values = np.unique(np.r_[net.left[p].ravel(),net.right[p].ravel()])
        return values[values>=0]
    return {k:affected(pair[mask]) for k,mask in
            dict(basal=basal,apical=apical,walls=~(basal|apical),
                 any=np.ones(len(pair),bool)).items()}

def reset(net,seam,coeff):
    """Update only internal wall nodes. Indexing and the two rims are immutable."""
    n = len(seam.basal)
    levels = net.levels
    net.vertices[n:levels*n] = lines(seam,np.arange(1,levels)/levels,coeff).reshape(-1,3)


def colliding_edges(net,seam,pairs):
    """Map intersecting triangle pairs back to their shared wall IDs."""
    offset = pairs-net.nbasal-net.napical
    return np.where(offset<0,-1,seam.edge_id[(offset//2)%net.nseams])


def separate(seam,cell,edge_ids):
    """Open a narrow stuck wedge, tapering to zero at both triple lines."""
    from .shell_map import unit
    x,y = seam.basal,seam.apical
    mid = .5*(x+y)
    displacement = np.zeros_like(x)
    for edge in edge_ids:
        ids = np.flatnonzero(seam.edge_id==edge)
        i,j = seam.edges[ids].T
        nodes = np.r_[i,j[-1]]
        w = length(x[i]-x[j])+length(y[i]-y[j])
        s = np.r_[0.,np.cumsum(w)]/w.sum()
        sign = 1 if cell==seam.owners[ids[0],0] else -1
        direction = unit(np.cross(y[nodes]-x[nodes],mid[nodes[-1]]-mid[nodes[0]]))
        displacement[nodes] = sign*direction*(4*s*(1.-s))[:,None]
        displacement[nodes[[0,-1]]] = 0.
    return displacement


def open_wedges(net,seam,coeff,pairs):
    """Ease a pinched entrance or open a wedge, only at intersecting sides."""
    owner = seam.owners[np.r_[True,np.diff(seam.edge_id)!=0]]
    steps = []
    # Resolve adjoining sides first. Opening a wedge can also remove
    # secondary folds of either side, with no need for a separate twist.
    collisions = np.unique(np.sort(colliding_edges(net,seam,pairs),axis=1),axis=0)
    for a,b in sorted(collisions,key=lambda edge: edge[0]==edge[1]):
        if a<0:
            continue
        if a==b:
            # A very oblique wall can fold back on itself. Rotate the
            # bowed part of its profile around the through-tissue axis or
            # straighten the middle slightly. Preserve both triple lines.
            from .shell_map import unit
            ij = seam.edges[seam.edge_id==a]
            curve = np.r_[ij[:,0],ij[-1,1]]
            x,y = seam.basal[curve],seam.apical[curve]
            line = .5*(x+y)
            arc = np.r_[0.,length(np.diff(line,axis=0)).cumsum()]
            arc = (arc/arc[-1])[:,None]
            def bow(z):
                return z-((1.-arc)*z[0]+arc*z[-1])
            twist = np.cross(unit((y-x).mean(0)),bow(x))
            region = np.isin(net.left,owner[a])|np.isin(net.right,owner[a])
            initial = len(intersections(net,region=region))
            if not initial:
                continue
            best,cost = coeff,initial
            for scale in (.02,.04,.08,.15,.25,.4):
                for v in (twist,-twist,-bow(line)):
                    if not cost or scale*length(v).max()>.8:
                        continue
                    proposal = coeff.copy()
                    proposal[0,curve] += scale*v
                    reset(net,seam,proposal)
                    n = len(intersections(net,region=region))
                    if n<cost:
                        cost,best = n,proposal
            coeff = best
            reset(net,seam,coeff)
            steps.append(dict(patch=owner[a,0],edge_a=a,edge_b=b,initial=initial,remaining=cost))
            continue
        common = set(owner[a]).intersection(owner[b])
        if len(common)!=1:
            continue
        cell = common.pop()
        v = separate(seam,cell,(a,b))
        involved = np.unique(np.r_[owner[a],owner[b]])
        region = np.isin(net.left,involved)|np.isin(net.right,involved)
        initial = len(intersections(net,region=region))
        if not initial:
            continue
        best,cost = coeff,initial
        for strength in (.035,.08,.15,.25,.4,.6,.75):
            for boost in (.32,0.):
                proposal = coeff.copy()
                proposal[0] += strength*v
                proposal[2] += strength*boost*v
                reset(net,seam,proposal)
                n = len(intersections(net,region=region))
                if n<cost:
                    cost,best = n,proposal
                if not n:
                    break
            if not cost:
                break
        coeff = best
        reset(net,seam,coeff)
        steps.append(dict(patch=cell,edge_a=a,edge_b=b,initial=initial,remaining=cost))
    return coeff,steps


def stencil(net):
    """CSR-style patch to oriented face references, without duplicating triangles."""
    first = net.nbasal+net.napical
    owner = np.r_[net.left,net.right[first:]]
    ref = np.r_[np.arange(1,len(net.faces)+1),-np.arange(first+1,len(net.faces)+1)]
    return np.r_[0,np.bincount(owner).cumsum()],ref[np.argsort(owner,kind='stable')]


def winding(net,cells,points,index=None):
    """Exact solid angle at one or more physical positions per queried patch."""
    from ._cell_check import solid_angle
    offsets,ids = stencil(net) if index is None else index
    return solid_angle(net.vertices,net.faces,offsets,ids,np.asarray(cells,int),np.asarray(points,float))


def locate(net,points,*,preferred=None):
    """Find containing polyhedra, including points beyond both caps."""
    from scipy.spatial import cKDTree
    offsets,refs = stencil(net)
    index = offsets,refs
    out = np.full(len(points),-1)
    if preferred is not None:
        preferred = np.asarray(preferred)
        rows = np.flatnonzero(preferred>=0)
        inside = winding(net,preferred[rows],points[rows],index)>.5
        out[rows[inside]] = preferred[rows[inside]]
    left = np.flatnonzero((out<0)&np.isfinite(points).all(1))
    if not len(left):
        return out
    tree = cKDTree(points[left])
    cells = np.flatnonzero(np.diff(offsets))
    for c in cells:
        f = net.faces[abs(refs[offsets[c]:offsets[c+1]])-1]
        x = net.vertices[f.ravel()]
        lo,hi = x.min(0),x.max(0)
        rows = left[tree.query_ball_point(.5*(lo+hi),.5*np.linalg.norm(hi-lo))]
        y = points[rows]
        rows = rows[np.all((y>=lo)&(y<=hi),axis=1)]
        if len(rows):
            inside = winding(net,np.full(len(rows),c),points[rows],index)>.5
            ids = rows[inside]
            out[ids] = np.where(out[ids]==-1,c,-2)
    return out


def attenuate(net,initial,motion,*,passes=4,radius=3.2,report=None):
    """Retreat locally from intersecting trials toward a checked reference.

    Update a smooth weight per shared column, including triple lines. Every
    local retry is followed by a global check. Never accept a remaining
    collision just because its probability or physical extent is small.
    """
    from scipy.spatial import cKDTree
    n = initial.shape[1]
    view = net.vertices[:n*len(initial)].reshape(initial.shape)
    weight = np.ones(n)
    log = []
    region = None
    mid = initial[len(initial)//2]
    for k in range(passes+1):
        view[:] = initial+weight[None,:,None]*motion
        hits = intersections(net,region=region)
        if region is not None and (not len(hits) or k==passes):
            hits = intersections(net)
            region = None
        bad = conflicts(net,hits)['any']
        log.append(dict(step=k,hits=len(hits),affected=len(bad),global_check=region is None,
                        mean_fraction=weight.mean(),reduced=(weight<.99).sum()))
        if report is not None:
            report(log[-1])
        if not len(hits):
            return weight,log
        if k==passes:
            break
        nodes = net.faces[hits].ravel()
        nodes = np.unique(nodes[nodes<n*len(initial)]%n)
        if not len(nodes):
            raise ValueError('Cap collision unrelated to wall displacement')
        gap = cKDTree(mid[nodes]).query(mid,distance_upper_bound=radius*3.)[0]
        if k<2:
            weight *= 1.-.65*np.exp(-.5*(gap/radius)**2)
        else:
            u = np.clip((gap-1.)/(radius+k*.4),0.,1.)
            weight = np.minimum(weight,u*u*(3.-2.*u))
        region = np.isin(net.left,bad)|np.isin(net.right,bad)
    # Rare escalation if the transition itself made new contacts. Suppress
    # whole affected neighborhoods and re-test the entire complex.
    for retry in range(3):
        gap = cKDTree(mid[nodes]).query(mid)[0]
        weight *= np.clip((gap-3.-retry)/(radius+retry),0.,1.)
        view[:] = initial+weight[None,:,None]*motion
        hits = intersections(net)
        bad = conflicts(net,hits)['any']
        log.append(dict(step=len(log),hits=len(hits),affected=len(bad),global_check=True,
                        mean_fraction=weight.mean(),reduced=(weight<.99).sum()))
        if not len(hits):
            return weight,log
        nodes = net.faces[hits].ravel()
        nodes = np.unique(nodes[nodes<n*len(initial)]%n)
    raise ValueError('Curved walls still intersect after retreat')


def clearance(net,cells,points,index=None):
    """Signed distance to the nearest side. A negative value denotes an exterior point."""
    from ._cell_check import nearest
    index = stencil(net) if index is None else index
    offsets,refs = index
    cells,points = np.asarray(cells,int),np.asarray(points,float)
    inside = winding(net,cells,points,index)>.5
    xyz,faces = nearest(net.vertices,net.faces,offsets,refs,cells,points,net.nbasal+net.napical)
    if np.any(faces<0):
        raise ValueError('No wall on assigned patch')
    return np.where(inside,1.,-1.)*length(xyz-points),xyz,faces


def landmarks(net,view,cells,points,weight,*,radius=2.2,margin=.36,maximum=1.35,iterations=2):
    """Nudge only marginal walls near reliable measurements, with zero cap motion."""
    from scipy.spatial import cKDTree
    index = stencil(net)
    for _ in range(iterations):
        gap,y,face = clearance(net,cells,points,index)
        ok = (gap<margin)&(gap>=-maximum)&(weight>0.)
        if not ok.any():
            break
        direction = (y[ok]-points[ok])/np.maximum(1.e-8,abs(gap[ok]))[:,None]
        delta = direction*(np.sign(gap[ok])*(margin-gap[ok]))[:,None]
        delta *= weight[ok,None]
        tree = cKDTree(y[ok])
        for k in range(1,len(view)-1):
            t = k/(len(view)-1)
            dist,j = tree.query(view[k],k=min(3,len(delta)),distance_upper_bound=radius*3.)
            dist,j = dist.reshape(len(view[k]),-1),j.reshape(len(view[k]),-1)
            w = np.exp(-.5*(dist/radius)**2)
            step = np.einsum('nk,nkj->nj',w,delta[j.clip(0,len(delta)-1)])
            step /= w.sum(1,keepdims=True).clip(1.)
            view[k] += step*min(1.,5.*t,5.*(1.-t))

def validate(net,basal,apical,expected,index=None):
    """Check each oriented closure, sphere topology, positive volume and shell volume."""
    from .shell_map import volume
    offsets,refs = stencil(net) if index is None else index
    cells = np.flatnonzero(np.diff(offsets))
    np.testing.assert_array_equal(cells,np.sort(expected))
    for k in cells:
        r = refs[offsets[k]:offsets[k+1]]
        f = net.faces[abs(r)-1].copy()
        f[r<0] = f[r<0,::-1]
        a,b = f.ravel(),np.roll(f,-1,axis=1).ravel()
        # A triangulated sphere has 2V-4 faces. Every directed edge has one reverse.
        forward = np.sort(a*len(net.vertices)+b)
        if (len(np.unique(a))*2!=len(f)+4 or (np.diff(forward)==0).any()
                or not np.array_equal(forward,np.sort(b*len(net.vertices)+a))):
            raise ValueError(f'Open or nonmanifold cell {k}')
    v = net.volumes()[cells]
    if not (v>0.).all():
        raise ValueError('Nonpositive cell volume')
    total = volume(basal.xyz,basal.faces)-volume(apical.xyz,apical.faces)
    np.testing.assert_allclose(v.sum(),total,rtol=1.e-10)
    return dict(cells=len(cells),volume_um3=total,min_volume_um3=v.min(),
                volume_error_um3=v.sum()-total,closed=True)


def synthetic_points(net,seams,view,cells,base,apex,depths,index):
    """Place proxies at a local depth and verify they are inside the particular polyhedron."""
    # Fallback centers are exact convex combinations of the moving wall vertices.
    x = base.copy()
    resolved = np.zeros(len(x),bool)
    strategy = np.full(len(x),'',object)
    chord = length(apex-base)
    t = np.clip(depths/chord,.15,.65)
    center = np.empty((len(view),len(x),3))
    for h,c in enumerate(cells):
        idx = np.flatnonzero((seams.owners==c).any(1))
        i,j = seams.edges[idx].T
        w = length(view[:,i]-view[:,j])
        center[:,h] = np.einsum('ti,tij->tj',w,.5*(view[:,i]+view[:,j]))/w.sum(1)[:,None]
    for key,p in [('column',base+t[:,None]*(apex-base)),('ring',None),('shallower',base+.5*t[:,None]*(apex-base)),
                  ('near basal',base+.05*(apex-base))]:
        if resolved.all():
            break
        if p is None:
            v = t*(len(view)-1)
            k = v.astype(int)
            f = (v-k)[:,None]
            j = np.arange(len(cells))
            p = (1.-f)*center[k,j]+f*center[k+1,j]
        gap = clearance(net,cells,p,index)[0]
        take = ~resolved & (gap>.02)
        x[take] = p[take]
        strategy[take] = key
        resolved |= take
    if not resolved.all():
        raise ValueError(f'Could not place synthetic points in cells {cells[~resolved]}')
    return x,strategy
