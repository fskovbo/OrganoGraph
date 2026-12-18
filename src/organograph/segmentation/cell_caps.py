"""Cut both measured triangle sheets along one oriented network of shared curves.

Use homogeneous coordinates on a common sphere. All intersection parameters
refer to *physical basal segments*. On the lumen, central projection keeps
each piece straight inside its measured triangle. No raster or nearest vertex
assignment is involved in surface area measurements.
"""
from dataclasses import dataclass

import igl
import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree

from .membrane_repair import njit
from .shell_map import face_area,interpolate,volume


def sides(cycles,corners):
    """Left and right patch IDs for edges directed from first to second corner."""
    owner = {(a,b):int(c) for c,ring in cycles.items()
             for a,b in zip(ring,np.roll(ring,-1))}
    if len(owner)!=2*len(corners):
        raise ValueError('Basal cycles do not define a closed network')
    return np.array([[owner[a,b],owner[b,a]] for a,b in corners],int)


@njit(cache=True)
def _walk(inverse,twin,directions,origin,offsets,out,write):
    """Follow minor arcs through consecutive spherical faces in linear time."""
    idx = 0
    for i in range(len(directions)):
        x = directions[i,0]
        y = directions[i,1]
        face = origin[i]
        start = 0.
        for _ in range(1000):
            end = 1.
            side = -1
            for k in range(3):
                w = inverse[face,k]
                b = w[0]*y[0]+w[1]*y[1]+w[2]*y[2]
                if b>=-1.e-10:
                    continue
                a = w[0]*x[0]+w[1]*x[1]+w[2]*x[2]
                if a-b>0.:
                    cut = a/(a-b)
                    if cut<end:
                        end,side = cut,k
            if end<=start+1.e-13:
                raise ValueError('Ambiguous seam on spherical vertex')
            if write:
                out[idx,0] = i
                out[idx,1] = face
                out[idx,2] = start
                out[idx,3] = end
            idx += 1
            if side<0:
                break
            face = twin[face,side]
            start = end
        else:
            raise ValueError('Intersection walk did not terminate')
        offsets[i+1] = idx


def _nodes(x,tol=1.e-8):
    """Weld repeated points on incident shared edges, including triple junctions."""
    n = len(x)
    pairs = cKDTree(x).query_pairs(tol,output_type='ndarray')
    graph = sparse.coo_matrix((np.ones(len(pairs)),pairs.T),shape=(n,n))
    count,idx = sparse.csgraph.connected_components(graph,directed=False)
    first = np.full(count,n)
    np.minimum.at(first,idx,np.arange(n))
    if (np.bincount(idx)<2).any():
        raise ValueError('Open seam')
    return first,idx


@dataclass
class Seams:
    basal: np.ndarray
    apical: np.ndarray
    edges: np.ndarray
    edge_id: np.ndarray
    basal_face: np.ndarray
    apical_face: np.ndarray
    owners: np.ndarray


def trace(outer,inner,segments,faces,edge_id,owners):
    """Construct a common refinement of the two boundary polylines."""
    d = outer.directions(segments.reshape(-1,3),faces.repeat(2)).reshape(-1,2,3)
    origin,w = inner.locate(d[:,0])
    boundary = np.flatnonzero(w.min(1)<=1.e-10)
    if len(boundary):
        x,y = d[boundary].transpose(1,0,2)
        origin[boundary] = inner.locate(x+1.e-6*(y-x))[0]
    # libigl adjacency uses edge k to (k+1)%3. Barycentric k vanishes opposite k.
    twin = igl.triangle_triangle_adjacency(inner.faces)[0][:,[1,2,0]]
    if np.min(twin)<0:
        raise ValueError('Open lumen surface')
    offsets = np.zeros(len(d)+1,int)
    _walk(inner.inverse,twin,d,origin,offsets,np.empty((0,4)),False)
    out = np.empty((offsets[-1],4))
    _walk(inner.inverse,twin,d,origin,offsets,out,True)
    j,tri = out[:,:2].astype(int).T
    t = out[:,2:,None]
    x = ((1.-t)*segments[j,:1]+t*segments[j,1:]).reshape(-1,3)
    ray = ((1.-t)*d[j,:1]+t*d[j,1:]).reshape(-1,3)
    fid = tri.repeat(2)
    raw = np.einsum('ijk,ik->ij',inner.inverse[fid],ray)
    if raw.min() < -1.e-7:
        raise ValueError('Seam escaped its lumen triangle')
    w = raw/raw.sum(1,keepdims=True)
    y = interpolate(inner.xyz,inner.faces,fid,w)
    first,idx = _nodes(x)
    if np.any(idx[::2]==idx[1::2]):
        # A true cut arbitrarily close to a basal corner must stay a separate
        # vertex. Keep the original welding tolerance on ordinary networks.
        span = np.linalg.norm(x[::2]-x[1::2],axis=1).min()
        first,idx = _nodes(x,tol=max(2.e-12,.25*span))
    if np.max(np.linalg.norm(y-y[first][idx],axis=1))>1.e-6:
        raise ValueError('Discontinuous apical seam')
    edges = idx.reshape(-1,2)
    if np.any(edges[:,0]==edges[:,1]):
        raise ValueError('Zero length seam')
    return Seams(x[first],y[first],edges,edge_id[j],faces[j],tri,owners[edge_id[j]])


@njit(cache=True)
def _cross(a,b,c):
    return (b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])


@njit(cache=True)
def _inside(a,b,p):
    return _cross(a,b,p)>=-1.e-12*(abs(b[0]-a[0])+abs(b[1]-a[1]))


@njit(cache=True)
def _ear(x,ring,count,out,start):
    """Ear clipping within one triangle, including collinear boundary nodes."""
    while count>=3:
        best = -1
        score = 0.
        for i in range(count):
            a,b,c = ring[i-1 if i else count-1],ring[i],ring[(i+1)%count]
            area = _cross(x[a],x[b],x[c])
            if area<=score:
                continue
            valid = True
            for j in range(count):
                v = ring[j]
                if v==a or v==b or v==c:
                    continue
                if (min(x[a,0],x[b,0],x[c,0])-1.e-12<=x[v,0]<=max(x[a,0],x[b,0],x[c,0])+1.e-12
                        and min(x[a,1],x[b,1],x[c,1])-1.e-12<=x[v,1]<=max(x[a,1],x[b,1],x[c,1])+1.e-12
                        and _inside(x[a],x[b],x[v]) and _inside(x[b],x[c],x[v]) and _inside(x[c],x[a],x[v])):
                    valid = False
                    break
            if valid:
                score,best = area,i
        if best<0:
            raise ValueError('Invalid subpolygon in cap')
        out[start,0] = ring[(best-1)%count]
        out[start,1] = ring[best]
        out[start,2] = ring[(best+1)%count]
        start += 1
        for j in range(best,count-1):
            ring[j] = ring[j+1]
        count -= 1
    return start


@njit(cache=True)
def _cut(v,f,uv,offsets,segments,on_edge):
    # Closed spherical triangulations add exactly two triangles per new vertex.
    out = np.empty((len(f)+2*len(on_edge),3),np.int64)
    written = 0
    for i in range(len(f)):
        first,last = offsets[i],offsets[i+1]
        if first==last:
            out[written] = f[i]
            written += 1
            continue
        # Work in the two coordinates orthogonal to the largest normal component.
        a,b,c = f[i]
        z = np.cross(v[b]-v[a],v[c]-v[a])
        axis = np.argmax(np.abs(z))
        s,t = (axis+1)%3,(axis+2)%3
        if z[axis]<0:
            s,t = t,s
        n = last-first
        half = np.empty((4*n+3,2),np.int64)
        for j in range(n):
            u,w = segments[first+j]
            half[2*j,0],half[2*j,1] = u,w
            half[2*j+1,0],half[2*j+1,1] = w,u
            for h in (u,w):
                uv[h,0],uv[h,1] = v[h,s],v[h,t]
        m = 2*n
        # The perimeter has only its CCW half. Both incident faces use the
        # same sorted nodes on their common side, in reverse order.
        for j in range(3):
            u,w = f[i,j],f[i,(j+1)%3]
            uv[u,0],uv[u,1] = v[u,s],v[u,t]
            start = u
            d = v[w]-v[u]
            key = min(u,w)*len(v)+max(u,w)
            candidates = np.empty(2*n,np.int64)
            order = np.empty(2*n)
            length = 0
            for k in range(2*n):
                h = half[k,0]
                if on_edge[h]==key:
                    candidates[length] = h
                    order[length] = (v[h,0]-v[u,0])*d[0]+(v[h,1]-v[u,1])*d[1]+(v[h,2]-v[u,2])*d[2]
                    length += 1
            for k in np.argsort(order[:length]):
                h = candidates[k]
                if start!=h:
                    half[m,0],half[m,1] = start,h
                    m += 1
                    start = h
            half[m,0],half[m,1] = start,w
            m += 1
        seen = np.zeros(m,np.bool_)
        ring = np.empty(m,np.int64)
        for j in range(m):
            if seen[j]:
                continue
            count = 0
            h = j
            while not seen[h]:
                seen[h] = True
                u,w = half[h]
                ring[count] = u
                count += 1
                best = -1
                angle = -4.
                for k in range(m):
                    if half[k,0]!=w or half[k,1]==u:
                        continue
                    q = half[k,1]
                    x = (uv[w,0]-uv[u,0])*(uv[q,0]-uv[w,0])+(uv[w,1]-uv[u,1])*(uv[q,1]-uv[w,1])
                    turn = np.arctan2(_cross(uv[u],uv[w],uv[q]),x)
                    if turn>angle:
                        angle,best = turn,k
                if best<0:
                    raise ValueError('Open face in cap')
                h = best
            if h!=j or count<3 or written+count-2>len(out):
                raise ValueError('Invalid half-edge cycle')
            written = _ear(uv,ring,count,out,written)
    if written!=len(out):
        raise ValueError('Unexpected face count')
    return out


@dataclass
class Cap:
    xyz: np.ndarray
    faces: np.ndarray
    patch: np.ndarray

    def areas(self):
        return np.bincount(self.patch,weights=face_area(self.xyz,self.faces))


def partition(sheet,nodes,edges,tri,owners,*,allow_gaps=False):
    """Triangulate the exact piecewise-linear cap and label its connected regions."""
    n = len(nodes)
    v = np.vstack([nodes,sheet.xyz])
    f = sheet.faces.astype(np.int64)+n
    lo = np.full(n,len(f))
    hi = np.full(n,-1)
    np.minimum.at(lo,edges.ravel(),tri.repeat(2))
    np.maximum.at(hi,edges.ravel(),tri.repeat(2))
    cross = np.flatnonzero(lo!=hi)
    x,y = f[lo[cross]],f[hi[cross]]
    mask = (x[:,:,None]==y[:,None,:]).any(axis=2)
    if not (mask.sum(1)==2).all():
        raise ValueError('Nonadjacent seam triangles')
    common = x[mask].reshape(-1,2)
    on_edge = np.full(n,-1)
    on_edge[cross] = common.min(1)*len(v)+common.max(1)
    offsets = np.r_[0,np.bincount(tri,minlength=len(f)).cumsum()]
    g = _cut(v,f,np.empty((len(v),2)),offsets,edges[np.argsort(tri)],on_edge)
    patch = labels(g,edges,owners,len(v),allow_gaps=allow_gaps)
    np.testing.assert_allclose(face_area(v,g).sum(),face_area(v,f).sum(),rtol=1.e-10)
    np.testing.assert_allclose(volume(v,g),volume(v,f),rtol=1.e-10)
    return Cap(v,g,patch)


def labels(f,edges,owners,size,*,allow_gaps=False):
    """Require one connected disk per patch, exactly the requested oriented adjacencies."""
    a,b = f.ravel(),np.roll(f,-1,axis=1).ravel()
    encoded = a*size+b
    order = np.argsort(encoded)
    keys = encoded[order]
    if (np.diff(keys)==0).any():
        raise ValueError('Duplicate directed edge')
    opposite = b*size+a
    idx = np.searchsorted(keys,opposite)
    if idx.max()>=len(keys) or not np.array_equal(keys[idx],opposite):
        raise ValueError('Open triangulation')
    u,w = edges.astype(np.int64).T
    seam = np.r_[u*size+w,w*size+u]
    rows = np.searchsorted(keys,seam)
    if rows.max()>=len(keys) or not np.array_equal(keys[rows],seam):
        raise ValueError('Missing shared side')
    use = a<b
    use[order[rows]] = False
    src,dst = np.flatnonzero(use)//3,order[idx[use]]//3
    graph = sparse.coo_matrix((np.ones(len(src)),(src,dst)),shape=(len(f),len(f)))
    count,component = sparse.csgraph.connected_components(graph,directed=False)
    part = component[order[rows]//3]
    requested = owners.T.ravel()
    identity = np.full(count,-1)
    identity[part] = requested
    # The unmeasured complement may comprise multiple holes. Every positive
    # ID must still identify precisely one connected component.
    real = identity[identity>=0]
    if (len(real)!=len(np.unique(real)) or (not allow_gaps and np.any(identity<0))
            or not np.array_equal(identity[part],requested)):
        raise ValueError('Cap connectivity or orientation disagrees with basal cycles')
    return identity[component]
