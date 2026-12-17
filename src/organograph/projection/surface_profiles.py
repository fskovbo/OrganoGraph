"""Tangent profiles on a dense subdivision, traversing only connected faces."""
import numpy as np
from numba import njit, prange


def adjacency(faces):
    """Face across the edge opposite each corner, or -1 at the border."""
    edges = np.sort(faces[:, [[1,2], [2,0], [0,1]]], axis=-1).reshape(-1,2)
    _, inverse, count = np.unique(edges, axis=0, return_inverse=True, return_counts=True)
    if np.any(count > 2):
        raise ValueError('Non-manifold surface')
    ix = inverse.ravel()
    face = np.arange(len(ix))//3
    neighbor = np.bincount(ix, weights=face)[ix]-face
    return np.where(count[ix]==2, neighbor, -1).astype('i').reshape(-1,3)


@njit(cache=True)
def _area(a,b,n):
    return ((a[1]*b[2]-a[2]*b[1])*n[0]+(a[2]*b[0]-a[0]*b[2])*n[1]
            +(a[0]*b[1]-a[1]*b[0])*n[2])


@njit(cache=True)
def _find(x, n, face, tri, adjacent, sign):
    # A query launched on one side of a fold must never snap to the other.
    for _ in range(32):
        origin, ab, ac, normal = tri[face]
        if sign*(normal[0]*n[0]+normal[1]*n[1]+normal[2]*n[2]) < .4:
            break
        r = x-origin
        det = _area(ab, ac, n)
        b, c = _area(r,ac,n)/det, _area(ab,r,n)/det
        a = 1.-b-c
        if min(a,b,c) >= -1.e-6:
            return face, a, b, c
        edge = 0 if a<=b and a<=c else 1 if b<=c else 2
        face = adjacent[face,edge]
        if face<0:
            break
    return -1, 0., 0., 0.


@njit(cache=True, parallel=True)
def _walk(xyz, normals, ids, axes, distances, tri, adjacent, first, faces, levels, values):
    out = np.full((len(ids), axes.shape[1], 2, len(distances), values.shape[1]), np.nan, np.float32)
    for i in prange(len(ids)):
        v = ids[i]
        n = normals[v]
        f0 = first[v]
        sign = 1. if np.dot(tri[f0,3], n)>0 else -1.
        for j in range(axes.shape[1]):
            for k in range(2):
                f = f0
                for l,d in enumerate(distances):
                    x = xyz[v]+(2*k-1)*d*axes[i,j]
                    f,a,b,c = _find(x,n,f,tri,adjacent,sign)
                    if f<0:
                        break
                    child = f
                    for _ in range(levels):
                        child *= 4
                        if a>=.5:
                            a,b,c = 2*a-1,2*b,2*c
                        elif b>=.5:
                            child += 1
                            a,b,c = 2*a,2*b-1,2*c
                        elif c>=.5:
                            child += 2
                            a,b,c = 2*a,2*b,2*c-1
                        else:
                            child += 3
                            a,b,c = 1-2*c,1-2*a,1-2*b
                    u,v1,w = faces[child]
                    for h in range(values.shape[1]):
                        out[i,j,k,l,h] = a*values[u,h]+b*values[v1,h]+c*values[w,h]
    return out


class Profiles:
    """Fixed mesh and tangent directions. Distances are in micrometres."""
    def __init__(self, base_faces, xyz, faces, normals, levels=2):
        if (levels < 0 or len(faces)!=len(base_faces)*4**levels
                or np.shape(normals)!=np.shape(xyz) or np.shape(xyz)!=(len(xyz),3)
                or not np.isfinite(normals).all() or not np.isfinite(xyz).all()
                or not np.allclose(np.linalg.norm(normals,axis=1),1.,atol=.001)):
            raise ValueError('Expected nested triangle order and finite unit normals')
        for f in (base_faces, faces):
            if f.ndim!=2 or f.shape[1]!=3 or f.min()<0 or f.max()>=len(xyz):
                raise ValueError('Invalid face indices')
        self.adjacent = adjacency(base_faces)
        a,b,c = np.asarray(xyz, float)[base_faces].transpose(1,0,2)
        normal = np.cross(b-a,c-a)
        area = np.linalg.norm(normal,axis=1,keepdims=True)
        if (area==0).any():
            raise ValueError('Degenerate face')
        normal /= area
        self.tri = np.ascontiguousarray(np.stack((a,b-a,c-a,normal),axis=1))
        self.xyz = np.ascontiguousarray(xyz, float)
        self.normals = np.ascontiguousarray(normals, float)
        self.levels = levels
        self.faces = faces
        self.first = np.full(len(xyz),-1,dtype=np.int32)
        self.first[faces.ravel()] = np.repeat(np.arange(len(base_faces)), 3*4**levels)

    def sample(self, ids, axes, distances, values):
        ids = np.asarray(ids,np.int64)
        if (ids.ndim!=1 or np.any(ids<0) or np.any(ids>=len(self.xyz)) or (self.first[ids]<0).any()
                or axes.ndim!=3 or axes.shape[0]!=len(ids) or axes.shape[2]!=3
                or np.ndim(distances)!=1 or values.ndim!=2 or len(values)!=len(self.xyz)):
            raise ValueError('Invalid profile indices, axes, distances or field shape')
        return _walk(self.xyz,self.normals,ids,np.ascontiguousarray(axes,float),
                     np.asarray(distances,float),self.tri,self.adjacent,self.first,self.faces,
                     self.levels,np.ascontiguousarray(values,np.float32))
