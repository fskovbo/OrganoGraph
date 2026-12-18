"""Shared ruled and curved walls in the measured epithelial shell.

A common displacement field on the midpoint coordinates bends the columns.
All cells sharing an edge or a corner use identical positions at every depth.
"""
from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.ndimage import map_coordinates

from .shell_map import unit,dot


def length(x):
    return np.linalg.norm(x,axis=-1)


def sample(volume,xyz):
    coord = (xyz-volume['origin_xyz'])[...,::-1]/volume['spacing_zyx']
    return map_coordinates(volume['image'],np.moveaxis(coord,-1,0),order=1,
                           output=np.float32,mode='constant',cval=np.nan,prefilter=False)


def profile(volume,x,n,offsets):
    return sample(volume,x[...,None,:]+n[...,None,:]*np.asarray(offsets)[:,None])


def basis(t,modes):
    """Fixed ends. One mode gives a quadratic bow, two allow an S-shaped bend."""
    t = np.atleast_1d(t)
    return np.stack((4*t*(1.-t),np.sin(2*np.pi*t),np.sin(3*np.pi*t)),axis=1)[:,:modes]


def evaluate(b,a,coeff,t):
    t = np.atleast_1d(t)
    x = b[None]+t[:,None,None]*(a-b)[None]
    if coeff is not None:
        x += np.einsum('jk,kni->jni',basis(t,len(coeff)),coeff)
    return x


def lines(seams,t,coeff=None):
    """Coordinates of all welded seam nodes at the requested relative depths."""
    return evaluate(seams.basal,seams.apical,coeff,t)


@dataclass(frozen=True)
class Bend:
    modes: int = 2
    spacing: float = 2.45
    maximum: float = 1.45
    anchor: float = .22
    iterations: int = 4
    search: float = 1.0

    def __post_init__(self):
        if not (1<=self.modes<=3 and self.spacing>0 and self.maximum>0 and
                self.anchor>0 and self.iterations>0 and self.search>0):
            raise ValueError('Invalid wall regularization')


class Lattice:
    """Trilinear splat and interpolation on occupied lattice nodes only."""
    def __init__(self,x,spacing):
        self.spacing = spacing
        self.origin = x.min(0)-spacing*3
        self.shape = np.ceil((x.max(0)-self.origin)/spacing).astype(int)+4
        idx,weights = self.coordinates(x)
        self.nodes = np.unique(idx)
        self.W = self.matrix(idx,weights)

    def coordinates(self,x):
        p = (x-self.origin)/self.spacing
        i = np.floor(p).astype(int)
        bits = np.array([[k&1,(k>>1)&1,(k>>2)&1] for k in range(8)])
        w = np.where(bits,p[:,None]-i[:,None],1.-p[:,None]+i[:,None]).prod(2)
        idx = i[:,None]+bits
        ok = ((idx>=0)&(idx<self.shape)).all(axis=2)
        idx = np.ravel_multi_index(idx.transpose(2,0,1),self.shape,mode='clip')
        return idx,w*ok

    def matrix(self,idx,weights):
        ids = np.searchsorted(self.nodes,idx).clip(0,len(self.nodes)-1)
        w = weights*(self.nodes[ids]==idx)
        return sparse.csr_matrix((w.ravel(),ids.ravel(),np.arange(0,w.size+1,8)),
                                 shape=(len(w),len(self.nodes)))

    def apply(self,x,coeff):
        return np.stack([self.matrix(*self.coordinates(x))@c for c in coeff])


def stations(seam,*,spacing=.47):
    """Uniform arc-length quadrature on each shared wall, keeping short edges."""
    i,j = seam.edges.T
    size = .5*(length(seam.basal[j]-seam.basal[i])+length(seam.apical[j]-seam.apical[i]))
    edge = seam.edge_id
    if np.any(np.diff(edge)<0):
        raise ValueError('Expected consecutive segments along each edge')
    total = np.bincount(edge,weights=size)
    count = np.maximum(1,np.ceil(total/spacing).astype(int))
    run = np.repeat(np.arange(len(count)),count)
    weight = total/count
    s = np.cumsum(total)-total
    first = np.cumsum(count)-count
    position = s[run]+(np.arange(len(run))+.5-first[run])*weight[run]
    ends = np.cumsum(size)
    k = np.searchsorted(ends,position)
    t = ((position-ends[k])/size[k]+1.)[:,None]
    def points(x):
        return (1.-t)*x[i[k]]+t*x[j[k]]
    return points(seam.basal),points(seam.apical),weight[run],run,i[k],j[k],t[:,0]


def _cross_section(b,a,tangent,t,coeff):
    x = evaluate(b,a,coeff,t)
    if coeff is None:
        direction = a-b
    else:
        direction = evaluate(b,a,coeff,t+.001)-evaluate(b,a,coeff,t-.001)
    return x,unit(np.cross(direction,tangent))


def _response(profiles):
    """Normalized difference from both flanks, with a noise floor from the specimen."""
    left,center,right = profiles.transpose(2,0,1)
    floor = np.nanpercentile(profiles,35)*.12+1.
    mean = .5*(left+right)
    scale = np.maximum(floor,.5*(center+mean))
    contrast = np.clip((center-mean)/scale,-1.,1.)
    ridge = (center>np.maximum(left,right))&(contrast>.08)
    return contrast,ridge


class Walls:
    train = np.linspace(.16,.84,7)
    check = (train[1:]+train[:-1])*.5

    def __init__(self,seams,volume,*,spacing=.47):
        self.seam,self.volume = seams,volume
        self.b,self.a,self.w,self.edge,self.i,self.j,self.s = stations(seams,spacing=spacing)
        self.mid = .5*(self.b+self.a)
        self.base = seams.basal[self.j]-seams.basal[self.i]
        self.end = seams.apical[self.j]-seams.apical[self.i]

    def at(self,t,coeff=None):
        d = self.base[None]+t[:,None,None]*(self.end-self.base)[None]
        return _cross_section(self.b,self.a,d,t,coeff)

    def actual(self,verts,t):
        """Positions and normals on the exported wall triangles at the quadrature sites."""
        steps = len(verts)-1
        a = np.minimum((t*steps).astype(int),steps-1)
        v = (t*steps-a)[:,None,None]
        u = self.s[None,:,None]
        p,q = verts[a[:,None],self.i],verts[a[:,None],self.j]
        r,s = verts[a[:,None]+1,self.i],verts[a[:,None]+1,self.j]
        x = p*(1.-np.maximum(u,v))+s*np.minimum(u,v)+q*np.maximum(u-v,0.)+r*np.maximum(v-u,0.)
        normal = unit(np.where(v>u,np.cross(r-p,s-r),np.cross(s-q,q-p)))
        return x,normal

    def score(self,coeff=None,*,train=False,flank=1.,per_edge=False,verts=None):
        t = self.train if train else self.check
        x,n = self.at(t,coeff) if verts is None else self.actual(verts,t)
        z = profile(self.volume,x,n,[-flank,0.,flank])
        contrast,ridge = _response(z)
        observed = np.isfinite(contrast)
        good = observed.sum(0)
        if per_edge:
            def summarize(y):
                return np.bincount(self.edge,self.w*y.sum(0))/np.bincount(self.edge,self.w*good).clip(1.e-10)
            return summarize(np.nan_to_num(contrast)),summarize(ridge)
        return dict(contrast=np.nansum(contrast*self.w)/(self.w@good),
                    peaks=np.sum(ridge*self.w)/(self.w@good),observed=observed.mean())

    def solve(self,p=Bend()):
        lattice = Lattice(self.mid,p.spacing)
        W = lattice.W
        coeff = np.zeros((p.modes,W.shape[1],3))
        t = self.train
        shape = basis(t,p.modes)
        penalty = p.anchor*np.array([1.,2.,4.])[:p.modes]
        norm = W.T@self.w
        offsets = np.arange(-8,9)*p.search/5
        shifts = offsets[3:-3]
        for _ in range(p.iterations):
            old = np.stack([W@c for c in coeff])
            x,n = self.at(t,old)
            z = profile(self.volume,x,n,offsets)
            # Favor lines with two dark flanks, using the same sample spacing at all depths.
            obs = np.isfinite(z).all(axis=2)
            z = np.nan_to_num(z)
            span = np.maximum(z.max(2)-z.min(2),np.mean(z,axis=2)*.24+2.)
            core = z[:,:,3:-3]
            left,right = z[:,:,:-6],z[:,:,6:]
            response = ((core-.25*(left+right))-.55*z.mean(2)[:,:,None])/span[:,:,None]
            strength = (core-.5*(left+right))/span[:,:,None]
            rank = response-.14*(shifts/p.search)**2
            soft = np.exp(7.*(rank-rank.max(2,keepdims=True)))
            soft /= soft.sum(2,keepdims=True)
            confidence = (soft*strength).sum(2).clip(0.,1.)*obs
            delta = (soft@shifts)[:,:,None]*n
            next_coeff = []
            for k,c in enumerate(coeff):
                weight = confidence*self.w*shape[:,k,None]
                target = W.T@(weight[:,:,None]*delta).sum(0)
                den = W.T@np.sum(weight*shape[:,k,None],axis=0)
                reg = norm*penalty[k]
                next_coeff.append(c+.94*(target-reg[:,None]*c)/(den+reg).clip(1.e-8)[:,None])
            coeff = np.stack(next_coeff)
            curve = np.einsum('tm,mnk->tnk',basis(np.linspace(0,1,25),p.modes),coeff)
            coeff /= np.maximum(1.,length(curve).max(0)/p.maximum)[None,:,None]
        return lattice,coeff


def entry_bend(seam,sheet,*,cosine=.32):
    """Short bend toward the tissue under oblique basal contacts.

    The first derivative of the shift vanishes at the lumen. On the basal
    side it supplies the missing normal component for shallow incidence.
    """
    import igl
    from .shell_map import interpolate
    normals = igl.per_vertex_normals(sheet.xyz,sheet.faces)
    n = np.zeros_like(seam.basal)
    tri = seam.basal_face
    for i in seam.edges.T:
        w = igl.barycentric_coordinates(seam.basal[i],*sheet.xyz[sheet.faces[tri]].transpose(1,0,2))
        n[i] = unit(interpolate(normals,sheet.faces,tri,w))
    direction = seam.basal-seam.apical
    cos = dot(n,unit(direction))
    shift = -(np.maximum(0.,cosine-cos)*length(direction)/8)[:,None]*n
    return np.stack((shift,2/np.pi*shift,np.zeros_like(shift)))


def along_wall(seam):
    """Shift the mid-depth edge toward its chord, preserving every junction."""
    i,j = seam.edges.T
    x,y = seam.basal,seam.apical
    arc = np.r_[0.,np.cumsum(length(x[i]-x[j])+length(y[i]-y[j]))]
    first = np.r_[0,np.flatnonzero(np.diff(seam.edge_id))+1]
    last = np.r_[first[1:],len(i)]
    start,stop = first[seam.edge_id],last[seam.edge_id]
    u = ((arc[:-1]-arc[start])/(arc[stop]-arc[start]))[:,None]
    mid = .5*(x+y)
    adj = np.zeros_like(x)
    adj[i] = mid[i[start]]*(1.-u)+mid[j[stop-1]]*u-mid[i]
    adj[i[first]] = 0.
    adj[j[last-1]] = 0.
    return adj

def ambient(model,initial,coeff,*,spacing=1.6,repeats=1,fade=1.):
    """Apply motion in physical neighborhoods at each depth.

    Straight-only neighbors at one interface can almost coincide at the
    other. Interpolate the movement in the actual section instead of using
    the same neighborhood throughout the tissue.
    """
    t = np.linspace(0.,1.,len(initial))
    offset = np.zeros_like(initial)
    displacement = np.einsum('tm,mnk->tnk',basis(t,len(coeff)),coeff)
    for k in range(1,len(initial)-1):
        x = initial[k]
        pos = x[model.i]*(1.-model.s[:,None])+x[model.j]*model.s[:,None]
        lattice = Lattice(pos,spacing)
        W = lattice.W
        denom = W.T@model.w
        proposal = displacement[k]
        for _ in range(repeats):
            v = (W.T@(model.w[:,None]*proposal))/(denom+.03)[:,None]
            proposal = W@v
        offset[k] = (lattice.matrix(*lattice.coordinates(x))@v)*(4*t[k]*(1-t[k]))**fade
    return offset

