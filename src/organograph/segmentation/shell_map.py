"""One-to-one correspondence of two nested, genus-zero surfaces in physical XYZ."""
from dataclasses import dataclass

import igl
import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree

from ..projection.lateral import unit, dot


def face_area(v,f):
    a,b,c = (v[k] for k in f.T)
    return np.linalg.norm(np.cross(b-a,c-a),axis=1)*.5


def masses(f,a):
    return np.bincount(f.ravel(),weights=np.repeat(a/3,3))


def parent(f):
    """Undo one level of the libigl upsampling used for the measured sheets."""
    t = f.reshape(-1,4,3)
    if not (np.array_equal(t[:,0,1],t[:,1,2]) and np.array_equal(t[:,2,2],t[:,3,2])):
        raise ValueError('Expected nested libigl triangles')
    return np.column_stack([t[:,0,0],t[:,1,0],t[:,3,1]])


def prolong(u,f):
    """Interpolate directions on the original straight triangle before normalization."""
    p = parent(f)
    t = f.reshape(-1,4,3)
    y = np.empty((f.max()+1,3))
    y[:len(u)] = u
    y[t[:,2]] = (u[p]+u[np.roll(p,-1,axis=1)])*.5
    return y


def signed(u,f):
    a,b,c = (u[k] for k in f.T)
    return .5*dot(a,np.cross(b-a,c-a))


def volume(v,f):
    return signed(v,f).sum()/3


def sphere(x,f,*,steps=13,dt=.13):
    """Conformalized mean curvature flow on the larger external sheet."""
    x = x*np.sqrt(4*np.pi/face_area(x,f).sum())
    stiffness = -igl.cotmatrix(x,f)
    for _ in range(steps):
        a = face_area(x,f)
        mass = masses(f,a)
        x -= np.average(x,0,weights=mass)
        x *= np.sqrt(4*np.pi/a.sum())
        x = sparse.linalg.spsolve((sparse.diags(mass)+dt*stiffness).tocsc(),x*mass[:,None])
    return unit(x)


def relax(fun,x,precondition,*,steps,tol=1.e-9,history=8):
    """Limited-memory BFGS with an intrinsic screened Laplacian inverse."""
    value,g = fun(x)
    memory = []
    trace = [value]
    for _ in range(steps):
        q = g.copy()
        coefficients = []
        for s,y,rho in reversed(memory):
            a = rho*np.vdot(q,s)
            coefficients.append(a)
            q -= a*y
        d = precondition(q)
        if memory:
            s,y,rho = memory[-1]
            d *= min(10.,1./max(1.e-10,rho*np.vdot(y,precondition(y))))
        for (s,y,rho),a in zip(memory,reversed(coefficients)):
            d += (a-rho*np.vdot(y,d))*s
        slope = np.vdot(g,d)
        if slope<=1.e-14:
            break
        alpha = 1.
        for _ in range(28):
            new = x-alpha*d
            loss,grad = fun(new)
            if np.isfinite(loss) and loss<=value-1.e-4*alpha*slope:
                break
            alpha *= .5
        else:
            break
        s,y = new-x,grad-g
        change = np.vdot(s,y)
        if change>1.e-14:
            memory.append((s,y,1./change))
            memory = memory[-history:]
        trace.append(loss)
        x,value,g = new,loss,grad
        if len(trace)>4 and trace[-4]-loss<tol*max(1.,abs(loss)):
            break
    return x,np.array(trace)


class SphereMap:
    """Nearly equal area parameterization with a barrier against inverted faces."""
    def __init__(self,x,f):
        self.x,self.f = x,f
        area = face_area(x,f)
        if not (area.min()>0 and len(x)*2==len(f)+4 and volume(x,f)>0):
            raise ValueError('Expected an oriented, genus-zero mesh')
        self.scale = np.sqrt(area.sum()/(4*np.pi))
        self.area = area/self.scale**2
        self.mass = masses(f,self.area)
        self.K = -igl.cotmatrix(x,f).tocsr()
        self.protect = False
        self.linear = 0.
        self.quadratic = 0.
        self.scatter = sparse.csr_matrix((np.ones(f.size),(f.ravel(),np.arange(f.size))),
                                         shape=(len(x),f.size))

    def energy(self,v,ref,weight,bulk,eps):
        norm = np.linalg.norm(v,axis=1,keepdims=True).clip(1.e-10)
        u = v/norm
        a,b,c = (u[k] for k in self.f.T)
        cross = np.cross(b,c)
        j = .5*dot(a,cross)/self.area
        if self.protect and np.min(j)<=1.e-10:
            return np.inf,np.zeros_like(v)
        # Smooth continuation below eps allows an initially folded map to untangle.
        r = np.minimum(j-eps,0.)/eps
        h = -np.log(np.maximum(j,eps))-r+.5*r*r
        derivative = (r-1)/np.maximum(j,eps)
        g = self.K@u
        value = .5*np.vdot(g,u)+np.dot(self.area,bulk*h+j*(self.linear+.5*j*self.quadratic))
        local = np.stack((cross,np.cross(c,a),np.cross(a,b)),axis=1)
        g += self.scatter@(.5*(bulk*derivative+self.linear+self.quadratic*j)[:,None,None]*local).reshape(-1,3)
        difference = u-ref
        w = (weight*self.mass)[:,None]
        cost = w*difference
        value += .5*np.vdot(cost,difference)
        g += cost
        # Penalize radial drift of the optimizer variables without changing the map.
        size = 10.*self.mass[:,None]
        value += .5*np.sum(size*(norm-1.)**2)
        return value,(g-u*dot(g,u)[:,None])/norm+size*(norm-1.)*u

    def solve(self,initial,*,ref=None,weight=0.,bulk=3.,steps=120,epsilon=.08):
        u = unit(initial)
        ref = u if ref is None else ref
        H = self.K+sparse.diags(self.mass*(weight+5.))
        solve = sparse.linalg.factorized(H.tocsc())
        fun = lambda v:self.energy(v,ref,weight,bulk,epsilon)
        new,log = relax(fun,u,solve,steps=steps)
        return unit(new),log


def closest(source,f,points):
    """Closest point barycentrics on a measured or intermediate mesh."""
    distance,ids,xyz = igl.point_mesh_squared_distance(points,source,f)
    w = igl.barycentric_coordinates(xyz,*(source[t] for t in f[ids].T))
    return ids,w,xyz,np.sqrt(distance)


def interpolate(u,f,ids,w):
    return np.einsum('ij,ijk->ik',w,u[f[ids]])


def validate(u,f):
    a,b,c = (unit(u[k]) for k in f.T)
    num = dot(a,np.cross(b,c))
    den = 1+dot(a,b)+dot(b,c)+dot(c,a)
    area = 2*np.arctan2(num,den)
    if not (np.all(area>0) and abs(area.sum()-4*np.pi)<1.e-7):
        raise ValueError(f'Invalid spherical cover, {sum(area<=0)} inversions, area {area.sum()}')
    return area



@dataclass
class Sheet:
    xyz: np.ndarray
    faces: np.ndarray
    rays: np.ndarray

    def __post_init__(self):
        validate(self.rays,self.faces)
        self.inverse = np.linalg.inv(self.rays[self.faces].transpose(0,2,1))
        self.tree = cKDTree(unit(self.rays[self.faces].mean(axis=1)))

    def locate(self,ray):
        """Central projection onto the spherical triangulation, including thin faces."""
        direction = unit(ray)
        owner = np.full(len(ray),-1,int)
        bary = np.zeros_like(ray,dtype=float)
        for k in (3,15,80,400,2000,len(self.faces)):
            idx = np.flatnonzero(owner<0)
            if not len(idx):
                break
            k = min(k,len(self.faces))
            for start in range(0,len(idx),max(1,150000//k)):
                rows = idx[start:start+max(1,150000//k)]
                faces = self.tree.query(direction[rows],k=k)[1]
                raw = np.einsum('nkij,nj->nki',self.inverse[faces],direction[rows])
                margin = np.min(raw,axis=2)
                best = margin.argmax(1)
                ok = margin[np.arange(len(rows)),best]>=-1.e-9
                owner[rows[ok]] = faces[ok,best[ok]]
                b = raw[ok,best[ok]]
                bary[rows[ok]] = b/b.sum(1,keepdims=True)
        if np.any(owner<0):
            raise ValueError('Uncovered directions')
        return owner,bary

    def lift(self,ray):
        return interpolate(self.xyz,self.faces,*self.locate(ray))

    def directions(self,points,faces=None):
        if faces is None:
            faces,w,_,dist = closest(self.xyz,self.faces,points)
            if np.max(dist)>1.e-5:
                raise ValueError('Point off source surface')
        else:
            w = igl.barycentric_coordinates(points,*(self.xyz[t] for t in self.faces[faces].T))
        return interpolate(self.rays,self.faces,faces,w)


def layer_test(outer,inner,*,depths=(0.,.25,.5,.75,1.)):
    """Screen for folded straight columns and oblique entry using the outer tessellation."""
    b,f = outer.xyz,outer.faces
    a = inner.lift(outer.rays)
    d = unit(b-a)
    scores = []
    thickness = np.linalg.norm(a-b,axis=1)
    for t in depths:
        v = (1.-t)*b+t*a
        tri = v[f]
        n = unit(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]))
        scores.append(dot(n,unit(d[f].mean(axis=1))))
    return a,thickness,np.array(scores)

def guide(a,b,f,starts,field,origin_xyz,*,steps=38):
    """Continue short apical membrane tracks along the tissue field towards basal."""
    from ..projection import lateral
    x = starts.astype(float).copy()
    d = unit(x-a)
    tree = cKDTree(b)
    best = np.full(len(x),np.inf)
    out = x.copy()
    for _ in range(steps):
        vel = -lateral.sample(field,x+.5*d,dict(origin_xyz=origin_xyz),lateral.Parameters())
        ok = dot(unit(vel),d)>.15
        d[ok] = unit(.78*unit(vel[ok])+.22*d[ok])
        x += d
        dist = tree.query(x)[0]
        take = (best>1.3)&(dist<best)
        best[take] = dist[take]
        out[take] = x[take]
    return closest(b,f,out)[2]


def correspondence(outer,apex,g,targets,*,compensate=.72,strength=1.):
    """Fit the apical chart to tissue correspondences in the basal chart.

    Compensate for small spherical area in stretched crypts. The density is
    smoothed before changing local weights and the continuation barrier.
    """
    b,f,s = outer.xyz,outer.faces,outer.rays
    am = SphereMap(apex,g)
    bm = SphereMap(b,f)
    ii,w,_,_ = closest(b,f,targets)
    ref = unit(interpolate(s,f,ii,w))
    density = (signed(s,f)/bm.area)[ii]
    m = am.mass
    def smooth(x,weight):
        matrix = (am.K+sparse.diags(m*weight)).tocsc()
        return sparse.linalg.spsolve(matrix,((m*weight)*x.T).T)
    ds = np.exp(smooth(np.log(density),110.)).clip(.001,2.) if compensate else np.ones(len(m))
    u = unit(smooth(ref,450.))
    scale = ds[g].mean(1)
    records = []
    for weight,bulk,eps,steps in [(1200.,.85,.13,180),(1800.,1.4,.05,270),(2200.,1.5,.008,460),
                                  (2200.,1.5,.001,620)]:
        u,loss = am.solve(u,ref=ref,weight=strength*weight/ds**compensate,
                          bulk=bulk,epsilon=eps*scale,steps=steps)
        j = signed(u,g)/am.area
        records.append(dict(barrier=eps,iterations=len(loss)-1,loss=loss[-1],inverted=sum(j<=0)))
        if eps<=.008 and min(j)>0:
            break
    validate(u,g)
    return u,records

def physical(outer,inner,targets,*,pressure=.9,conformal=.85,anchor=1.,rounds=3):
    """Correct exceptional crypt distortion in physical rather than sphere units.

    Freeze the basal spherical density D over one inner solve. The energy
    penalizes shear with (Dirichlet - signed area)/D and area distortion
    with q-1-log(q) plus a quadratic tail, where q = signed Jacobian / D.
    Both distortions therefore have a minimum at the same local scale.
    """
    s,f = outer.rays,outer.faces
    v,g = inner.xyz,inner.faces
    bm,am = SphereMap(outer.xyz,f),SphereMap(v,g)
    de = signed(s,f)/bm.area
    ref = unit(outer.directions(targets))
    grad = igl.grad(v,g).tocsr()
    area = face_area(v,g)
    K = am.K
    smooth = sparse.linalg.factorized((K+sparse.diags(am.mass*420)).tocsc())
    def density(u):
        d = np.log(de[outer.locate(u)[0]])
        return np.exp(smooth(420*am.mass*d)).clip(.0005,4.)
    am.protect = True
    anchor_d = density(ref)
    u = unit(inner.rays)
    log = []
    for epoch in range(rounds):
        D = density(u)[g].mean(1)
        alpha = (1.-conformal)+conformal/D
        am.K = (grad.T@sparse.diags(np.tile(area*alpha,3))@grad).tocsr()
        tail = pressure*.46
        am.linear = (pressure-tail)/D-alpha
        am.quadratic = tail/D**2
        u,h = am.solve(u,ref=ref,weight=anchor*1900./anchor_d,bulk=pressure,
                       epsilon=D*.0003,steps=180)
        validate(u,g)
        d = np.linalg.norm(outer.lift(u)-targets,axis=1)
        log.append(dict(epoch=epoch,loss=h[-1],steps=len(h)-1,
                        median=np.median(d),p90=np.percentile(d,90)))
    return u,log
