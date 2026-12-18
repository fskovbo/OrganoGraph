"""Fit smooth shared curves and junctions in a single regularized image objective."""
from itertools import combinations

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter
from scipy.optimize import minimize
from scipy.sparse import coo_matrix

from . import bcat_polygons as poly, joint_fit
from .membrane_repair import _curve, _edge_sites, njit


@njit(cache=True)
def _profiles(images,ids,pixel,xy,vel):
    """Negative transverse contrast and its derivatives in the tangent plane."""
    val = np.zeros(len(xy))
    gx = np.zeros_like(xy)
    gv = np.zeros_like(xy)
    for k in range(len(xy)):
        start,rows,cols = ids[k]
        dx,dy = vel[k]
        mag = max(.01,np.sqrt(dx*dx+dy*dy))
        nx,ny = -dy/mag,dx/mag
        for offset in (-1.,0.,1.):
            x = (xy[k,0]+nx*offset)/pixel
            y = (xy[k,1]+ny*offset)/pixel
            i,j = int(x),int(y)
            if x<0 or y<0 or i+1>=rows or j+1>=cols:
                continue
            x,y = x-i,y-j
            index = start+i*cols+j
            a,b = images[index],images[index+1]
            c,d = images[index+cols],images[index+cols+1]
            sign = -1. if offset==0 else .19
            val[k] += sign*((1-x)*((1-y)*a+y*b)+x*((1-y)*c+y*d))
            u = sign*((1-y)*(c-a)+y*(d-b))/pixel
            v = sign*((1-x)*(b-a)+x*(d-c))/pixel
            gx[k,0] += u
            gx[k,1] += v
            angular = offset*(u*dx+v*dy)/(mag*mag)
            gv[k,0] -= nx*angular
            gv[k,1] -= ny*angular
    return val,gx,gv


def _basis(n,count):
    knots = np.linspace(0.,1.,n)
    spline = CubicSpline(knots,np.eye(n),bc_type='natural')
    t = (np.arange(count)+.5)/count
    return [spline(t,j) for j in range(3)]


class Splines:
    """One tangent displacement per control, shared by all incident ends."""
    def __init__(self,net,field,*,spacing=1.75,pixel=.21,blur=.245):
        self.net,self.pixel = net,pixel
        keys = net.used_corners()
        shared = {k:i for i,k in enumerate(keys)}
        self.shared = shared
        xyz = [net.xyz[k] for k in keys]
        frames = [net.node_charts[k].basis for k in keys]
        edges = []
        grids,coords,steps,weights,basis = [],[],[],[],[]
        samples,controls,values = [],[],[]
        arms = {k:[] for k in keys}
        offset = 0
        start = 0
        for edge in net.edges():
            a,b = edge
            chart = net.chart_for_edge(edge)
            seg,_ = net.edge_line(edge)
            length = np.linalg.norm(seg[:,0]-seg[:,1],axis=1).sum()
            n = max(2,1+int(np.round(length/spacing)))
            path = _edge_sites(net,edge,np.linspace(0,1,n))
            ctrl = np.r_[shared[a],np.arange(len(xyz),len(xyz)+n-2),shared[b]].astype(int)
            xyz.extend(path[1:-1])
            frames.extend([chart.basis]*(n-2))
            count = max(5,int(np.ceil(length/.37)))
            sample = np.arange(start,start+count)
            arms[a].append((start,1))
            arms[b].append((start+count-1,-1))
            start += count
            edges.append((edge,ctrl,chart,length))
            k = _basis(n,count)
            values.append(np.stack([k[0],k[1]/length,k[2]/length**2]).reshape(3,-1))
            samples.append(np.repeat(sample,n))
            controls.append(np.tile(ctrl,count))
            weights.extend([length/count]*count)
            # Sample once. Subsequent optimizer steps use this smooth image and
            # its exact bilinear gradient, including orientation of the flanks.
            uv = (path-chart.origin)@chart.basis
            low = uv.min(0)-3.25
            size = np.ceil((uv.max(0)+3.25-low)/pixel).astype(int)
            points = low+np.indices(size).reshape(2,-1).T*pixel
            raw = chart.sample(points,field).reshape(tuple(size))
            image = gaussian_filter(np.nan_to_num(raw).clip(0,1.35),blur/pixel)
            grids.append(image.ravel())
            coords.extend([chart.origin@chart.basis+low]*count)
            basis.extend([chart.basis]*count)
            steps.extend([(offset,*size)]*count)
            offset += image.size
        self.edges = edges
        a,b = np.concatenate(samples),np.concatenate(controls)
        self.matrices = [coo_matrix((v,(a,b)),shape=(start,len(xyz))).tocsr()
                         for v in np.concatenate(values,axis=1)]
        self.xyz = np.array(xyz)
        self.frame = np.array(frames)
        self.images,self.ids = np.concatenate(grids),np.array(steps)
        self.low,self.basis,self.w = np.array(coords),np.array(basis),np.array(weights)
        self.links = np.array([(*i,*j) for arm in arms.values() for i,j in combinations(arm,2)],int)
        self.weight = self.matrices[0].T@self.w

    def nodes(self,delta):
        return self.xyz+np.einsum('ijk,ik->ij',self.frame,delta.reshape(-1,2))

    def objective(self,delta,*,stiffness=.33,anchor=.071):
        nodes = self.nodes(delta)
        x,v,accel = (m@nodes for m in self.matrices)
        def project(q):
            return np.einsum('ijk,ij->ik',self.basis,q)
        def world(q):
            return np.einsum('ijk,ik->ij',self.basis,q)
        energy,gx,gv = _profiles(self.images,self.ids,self.pixel,project(x)-self.low,project(v))
        speed = np.linalg.norm(v,axis=1).clip(.01)
        unit = v/speed[:,None]
        # Arc-length strain prevents control points collapsing onto bright spots.
        energy += .68*(speed-1.)**2+.09*speed+stiffness*(accel*accel).sum(1)
        gv = (world(gv)+(1.36*(speed-1.)+.09)[:,None]*unit)*self.w[:,None]
        # Penalize acute angles between incoming tangents on the surface.
        i,a,j,b = self.links.T
        dot = (unit[i]*unit[j]).sum(1)
        cos = a*b*dot
        acute = np.maximum(0.,cos-.23)
        loss = self.w@energy+.085*np.sum((cos+.5)**2)+1.85*(acute@acute)
        coeff = (.17*(cos+.5)+3.7*acute)*a*b
        for h,k in [(i,j),(j,i)]:
            np.add.at(gv,h,(unit[k]-dot[:,None]*unit[h])*(coeff/speed[h])[:,None])
        d = delta.reshape(-1,2)
        loss += anchor*self.weight@(d*d).sum(1)
        m,r,q = self.matrices
        grad = m.T@(world(gx)*self.w[:,None])+r.T@gv+q.T@(2*stiffness*accel*self.w[:,None])
        g = np.einsum('ijk,ij->ik',self.frame,grad)+2*anchor*self.weight[:,None]*d
        return loss,g.ravel()

    def solve(self,*,limit=1.5,steps=40,**kwargs):
        x0 = np.zeros(2*len(self.xyz))
        return minimize(lambda x:self.objective(x,**kwargs),x0,method='L-BFGS-B',jac=True,
                        bounds=[(-limit,limit)]*len(x0),options=dict(maxiter=steps,ftol=1.e-9))

    def lift(self,delta,*,boundary=frozenset(),unlocated=frozenset()):
        """Real mesh lift with iterative rollback of invalid or intersecting sides."""
        nodes = self.nodes(delta)
        frozen = {k for e in boundary for k in e}
        frozen.update(k for c in unlocated for k in self.net.cells[c])
        trial = self.net.clone()
        for k,i in self.shared.items():
            chart = trial.node_charts[k]
            uv = (nodes[i]-chart.origin)@chart.basis
            point = chart.lift(uv)[0]
            if not np.isfinite(point).all():
                frozen.add(k)
                continue
            trial.xyz[k] = point
            trial.coordinates[k] = uv
        changed = set(self.shared)
        while changed:
            for k in frozen:
                trial.xyz[k] = self.net.xyz[k]
                trial.coordinates[k] = self.net.coordinates[k]
            bad = set()
            for e,ctrl,chart,length in self.edges:
                if not changed.intersection(e):
                    continue
                a,b = e
                if a in frozen and b in frozen:
                    trial.saved_curves[e] = self.net.edge_line(e)
                    continue
                xyz = nodes[ctrl].copy()
                xyz[0],xyz[-1] = trial.xyz[a],trial.xyz[b]
                uv = (xyz-chart.origin)@chart.basis
                spline = CubicSpline(np.linspace(0,1,len(uv)),uv,bc_type='natural')
                path = chart.lift(spline(np.linspace(0,1,max(4,1+int(np.ceil(length/.42))))))
                path[0],path[-1] = xyz[0],xyz[-1]
                try:
                    if np.linalg.norm(xyz[0]-xyz[-1])<.56:
                        raise ValueError('Short side')
                    trial.saved_curves[e] = _curve(chart,path)
                except ValueError:
                    bad.update(e)
            if not bad:
                for e in poly.crossing_edges(trial):
                    bad.update(e)
                errors = joint_fit.PatchIndex(trial).errors
                for c,ring in trial.cells.items():
                    shape = trial.cell_shape(c)
                    if c in errors or not shape['valid'] or shape['area']<5.:
                        bad.update(ring)
            changed = bad-frozen
            frozen.update(bad)
        joint_fit.validate_geometry(trial,boundary=boundary)
        if unlocated:
            if joint_fit.PatchIndex(trial).errors.keys()-set(unlocated):
                raise poly.ChartError('Alignment introduced an ambiguous patch')
        else:
            joint_fit.validated_index(trial)
        return trial,frozen
