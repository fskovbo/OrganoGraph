"""Intrinsic registration of an intact basal cell complex to the lumen.

Displacements are tangential in microns. They change the chart, never the
observed mesh. The Jacobian limiter protects the orientation of every face.
"""
from dataclasses import dataclass

import igl
import numpy as np
from scipy import sparse

from . import shell_map as sm
from .shell_map import dot,unit


@dataclass(frozen=True)
class Warp:
    ridge: float = 1.
    nuclei: float = 0.
    pressure: float = 0.
    smooth: float = .85
    anchor: float = .16
    radius: float = .88
    rate: float = .68
    max_update: float = .52
    density_scale: float = 1.65
    independent: float = 0.
    lateral: float = 0.
    tension: float = 0.
    onset: float = 3.9
    paired: float = 0.


def scatter(vertices,w,val,size):
    ii = vertices.ravel()
    if val.ndim==1:
        return np.bincount(ii,(w*val[:,None]).ravel(),minlength=size)
    return np.column_stack([np.bincount(ii,(w*x[:,None]).ravel(),minlength=size) for x in val.T])


def advect(u,du,f,reference):
    """Limit updates locally to avoid both flips and near-singular new triangles."""
    before = sm.signed(u,f)
    minimum = np.maximum(.44*before,np.minimum(.26*reference,.97*before))
    maximum = np.minimum(2.2*before,np.maximum(4.*reference,1.03*before))
    # Limit neighboring step sizes together. Zeroing only a single triangle
    # can produce a new fold one ring farther out at each attempted update.
    fraction = np.ones(len(u))
    for k in range(48):
        proposal = unit(u+du*fraction[:,None])
        area = sm.signed(proposal,f)
        bad = (area<minimum)|(area>maximum)
        if not bad.any():
            return proposal,int(k)
        ids = np.unique(f[bad])
        fraction[ids] *= .55
        for _ in range(3):
            values = fraction[f]
            low = values.min(1)
            disjoint = values.max(1)>low+.28
            if not np.any(disjoint):
                break
            np.minimum.at(fraction,f[disjoint],(low[disjoint]+.28)[:,None])
    raise ValueError('Surface registration failed to find a safe local update')


class Registration:
    """Surface optical flow from oriented ridges, estimated cell density and landmarks."""
    def __init__(self,outer,inner,segments,faces,ridges,*,landmarks=None,independent=None,volume=None,network=None,targets=None):
        self.outer = outer
        self.network = network
        self.targets = targets
        self.x,self.f = x,f = inner.xyz,inner.faces
        self.initial = unit(inner.rays)
        self.reference = sm.signed(self.initial,f)
        self.ridges = ridges
        self.independent = independent
        self.volume = volume
        self.landmarks = landmarks
        self.normal = igl.per_vertex_normals(x,f)
        self.K = -igl.cotmatrix(x,f).tocsr()
        self.m = sm.masses(f,sm.face_area(x,f))
        # Face gradients averaged at each vertex.
        area = sm.face_area(x,f)
        avg = sparse.csr_matrix((np.repeat(area/3,3),(f.ravel(),np.repeat(np.arange(len(f)),3))),
                                shape=(len(x),len(f)))
        avg = sparse.diags(1./self.m)@avg
        G = igl.grad(x,f).tocsr()
        self.grad = [avg@G[i*len(f):(i+1)*len(f)] for i in range(3)]
        self.filters = {}
        # Sample the original segments with their physical length measure.
        length = np.linalg.norm(segments[:,1]-segments[:,0],axis=1)
        use = length>1.e-4
        self.weight = length[use]
        self.stations = segments[use].mean(1)
        self.base_tangent = segments[use,1]-segments[use,0]
        self.ray = outer.directions(segments[use].mean(1),faces[use])
        self.tangent = outer.directions(segments[use,1],faces[use])-outer.directions(segments[use,0],faces[use])
        self.basal_scale = sm.face_area(outer.xyz,outer.faces)/sm.signed(outer.rays,outer.faces)
        self.area = area

    def filter(self,radius):
        if radius not in self.filters:
            h = sparse.diags(self.m)+radius**2*self.K
            self.filters[radius] = sparse.linalg.factorized(h.tocsc())
        return self.filters[radius]

    def pressure(self,sheet,radius):
        """Diffuse the log of the physical area ratio, preserving local variability."""
        u,f = sheet.rays,self.f
        ids,_ = self.outer.locate(u)
        j = sm.masses(f,sm.signed(u,f))/self.m*self.basal_scale[ids]
        value = self.filter(radius)(self.m*np.log(np.maximum(j,.01)))
        return -radius**2*np.column_stack([g@value for g in self.grad])

    def contours(self,sheet,radius,mix,lateral):
        tri,w = sheet.locate(self.ray)
        v = self.f[tri]
        x = sm.interpolate(self.x,self.f,tri,w)
        n = unit(sm.interpolate(self.normal,self.f,tri,w))
        # Differentiate the local central projection to orient each transported edge.
        a = np.einsum('ijk,ik->ij',sheet.inverse[tri],self.tangent)
        tangent = unit(sm.interpolate(self.x,self.f,tri,a-w*a.sum(1,keepdims=True)))
        transverse = unit(np.cross(n,tangent))
        mass,delta = self.offer(x,tangent,transverse,self.ridges,radius)
        if mix:
            tm,td = self.offer(x,tangent,transverse,self.independent,radius)
            mass = (1.-mix)*mass+mix*tm
            delta = (1.-mix)*delta+mix*td
        if lateral:
            strength,motion = self.cross_sections(x,transverse,tangent)
            mass += lateral*strength
            delta += lateral*motion
        return scatter(v,w,mass,len(self.x)),scatter(v,w,delta,len(self.x))

    def cross_sections(self,x,transverse,tangent):
        """Estimate how far the lumen end needs to move from three raw sections."""
        from .cell_walls import profile
        t = np.array([.56,.71,.86])[:,None,None]
        positions = self.stations+t*(x-self.stations)
        axis = unit(np.cross(x-self.stations,(1.-t)*unit(self.base_tangent)+t*tangent))
        samples = profile(self.volume,positions,axis,np.arange(-7,8)*.21)
        keep = np.isfinite(samples).all(2)
        samples = np.nan_to_num(samples)
        dynamic = np.ptp(samples,axis=2)
        z = samples/(samples.mean(axis=2)*.22+dynamic+1.)[:,:,None]
        strength = z[:,:,3:-3]-.5*(z[:,:,6:]+z[:,:,:-6])
        offset = np.arange(-4,5)*.21
        score = .55*z[:,:,3:-3]+.45*strength-.17*offset**2
        w = np.exp(7.*(score-score.max(2,keepdims=True)))
        w /= w.sum(2,keepdims=True)
        reliability = np.clip(np.sum(w*strength,axis=2),0.,1.)*keep
        response = dot(axis,transverse)*t[:,:,0]
        force = np.sum(reliability*response*(w@offset),axis=0)
        stiffness = np.sum(reliability*response**2,axis=0)
        return stiffness*self.weight,transverse*(self.weight*force)[:,None]

    def offer(self,x,tangent,transverse,ridges,radius):
        dist,idx = ridges.tree.query(x,k=7)
        delta = ridges.x[idx]-x[:,None]
        lateral = dot(delta,transverse[:,None])
        angle = abs(dot(transverse[:,None],ridges.axis[idx]))
        cost = (dist/radius)**2+.8*(1.-angle**2)+.18*(1.-ridges.w[idx])
        cost += (dot(delta,tangent[:,None])/.52)**2
        k = np.arange(len(x)),cost.argmin(1)
        merit = np.clip(1.-cost[k]/1.8,0.,1.)*(.25+.75*ridges.w[idx[k]])*angle[k]**2
        confidence = self.weight*merit
        d = transverse*lateral[k][:,None]
        return confidence,confidence[:,None]*d

    def markers(self,sheet,sites):
        ray,target,weight = sites
        tri,w = sheet.locate(ray)
        x = sm.interpolate(self.x,self.f,tri,w)
        v = self.f[tri]
        delta = target-x
        dist = np.linalg.norm(delta,axis=1)
        confidence = weight/(1.+(dist/2.6)**2)
        return scatter(v,w,confidence,len(self.x)),scatter(v,w,confidence[:,None]*delta,len(self.x))

    def shape_force(self,sheet,onset):
        """Regularize highly elongated caps using the first variation of P/sqrt(A).

        Weight grows above the preferred shape index and saturates to keep tiny crypt caps from
        dominating the update. Each shared segment feels both cell tensions
        and the pressure difference between its two owners. The motion is
        pulled back to the vertices of the fixed measured lumen.
        """
        from . import cell_caps as cc
        s = cc.trace(self.outer,sheet,*self.network)
        cap = cc.partition(sheet,s.apical,s.edges,s.apical_face,s.owners)
        length = np.linalg.norm(s.apical[s.edges[:,1]]-s.apical[s.edges[:,0]],axis=1)
        area = cap.areas().clip(.1)
        perimeter = sum(np.bincount(c,length,minlength=len(area)) for c in s.owners.T)
        tension = np.clip((perimeter/np.sqrt(area)-onset)/1.8,0.,1.)
        pressure = tension*np.minimum(2.5,perimeter/(2*area))
        i,j = s.owners.T
        v = self.f[s.apical_face]
        a,b,c = (self.x[k] for k in v.T)
        x,y = s.apical[s.edges.T]
        u = unit(y-x)
        along = u*(tension[i]+tension[j])[:,None]
        outward = np.cross(u,unit(np.cross(b-a,c-a)))
        across = outward*(.5*length*(pressure[i]-pressure[j]))[:,None]
        w = igl.barycentric_coordinates(x,a,b,c)
        z = igl.barycentric_coordinates(y,a,b,c)
        size = len(self.x)
        rhs = scatter(v,w,across+along,size)+scatter(v,z,across-along,size)
        mass = scatter(v,.5*(w+z),length*(tension[i]+tension[j]),size)
        return mass,rhs

    def run(self,p,steps):
        if not (p.smooth>0 and p.anchor>0 and p.radius>0 and p.max_update>0 and p.rate>0):
            raise ValueError('Invalid registration scales')
        total = np.zeros_like(self.x)
        u = self.initial.copy()
        log = []
        smooth = self.filter(p.smooth)
        for k in range(steps):
            sheet = sm.Sheet(self.x,self.f,u)
            rhs = -p.anchor*self.m[:,None]*total
            lhs = p.anchor*self.m
            if p.pressure:
                d = self.pressure(sheet,p.density_scale)
                rhs += p.pressure*self.m[:,None]*d
                lhs += .45*p.pressure*self.m
            if p.ridge:
                mass,delta = self.contours(sheet,p.radius,p.independent,p.lateral)
                rhs += p.ridge*delta
                lhs += p.ridge*mass
            if p.tension:
                mass,delta = self.shape_force(sheet,p.onset)
                rhs += p.tension*delta
                lhs += p.tension*mass
            if p.nuclei:
                mass,delta = self.markers(sheet,self.landmarks)
                rhs += p.nuclei*delta
                lhs += p.nuclei*mass
            if p.paired:
                mass,delta = self.markers(sheet,self.targets)
                rhs += p.paired*delta
                lhs += p.paired*mass
            d = p.rate*smooth(rhs)/smooth(lhs)[:,None].clip(1.e-6)
            d -= self.normal*dot(d,self.normal)[:,None]
            d /= np.maximum(1.,np.linalg.norm(d,axis=1,keepdims=True)/p.max_update)
            du = -sum((g@u)*x[:,None] for g,x in zip(self.grad,d.T))
            new,n = advect(u,du.copy(),self.f,self.reference)
            fraction = np.linalg.norm(new-u,axis=1)/np.linalg.norm(du,axis=1).clip(1.e-10)
            total += d*fraction[:,None].clip(0,1)
            u = new
            log.append(dict(step=k+1,limited=n,update=np.linalg.norm(d,axis=1).mean(),
                            movement=np.linalg.norm(total,axis=1).mean()))
            yield u,log[-1]
