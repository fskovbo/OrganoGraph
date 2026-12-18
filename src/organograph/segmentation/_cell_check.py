"""Numerical kernels for checking closed polyhedra."""
import numpy as np
from .membrane_repair import njit


@njit(cache=True)
def solid_angle(v,f,offsets,refs,cells,points):
    values = np.zeros(len(cells))
    for i,cell in enumerate(cells):
        if cell<0 or cell+1>=len(offsets):
            raise ValueError('Unknown patch')
        x,y,z = points[i]
        total = 0.
        for k in range(offsets[cell],offsets[cell+1]):
            p = refs[k]
            a,b,c = f[abs(p)-1]
            x1,y1,z1 = v[a,0]-x,v[a,1]-y,v[a,2]-z
            x2,y2,z2 = v[b,0]-x,v[b,1]-y,v[b,2]-z
            x3,y3,z3 = v[c,0]-x,v[c,1]-y,v[c,2]-z
            u = np.sqrt(x1*x1+y1*y1+z1*z1)
            w = np.sqrt(x2*x2+y2*y2+z2*z2)
            r = np.sqrt(x3*x3+y3*y3+z3*z3)
            den = (u*w*r+(x1*x2+y1*y2+z1*z2)*r+
                   (x1*x3+y1*y3+z1*z3)*w+(x2*x3+y2*y3+z2*z3)*u)
            num = x1*(y2*z3-y3*z2)+y1*(z2*x3-z3*x2)+z1*(x2*y3-x3*y2)
            total += np.arctan2(num,den) if p>0 else -np.arctan2(num,den)
        values[i] = total/(2.*np.pi)
    return values


@njit(cache=True)
def nearest(v,f,offsets,refs,cells,points,skip):
    """Closest point on the sides of each requested cell, excluding both caps."""
    out = np.empty_like(points)
    ids = np.full(len(points),-1)
    for i,cell in enumerate(cells):
        if cell<0 or cell+1>=len(offsets):
            raise ValueError('Unknown patch')
        x,y,z = points[i]
        best = np.inf
        for k in range(offsets[cell],offsets[cell+1]):
            face = abs(refs[k])-1
            if face<skip:
                continue
            h = f[face]
            a,b,c = h
            X,Y,Z = v[a,0],v[a,1],v[a,2]
            dx,dy,dz = v[b,0]-X,v[b,1]-Y,v[b,2]-Z
            ex,ey,ez = v[c,0]-X,v[c,1]-Y,v[c,2]-Z
            nx,ny,nz = dy*ez-dz*ey,dz*ex-dx*ez,dx*ey-dy*ex
            denom = nx*nx+ny*ny+nz*nz
            rx,ry,rz = x-X,y-Y,z-Z
            u = nx*(ry*ez-rz*ey)+ny*(rz*ex-rx*ez)+nz*(rx*ey-ry*ex)
            w = nx*(dy*rz-dz*ry)+ny*(dz*rx-dx*rz)+nz*(dx*ry-dy*rx)
            if u>=0 and w>=0 and u+w<=denom and denom>1.e-26:
                t = (nx*rx+ny*ry+nz*rz)/denom
                dist = t*t*denom
                if dist<best:
                    best,ids[i] = dist,face
                    out[i,0],out[i,1],out[i,2] = x-t*nx,y-t*ny,z-t*nz
                continue
            for j in range(3):
                a,b = h[j],h[(j+1)%3]
                X,Y,Z = v[a,0],v[a,1],v[a,2]
                dx,dy,dz = v[b,0]-X,v[b,1]-Y,v[b,2]-Z
                t = min(1.,max(0.,((x-X)*dx+(y-Y)*dy+(z-Z)*dz)/max(1.e-30,dx*dx+dy*dy+dz*dz)))
                A,B,C = X+t*dx,Y+t*dy,Z+t*dz
                dist = (A-x)**2+(B-y)**2+(C-z)**2
                if dist<best:
                    best,ids[i] = dist,face
                    out[i,0],out[i,1],out[i,2] = A,B,C
    return out,ids

