"""Fast rotation-invariant descriptors of the completed radial villus field."""
from functools import lru_cache
import numpy as np
from scipy.spatial import ConvexHull
from .villus import fibonacci_sphere,sphere_basis
from organograph.crypt_morphology.patches import surface_moments,triangle_areas


@lru_cache(maxsize=16)
def villus_mesh_grid(degree,n_points=768):
    directions=fibonacci_sphere(n_points);faces=ConvexHull(directions).simplices.copy()
    inward=np.einsum('ij,ij->i',np.cross(directions[faces[:,1]]-directions[faces[:,0]],directions[faces[:,2]]-directions[faces[:,0]]),directions[faces].mean(1))<0
    faces[inward]=faces[inward][:,[0,2,1]]
    return directions,faces,sphere_basis(directions,degree)


def villus_morphometrics(rep,*,n_points=768):
    """Completed host shape descriptors, not measurements of unobserved tissue.

    Use the same completion convention for observed fits and generated shapes.
    Geometry fidelity on observed tissue is evaluated separately with its mask.
    """
    d,f,b=villus_mesh_grid(rep.degree,n_points);logr=rep.log_scale+b@rep.coefficients
    if not np.isfinite(logr).all() or np.abs(logr).max()>30:raise ValueError('Invalid villus radius')
    v=np.exp(logr)[:,None]*d;area,center,radius=surface_moments(v,f)
    tri=v[f]-center;weights=triangle_areas(v,f);s=tri.sum(1)
    cov=(np.einsum('n,nai,naj->ij',weights,tri,tri)+np.einsum('n,ni,nj->ij',weights,s,s))/(12*area)
    values=np.maximum(np.linalg.eigvalsh(cov),1e-30)
    volume=abs(float(np.einsum('ij,ij->i',v[f[:,0]],np.cross(v[f[:,1]],v[f[:,2]])).sum()/6))
    return dict(villus_rms=radius,villus_elongation=float(np.sqrt(values[2]/values[1])),
        villus_flatness=float(np.sqrt(values[0]/values[2])),villus_area=area,villus_volume=volume,
        villus_sphericity=float(np.cbrt(36*np.pi*volume**2)/area)),v+rep.origin,f
