"""Rigid joint transforms and reversible attachment coordinates for learning."""
from functools import lru_cache
from dataclasses import replace
import numpy as np
from .villus import sphere_basis, reconstruct_villus
from organograph.crypt_morphology.radial_representation import RadialFrame


@lru_cache(maxsize=8)
def sphere_quadrature(degree):
    """Product quadrature exact for products of harmonics through the degree."""
    z,w=np.polynomial.legendre.leggauss(degree+1)
    phi=np.arange(2*degree+1)*2*np.pi/(2*degree+1)
    zz=np.repeat(z,len(phi));pp=np.tile(phi,len(z))
    directions=np.column_stack([np.sqrt(1-zz*zz)*np.cos(pp),np.sqrt(1-zz*zz)*np.sin(pp),zz])
    weights=np.repeat(w/(2*len(phi)),len(phi))
    return directions,weights,sphere_basis(directions,degree)


def principal_frame(covariance,points,weights):
    """Right-handed area-principal axes with geometric signs and ambiguity audit.

    No population statistics are fitted. Near-equal eigenvalues remain flagged;
    no unique anatomical orientation exists for a perfectly symmetric shape.
    """
    values,axes=np.linalg.eigh(covariance);order=np.argsort(values)[::-1]
    values,axes=values[order],axes[:,order]
    points=np.asarray(points);weights=np.asarray(weights);center=weights@points
    local=(points-center)@axes
    third=np.sum(weights[:,None]*local**3,axis=0)
    normalized=third/np.maximum(values,1e-30)**1.5
    for i in range(2):
        sign=third[i]
        if abs(normalized[i])<1e-6:sign=local[np.argmax(abs(local[:,i])),i]
        if sign<0:axes[:,i]*=-1
    axes[:,2]=np.cross(axes[:,0],axes[:,1])
    gaps=(values[:-1]-values[1:])/np.maximum(values[:-1],1e-30)
    return axes,dict(eigenvalues=values.tolist(),relative_eigengaps=gaps.tolist(),
        sign_moments=normalized.tolist(),ambiguous_axes=bool(np.min(gaps)<.05 or np.min(abs(normalized[:2]))<.02))


def transform_organoid(villus,crypts,axes,*,center=None):
    """x_new=(x_old-center)@axes; preserve all physical sizes and relative poses."""
    axes=np.asarray(axes,float);center=villus.origin if center is None else np.asarray(center,float)
    if not np.allclose(axes.T@axes,np.eye(3),atol=1e-9) or np.linalg.det(axes)<0:
        raise ValueError('Proper orthogonal rotation required')
    directions,w,basis=sphere_quadrature(villus.degree)
    values=sphere_basis(directions@axes.T,villus.degree)@villus.coefficients
    coefficients=4*np.pi*(basis.T@(w*values))
    body=replace(villus,coefficients=coefficients,origin=(villus.origin-center)@axes)
    local=[replace(c,frame=replace(c.frame,origin=(c.frame.origin-center)@axes,axes=axes.T@c.frame.axes)) for c in crypts]
    return body,local


def pack_attachment(villus,crypt):
    """Direction, log radial offset from villus, and two pose-axis columns.

    The radial offset preserves the observed crypt origin exactly; decoding uses
    the generated villus field and therefore needs no true attachment geometry.
    """
    vector=crypt.frame.origin-villus.origin;radius=np.linalg.norm(vector)
    if radius<=1e-10:raise ValueError('Crypt origin coincides with villus origin')
    direction=vector/radius
    host=np.linalg.norm(reconstruct_villus(villus,direction[None])[0]-villus.origin)
    return np.r_[direction,np.log(radius/host),crypt.frame.axes[:,0],crypt.frame.axes[:,1]]


def unpack_attachment(villus,crypt,values):
    values=np.asarray(values,float)
    if values.shape!=(10,) or not np.isfinite(values).all():raise ValueError('Finite attachment vector required')
    length=np.linalg.norm(values[:3]);x=values[4:7];y=values[7:10]
    if min(length,np.linalg.norm(x))<1e-8 or abs(values[3])>10:raise ValueError('Degenerate attachment')
    direction=values[:3]/length;x=x/np.linalg.norm(x);y=y-(x@y)*x
    if np.linalg.norm(y)<1e-8:raise ValueError('Degenerate attachment rotation')
    y/=np.linalg.norm(y);axes=np.column_stack([x,y,np.cross(x,y)])
    host=reconstruct_villus(villus,direction[None])[0]-villus.origin
    origin=villus.origin+np.exp(values[3])*host
    return replace(crypt,frame=RadialFrame(origin,axes,crypt.frame.scale))
