"""Smooth a closed surface at a physical scale and compensate local shrinkage."""
from types import SimpleNamespace

import igl
import numpy as np
from scipy.sparse import diags
from scipy.sparse.linalg import splu

from .curvature_mean import vertex_areas_barycentric, vertex_normals


def smooth_surface(vertices, faces, scale_um=1.3, *, return_guide=False):
    """Fair an already sampled closed mesh, retaining vertex and triangle IDs.

    Use a lumped-mass biharmonic low-pass filter with response
    1 / (1 + scale_um**4 * lambda**2) for Laplace eigenvalue lambda.
    Restore the slowly varying normal offset relative to the input. This
    compensates shrinkage on narrow curved structures without forcing an
    exact global volume or area. Zero scale returns the original geometry.

    The optional guide is the uncorrected low-pass result for diagnostics.
    Check containment and nonlocal collisions before using a new lumen.
    """
    v = np.asarray(vertices, float)
    f = np.asarray(faces)
    if (v.ndim!=2 or v.shape[1]!=3 or not np.isfinite(v).all() or
            f.ndim!=2 or f.shape[1]!=3 or not len(f) or f.dtype.kind not in 'iu' or
            f.min()<0 or f.max()>=len(v) or not np.isfinite(scale_um) or scale_um<0):
        raise ValueError('Expected finite XYZ, indexed triangles and a nonnegative scale')
    f = f.astype(np.int64,copy=False)
    mesh = SimpleNamespace(v=v,f=f)
    if (np.any(igl.doublearea(v,f)<=0) or not igl.is_vertex_manifold(f).all() or
            np.any(igl.triangle_triangle_adjacency(f)[0]<0)):
        raise ValueError('Expected a closed manifold without degenerate faces')
    mass = vertex_areas_barycentric(mesh)
    if (mass<=0).any():
        raise ValueError('Mesh contains unused vertices')
    if scale_um==0:
        return (v.copy(),v.copy()) if return_guide else v.copy()
    # Taking the real part avoids forming a squared, poorly conditioned operator.
    system = diags(mass)-1j*scale_um**2*igl.cotmatrix(v,f)
    solve = splu(system.tocsc(),permc_spec='MMD_AT_PLUS_A').solve
    center = v.mean(0)
    guide = solve(mass[:,None]*(v-center)).real+center
    n = vertex_normals(SimpleNamespace(v=guide,f=f),outward=False)
    offset = np.einsum('ij,ij->i',v-guide,n)
    smooth = guide+solve(mass*offset).real[:,None]*n
    if not np.isfinite(smooth).all() or projected_area_ratio(v,smooth,f).min()<=0:
        raise ValueError('Smoothing folded a triangle. Reduce the scale.')
    return (smooth,guide) if return_guide else smooth


def projected_area_ratio(original, moved, faces):
    """Area along the old face normal, relative to the original area."""
    def cross(x):
        a,b,c = x[faces].transpose(1,0,2)
        return np.cross(b-a,c-a)
    before = cross(original)
    return (cross(moved)*before).sum(1)/(before**2).sum(1)


def patch_areas(vertices, faces, owners, count):
    """Area at fixed face assignments. Keep unknown coverage separate."""
    from .curvature_mean import face_areas
    owners = np.asarray(owners)
    if owners.shape!=(len(faces),) or owners.dtype.kind not in 'iu' or np.any(owners>=count):
        raise ValueError('Expected a patch index or negative unassigned ID for each face')
    area = face_areas(vertices,faces)
    ok = owners>=0
    return np.bincount(owners[ok],weights=area[ok],minlength=count),area[~ok].sum()

