"""Positive spherical log-radius fits on observed villus surface only."""
from dataclasses import dataclass, field
import json
import numpy as np
from scipy.linalg import solve
from scipy.special import sph_harm_y
from scipy.optimize import minimize
from scipy.spatial import ConvexHull
from organograph.crypt_morphology.patches import surface_moments, triangle_areas
from organograph.crypt_morphology.radial import _planes, find_radial_origin, radial_overlap_pairs


@dataclass
class VillusRepresentation:
    coefficients: np.ndarray  # real orthonormal Y_lm, excluding l=0
    degree: int
    origin: np.ndarray
    log_scale: float  # l=0 absorbed here; no duplicate size coordinate
    diagnostics: dict = field(default_factory=dict)


def sphere_basis(directions, degree, *, constant=False):
    """Real orthonormal harmonics ordered by l, then m=-l..l.

    Negative m: sqrt(2)*Im(Y_l,abs(m)); positive m: sqrt(2)*Re(Y_l,m).
    Coordinates are physical unit directions; no organoid-specific eigenbasis.
    """
    d = np.asarray(directions, float)
    if d.ndim != 2 or d.shape[1] != 3 or not np.isfinite(d).all() or not 0 <= degree <= 32:
        raise ValueError('Finite 3D directions and degree 0..32 required')
    lengths = np.linalg.norm(d, axis=1)
    if (lengths <= 1e-14).any(): raise ValueError('Zero direction')
    d = d/lengths[:, None]; theta = np.arccos(np.clip(d[:, 2], -1, 1)); phi = np.arctan2(d[:, 1], d[:, 0])
    columns = []
    for l in range(0 if constant else 1, degree+1):
        modes = {m: sph_harm_y(l, m, theta, phi) for m in range(l+1)}
        for m in range(-l, l+1):
            columns.append(np.sqrt(2)*modes[-m].imag if m < 0 else modes[0].real if m == 0 else np.sqrt(2)*modes[m].real)
    return np.column_stack(columns) if columns else np.empty((len(d), 0))


def fibonacci_sphere(n=4096):
    i = np.arange(n); z = 1-2*(i+.5)/n; phi = i*np.pi*(3-np.sqrt(5))
    radius = np.sqrt(1-z*z)
    return np.column_stack([radius*np.cos(phi), radius*np.sin(phi), z])


def choose_origin(vertices, faces, *, clearance=.005, check_overlaps=True):
    """Observed-surface centroid, or its nearest strictly feasible hull point.

    A consistent geometric rule, never per-organoid reconstruction-error search.
    No synthetic lid is used to define the origin or its constraints.
    """
    v, f = np.asarray(vertices, float), np.asarray(faces, int)
    _, center, radius = surface_moments(v, f)
    x = (v-center)/radius
    normals, offsets, areas = _planes(x, f)
    sign = 1 if areas @ offsets >= 0 else -1
    origin = np.zeros(3); margin = float(np.min(sign*offsets)); method = 'observed_surface_centroid'
    if margin < clearance:
        feasible, info = find_radial_origin(x, f)
        if info['origin_search'] != 'convex_hull' or info['optimized_margin'] <= 1e-6:
            raise ValueError('No regular radial origin within villus hull: '+str(info))
        sign = info['orientation_sign']; required = min(clearance, .5*info['optimized_margin'])
        hull = ConvexHull(x).equations
        a = np.vstack([sign*normals, hull[:, :3]]); b = np.r_[sign*offsets-required, -hull[:, 3]]
        fit = minimize(lambda p: .5*p@p, feasible, jac=lambda p:p, method='SLSQP',
                       constraints={'type':'ineq', 'fun':lambda p:b-a@p, 'jac':lambda p:-a},
                       options={'ftol':1e-12, 'maxiter':200})
        if not fit.success or np.min(b-a@fit.x) < -1e-8: raise ValueError('Nearest feasible origin failed')
        origin = fit.x; margin = float(np.min(sign*(offsets-normals@origin)))
        method = 'nearest_feasible_to_observed_centroid'
    physical = center+radius*origin
    if check_overlaps and len(radial_overlap_pairs(v, f, physical)):
        raise ValueError('Villus radial projection has overlapping triangles')
    return physical, dict(origin_method=method, origin_displacement_relative=float(np.linalg.norm(origin)),
        min_clearance_relative=margin, source_rms_radius=radius, orientation_sign=int(sign), checked_overlaps=check_overlaps)


def fit_villus(vertices, faces, *, degree=16, regularization=1e-5, origin=None, max_fit_faces=6000, check_overlaps=True):
    """Area-integrated fit; l^2(l+1)^2 penalty extends across unobserved holes.

    Surface quadrature uses three interior samples per selected source triangle.
    Large meshes use deterministic area-stratified quadrature, not vertex density.
    The intercept is physical log scale; the nonconstant basis has zero sphere mean.
    """
    if not np.isfinite(regularization) or regularization <= 0: raise ValueError('Positive regularization required')
    v, f = np.asarray(vertices, float), np.asarray(faces, int)
    if origin is None: origin, audit = choose_origin(v, f)
    else:
        origin = np.asarray(origin, float); audit = {'origin_method':'supplied', 'source_rms_radius':surface_moments(v,f)[2]}
        _,offsets,areas=_planes((v-origin)/audit['source_rms_radius'],f)
        sign=1 if areas@offsets>=0 else -1
        if np.min(sign*offsets)<=1e-9:raise ValueError('Supplied origin is not a regular radial origin')
        if check_overlaps and len(radial_overlap_pairs(v,f,origin)):raise ValueError('Supplied origin has angular overlaps')
    area = triangle_areas(v, f); weights = area/area.sum()
    if len(f) > max_fit_faces:
        ids = np.searchsorted(np.cumsum(weights), (np.arange(max_fit_faces)+.5)/max_fit_faces)
        tri = v[f[ids]]; w = np.full(len(ids), 1/len(ids))
    else: tri = v[f]; w = weights
    quadrature = np.array([[2/3,1/6,1/6],[1/6,2/3,1/6],[1/6,1/6,2/3]])
    points = np.einsum('ij,fjk->fik', quadrature, tri).reshape(-1,3)
    w = np.repeat(w/3, 3); delta = points-origin; radius = np.linalg.norm(delta,axis=1)
    matrix = np.column_stack([np.ones(len(points)), sphere_basis(delta, degree)])
    y = np.log(radius); gram = matrix.T@(w[:,None]*matrix); rhs = matrix.T@(w*y)
    degrees = np.concatenate([np.full(2*l+1,l) for l in range(1,degree+1)])
    penalty = np.r_[0., (degrees*(degrees+1))**2]/(4*np.pi)
    parameters = solve(gram+regularization*np.diag(penalty), rhs, assume_a='pos')
    residual = matrix@parameters-y
    audit.update(regularization=regularization, n_modes=len(parameters), fit_points=len(points),
        observed_log_radius_rms=float(np.sqrt(w@residual**2)),
        regularized_condition=float(np.linalg.cond(gram+regularization*np.diag(penalty))),
        penalty='mean_sphere_squared_Laplacian_log_radius', basis='real_orthonormal_spherical_harmonics_l_then_m',
        completion='unobserved regions inferred by smoothness only; not fitting targets')
    return VillusRepresentation(parameters[1:], int(degree), origin, float(parameters[0]), audit)


def reconstruct_villus(rep, directions):
    d = np.asarray(directions, float); d = d/np.linalg.norm(d,axis=1)[:,None]
    values = rep.log_scale+sphere_basis(d,rep.degree)@rep.coefficients
    if not np.isfinite(values).all() or np.max(np.abs(values))>40: raise ValueError('Log radius outside numerical range')
    return rep.origin+np.exp(values)[:,None]*d


def surface_normals(rep, directions, *, step=1e-5):
    """Outward normals via centered derivatives in regular local sphere charts."""
    d=np.asarray(directions,float);d=d/np.linalg.norm(d,axis=1)[:,None]
    axis=np.eye(3)[np.argmin(abs(d),axis=1)]
    u=np.cross(axis,d);u/=np.linalg.norm(u,axis=1)[:,None];v=np.cross(d,u)
    du=reconstruct_villus(rep,d+step*u)-reconstruct_villus(rep,d-step*u)
    dv=reconstruct_villus(rep,d+step*v)-reconstruct_villus(rep,d-step*v)
    normal=np.cross(du,dv);normal/=np.linalg.norm(normal,axis=1)[:,None]
    normal[np.sum(normal*d,axis=1)<0]*=-1
    return normal


def save_villus(path, rep):
    np.savez_compressed(path, coefficients=rep.coefficients, degree=rep.degree, origin=rep.origin,
                        log_scale=rep.log_scale, metadata_json=json.dumps(dict(schema='positive_radial_villus_v1', **rep.diagnostics)))


def load_villus(path):
    with np.load(path, allow_pickle=False) as z:
        info=json.loads(str(z['metadata_json'].item()))
        if info.pop('schema')!='positive_radial_villus_v1': raise ValueError('Unknown villus schema')
        return VillusRepresentation(z['coefficients'].copy(),int(z['degree']),z['origin'].copy(),float(z['log_scale']),info)
