"""Positive radial reconstruction on a common cap with a separate angular rim.

log(radius / scale) uses CapBasis. log(tan(rim_angle/2)) uses real Fourier modes.
A monotone, positive angular warp maps the reference cap to the fitted opening.
The opening is never capped and XYZ coordinates are not independently fitted.
"""
from dataclasses import dataclass, field, replace
from functools import lru_cache
from pathlib import Path
import json
import numpy as np
from scipy.linalg import solve
from scipy.optimize import minimize, minimize_scalar
from scipy.spatial import ConvexHull
from scipy.special import lpmv

from .basis import CapBasis
from .datatypes import SurfacePatch
from .patches import surface_moments, triangle_areas
from .radial import find_radial_origin, _planes, radial_overlap_pairs
from .tilts import opening_frame


SCHEMA = 'organograph_positive_radial_cap_v1'


@lru_cache(maxsize=16)
def _basis(degree):
    return CapBasis.build(degree)


@dataclass
class RadialFrame:
    origin: np.ndarray
    axes: np.ndarray  # columns x, y, inward opening-plane normal; right handed
    scale: float
    diagnostics: dict = field(default_factory=dict)


@dataclass
class RadialRepresentation:
    coefficients: np.ndarray  # log(radius / scale)
    opening_coefficients: np.ndarray  # log stereographic angular rim radius
    degree: int
    frame: RadialFrame
    diagnostics: dict = field(default_factory=dict)

    @property
    def basis(self):
        return _basis(self.degree)


def make_radial_frame(patch, *, clearance=.02, check_overlaps=True):
    """Opening-derived pose, with the nearest feasible origin if necessary.

    Preferred origin is the arclength rim centroid. A convex quadratic program
    projects it into the source face-plane kernel with clearance <=.02 RMS radii.
    Origin construction is independent for each patch. External, marginal origins
    are excluded from this reconstruction prototype rather than silently used.
    """
    v, f = patch.vertices, patch.faces
    _, center, scale = surface_moments(v, f)
    normalized = (v-center)/scale
    normalized_patch = replace(patch, vertices=normalized)
    opening = opening_frame(normalized_patch)
    n, b, area = _planes(normalized, f)
    origin = opening.center.copy()
    sign = 1 if area @ (b-n @ origin) >= 0 else -1
    margin = float(np.min(sign*(b-n @ origin)))
    method, displacement = 'opening_centroid', 0.
    if margin < clearance:
        best, info = find_radial_origin(normalized, f)
        if info['origin_search'] != 'convex_hull' or info['optimized_margin'] <= 1e-6:
            raise ValueError('No non-marginal radial origin inside the patch convex hull')
        sign = info['orientation_sign']
        requested = min(clearance, .5*info['optimized_margin'])
        hull = ConvexHull(normalized).equations
        a = np.vstack([sign*n, hull[:, :3]])
        rhs = np.r_[sign*b-requested, -hull[:, 3]]
        result = minimize(lambda x: .5*np.sum((x-opening.center)**2), best,
            jac=lambda x: x-opening.center, method='SLSQP',
            constraints={'type': 'ineq', 'fun': lambda x: rhs-a @ x, 'jac': lambda x: -a},
            options={'ftol': 1e-11, 'maxiter': 200})
        if not result.success or np.min(rhs-a @ result.x) < -1e-8:
            raise ValueError('Nearest feasible origin optimization failed: '+result.message)
        origin = result.x
        displacement = float(np.linalg.norm(origin-opening.center))
        method = 'nearest_feasible_to_opening'
        margin = float(np.min(sign*(b-n @ origin)))
    if check_overlaps and len(radial_overlap_pairs(normalized, f, origin)):
        raise ValueError('Source radial projection overlaps at the chosen origin')
    z, x = -opening.normal, opening.u
    axes = np.column_stack([x, np.cross(z, x), z])
    return RadialFrame(origin*scale+center, axes, scale,
        dict(origin_method=method, min_clearance_relative=margin,
             origin_adjustment_relative=displacement, checked_overlaps=check_overlaps))


def validate_frame(patch, frame, *, check_overlaps=True):
    v = (patch.vertices-frame.origin)/frame.scale
    n, b, area = _planes(v, patch.faces)
    sign = 1 if area @ b >= 0 else -1
    if np.min(sign*b) <= 1e-8:
        raise ValueError('Supplied frame is not a regular radial origin for this cut')
    if check_overlaps and len(radial_overlap_pairs(v, patch.faces, np.zeros(3))):
        raise ValueError('Supplied frame produces overlapping ray cones')


def fourier_matrix(phi, order):
    phi = np.asarray(phi, float).ravel()
    columns = [np.ones(len(phi))]
    for m in range(1, order+1):
        columns.extend([np.cos(m*phi), np.sin(m*phi)])
    return np.column_stack(columns)


def _exp(values):
    # Numerical guard, not silent clipping or a biological shape prior.
    if not np.isfinite(values).all() or np.max(np.abs(values)) > 40:
        raise ValueError('Log radius/angular radius exceeds the numerical prototype range')
    return np.exp(values)


def _basis_matrix(basis, theta_phi):
    """Analytic continuation only for observations just beyond the fitted rim.

    The reconstructed domain is ALWAYS the fixed hemisphere. Observed directions
    outside the approximated opening are not clipped into it; their fit residual
    and the actual reconstructed boundary/surface error are reported separately.
    """
    q = np.asarray(theta_phi, float)
    if not np.isfinite(q).all() or np.any(q[:, 0] < 0) or np.any(q[:, 0] > np.pi/2+.2):
        raise ValueError('Opening approximation requires excessive angular extrapolation')
    theta, phi = q.T
    r = np.tan(theta/2)
    values = []
    for kind, m, nu, trig, norm in basis.modes:
        radial = r**m if kind == 'rim' else norm*lpmv(m, nu, np.cos(theta))
        values.append(radial*(np.cos(m*phi) if trig == 'cos' else np.sin(m*phi)))
    return np.column_stack(values)


def directions_from_cap(theta_phi, opening_coefficients):
    """Injective angular warp with a direction-independent derivative at the pole.

    t=tan(theta_ref/2), a=exp(b0), R(phi)=exp(F(phi)b).
    rho=a*t/(1-t+t*a/R). For 0<=t<=1, d(rho)/dt>0 and rho(1)=R.
    Thus arbitrary finite opening coefficients cannot cause angular folds.
    """
    q = np.asarray(theta_phi, float)
    t, phi = np.tan(q[:, 0]/2), q[:, 1]
    if np.any(t < 0) or np.any(t > 1+1e-12):
        raise ValueError('Decode points must lie on the fixed reference hemisphere')
    b = np.asarray(opening_coefficients)
    log_rim = fourier_matrix(phi, (len(b)-1)//2) @ b
    rim, a = _exp(log_rim), float(_exp(b[:1])[0])
    rho = a*t/(1-t+t*a/rim)
    theta = 2*np.arctan(rho)
    return np.column_stack([np.sin(theta)*np.cos(phi), np.sin(theta)*np.sin(phi), np.cos(theta)])


def cap_from_points(points, frame, opening_coefficients):
    p = ((np.asarray(points)-frame.origin) @ frame.axes)/frame.scale
    radii = np.linalg.norm(p, axis=1)
    if np.any(radii <= 1e-12):
        raise ValueError('A surface point coincides with the radial origin')
    phi = np.arctan2(p[:, 1], p[:, 0])
    theta = np.arctan2(np.linalg.norm(p[:, :2], axis=1), p[:, 2])
    rho = np.tan(theta/2)
    b = np.asarray(opening_coefficients)
    rim = _exp(fourier_matrix(phi, (len(b)-1)//2) @ b)
    a = float(_exp(b[:1])[0])
    denominator = a+rho-rho*a/rim
    if np.any(denominator <= 0):
        raise ValueError('Source extends beyond the invertible opening-warp continuation')
    t = rho/denominator
    return np.column_stack([2*np.arctan(t), phi]), radii


def fit_angular_opening(patch, frame, *, order=8, regularization=1e-10):
    rim = patch.vertices[patch.boundary]
    p = (rim-frame.origin) @ frame.axes
    theta = np.arctan2(np.linalg.norm(p[:, :2], axis=1), p[:, 2])
    phi = np.arctan2(p[:, 1], p[:, 0])
    if np.any(theta < 1e-5) or np.any(theta > np.pi-1e-5):
        raise ValueError('Opening approaches an angular pole')
    lengths = np.linalg.norm(np.roll(rim, -1, axis=0)-rim, axis=1)
    weights = (lengths+np.roll(lengths, 1))/2
    weights /= weights.sum()
    matrix = fourier_matrix(phi, order)
    penalty = np.r_[0., np.repeat(np.arange(1, order+1, dtype=float)**4, 2)]
    gram = matrix.T @ (weights[:, None]*matrix)
    coefficients = solve(gram+regularization*np.diag(penalty),
                         matrix.T @ (weights*np.log(np.tan(theta/2))), assume_a='pos')
    predicted = 2*np.arctan(_exp(matrix @ coefficients))
    steps = np.angle(np.exp(1j*(np.roll(phi, -1)-phi)))
    winding = float(steps.sum()/(2*np.pi))
    if abs(abs(winding)-1) > 1e-5:
        raise ValueError('Angular opening does not wind once around the selected inward axis')
    backwards = steps*np.sign(winding) < -1e-10
    return coefficients, dict(opening_order=order,
        opening_angle_rms_degrees=float(np.rad2deg(np.sqrt(weights @ (predicted-theta)**2))),
        opening_angle_max_degrees=float(np.rad2deg(np.max(np.abs(predicted-theta)))),
        opening_azimuth_winding=winding,
        opening_backtrack_arclength_fraction=float(lengths[backwards].sum()/lengths.sum()))


def fit_radial_representation(patch, *, degree=16, opening_order=8, frame=None,
                              regularization=1e-8, check_source=True):
    if frame is None:
        frame = make_radial_frame(patch, check_overlaps=check_source)
    else:
        validate_frame(patch, frame, check_overlaps=check_source)
    opening, info = fit_angular_opening(patch, frame, order=opening_order)
    basis = _basis(degree)
    bary = np.array([[2/3, 1/6, 1/6], [1/6, 2/3, 1/6], [1/6, 1/6, 2/3]])
    points = np.einsum('qa,fad->fqd', bary, patch.vertices[patch.faces]).reshape(-1, 3)
    q, radii = cap_from_points(points, frame, opening)
    matrix = _basis_matrix(basis, q)
    weights = np.repeat(triangle_areas(patch.vertices, patch.faces)/3, 3)
    weights /= weights.sum()
    gram = matrix.T @ (weights[:, None]*matrix)
    rhs = matrix.T @ (weights*np.log(radii))
    eigenvalues = np.linalg.eigvalsh(gram)
    penalty = basis.regularization_weights()**2
    coefficients = solve(gram+regularization*np.diag(penalty), rhs, assume_a='pos')
    fitted = _exp(matrix @ coefficients)
    info.update(frame.diagnostics)
    info.update(degree=degree, regularization=regularization,
                n_radius_coefficients=basis.n_modes, n_opening_coefficients=len(opening),
                data_rank=int(np.count_nonzero(eigenvalues > eigenvalues[-1]*1e-12)),
                gram_condition=float(eigenvalues[-1]/max(eigenvalues[0], 1e-300)),
                training_radial_rms_relative=float(np.sqrt(weights @ (fitted-radii)**2)),
                observations_outside_fitted_opening_fraction=float(weights @ (q[:, 0] > np.pi/2)),
                maximum_reference_angle_degrees=float(np.rad2deg(q[:, 0].max())))
    return RadialRepresentation(coefficients, opening, degree, frame, info)


def reconstruct_radial(representation, theta_phi=None, *, n_rings=32, n_sectors=128,
                       coordinates='source'):
    rep = representation
    basis = rep.basis
    faces = None
    if theta_phi is None:
        theta_phi, faces = basis.reference_mesh(n_rings, n_sectors)
    radii = _exp(basis.evaluate(theta_phi) @ rep.coefficients)
    vertices = directions_from_cap(theta_phi, rep.opening_coefficients)*radii[:, None]
    if coordinates == 'physical':
        vertices *= rep.frame.scale
    elif coordinates == 'source':
        vertices = vertices @ rep.frame.axes.T*rep.frame.scale+rep.frame.origin
    elif coordinates != 'unit_rms':
        raise ValueError('coordinates must be source, physical, or unit_rms')
    return (vertices, faces) if faces is not None else vertices


def predict_at_source_points(rep, points):
    """Radial interpolation residual; this alone does not test opening accuracy."""
    q, radii = cap_from_points(points, rep.frame, rep.opening_coefficients)
    predicted = _exp(_basis_matrix(rep.basis, q) @ rep.coefficients)
    xyz = rep.frame.origin+(np.asarray(points)-rep.frame.origin)*(predicted/radii)[:, None]
    return xyz, q[:, 0] <= np.pi/2


def phase_shift_radial(rep, phase):
    """Reparameterize phi->phi+phase, retaining the SAME physical source surface."""
    b = rep.opening_coefficients.copy()
    for m in range(1, (len(b)-1)//2+1):
        a, d = b[2*m-1:2*m+1].copy()
        co, si = np.cos(m*phase), np.sin(m*phase)
        b[2*m-1:2*m+1] = [co*a+si*d, -si*a+co*d]
    co, si = np.cos(phase), np.sin(phase)
    rotation = np.array([[co, -si, 0], [si, co, 0], [0, 0, 1]])
    frame = replace(rep.frame, axes=rep.frame.axes @ rotation)
    return replace(rep, coefficients=rep.basis.phase_shift(rep.coefficients, phase),
                   opening_coefficients=b, frame=frame)


@lru_cache(maxsize=16)
def _field_grid(degree, n_rings, n_sectors):
    theta = np.arccos((np.arange(n_rings)+.5)/n_rings)
    phi = np.arange(n_sectors)*2*np.pi/n_sectors
    q = np.column_stack([np.repeat(theta, n_sectors), np.tile(phi, n_rings)])
    return theta, phi, _basis(degree).evaluate(q)


def radial_field_distance(reference, variant, *, n_rings=20, n_sectors=128):
    """Compare scalar radius and opening after one fitted azimuthal phase.

    No common origin/frame is imposed on the fitted representations. Phase is
    a nuisance coordinate estimated for this pairwise diagnostic; it is not a
    learned cross-crypt alignment reference. Coefficient Euclidean norms are
    avoided because the common cap dictionary is not orthogonal.
    """
    if reference.degree != variant.degree:
        raise ValueError('Compare representations of the same degree')
    theta, phi, matrix = _field_grid(reference.degree, n_rings, n_sectors)
    a = (matrix @ reference.coefficients).reshape(n_rings, n_sectors)
    b = (matrix @ variant.coefficients).reshape(n_rings, n_sectors)
    # Direct Fourier correlation includes both signs and supports sub-grid phase.
    fa, fb = np.fft.fft(a, axis=1)/n_sectors, np.fft.fft(b, axis=1)/n_sectors
    cross = np.mean(np.conj(fa)*fb, axis=0)
    frequencies = np.fft.fftfreq(n_sectors)*n_sectors
    objective = lambda angle: -float(np.real(cross @ np.exp(1j*frequencies*angle)))
    coarse = np.arange(n_sectors)*2*np.pi/n_sectors
    best = coarse[np.argmin([objective(angle) for angle in coarse])]
    step = 2*np.pi/n_sectors
    phase = float(minimize_scalar(objective, bounds=(best-step, best+step), method='bounded').x)
    aligned = phase_shift_radial(variant, phase)
    shifted = (matrix @ aligned.coefficients).reshape(n_rings, n_sectors)
    core = np.tan(theta/2) <= .7
    delta = shifted-a
    log_size = np.log(variant.frame.scale/reference.frame.scale)
    openings = fourier_matrix(phi, (len(reference.opening_coefficients)-1)//2)
    opening_delta = openings @ (aligned.opening_coefficients-reference.opening_coefficients)
    return dict(phase_radians=phase, log_radius_rms=float(np.sqrt(np.mean(delta**2))),
        core_log_radius_rms=float(np.sqrt(np.mean(delta[core]**2))),
        unaligned_log_radius_rms=float(np.sqrt(np.mean((b-a)**2))),
        physical_log_radius_rms=float(np.sqrt(np.mean((delta+log_size)**2))),
        core_physical_log_radius_rms=float(np.sqrt(np.mean((delta[core]+log_size)**2))),
        log_size_change=float(log_size), opening_log_stereo_rms=float(np.sqrt(np.mean(opening_delta**2))),
        phase_signal_rms=float(np.sqrt(np.mean((a-a.mean(axis=1)[:, None])**2))))


def save_radial_representation(path, rep):
    metadata = dict(schema=SCHEMA, degree=rep.degree, basis=rep.basis.to_dict(),
                    diagnostics=rep.diagnostics, frame_diagnostics=rep.frame.diagnostics)
    with open(path, 'wb') as handle:
        np.savez_compressed(handle, coefficients=rep.coefficients,
            opening_coefficients=rep.opening_coefficients, origin=rep.frame.origin,
            axes=rep.frame.axes, scale=rep.frame.scale, metadata_json=json.dumps(metadata))


def load_radial_representation(path):
    with np.load(Path(path), allow_pickle=False) as z:
        meta = json.loads(str(z['metadata_json'].item()))
        if meta['schema'] != SCHEMA:
            raise ValueError('Unknown radial representation schema')
        frame = RadialFrame(z['origin'].copy(), z['axes'].copy(), float(z['scale']), meta['frame_diagnostics'])
        rep = RadialRepresentation(z['coefficients'].copy(), z['opening_coefficients'].copy(),
                                   meta['degree'], frame, meta['diagnostics'])
    if rep.basis.to_dict() != meta['basis']:
        raise ValueError('Serialized basis does not match the reconstruction basis')
    return rep
