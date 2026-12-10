"""Position-based deviation from section moment ellipses, without virtual closure.

The coordinate is s=0 deep, s=1 opening (opening-normal projected depth).
This measures circumferential non-ellipticity, not axial width oscillation.
"""
from dataclasses import dataclass
from time import perf_counter

import numpy as np
from numpy.polynomial.legendre import leggauss

from .basis import CapBasis
from .datatypes import SurfacePatch
from .radial_representation import directions_from_cap
from .shape_descriptors import SectionTopology, polygon_moments
from .tilts import opening_frame


@dataclass(frozen=True)
class UnevennessConfig:
    rings: int = 24
    sectors: int = 96
    section_steps: int = 9
    minimum_weight_coverage: float = .8
    minimum_sections: int = 5

    def __post_init__(self):
        if self.rings < 8 or self.sectors < 16 or self.section_steps < 5:
            raise ValueError('Insufficient sampling resolution')
        if not 0 < self.minimum_weight_coverage <= 1:
            raise ValueError('Coverage must be in (0, 1]')
        if not 1 <= self.minimum_sections <= self.section_steps:
            raise ValueError('Invalid minimum section count')


_GAUSS_T, _GAUSS_W = leggauss(4)
_GAUSS_T = (_GAUSS_T + 1) / 2
_GAUSS_W = _GAUSS_W / 2


def contour_ellipse_deviation(xy, *, check_simple=True):
    """Return fractional radial RMS relative to the filled-area moment ellipse.

    Semiaxes are 2*sqrt(eigenvalues of the filled polygon covariance). Four-point
    Gaussian quadrature on each straight edge integrates squared deviation with
    arclength weights. Thus vertex density is not a contour weight. Polygonal
    approximations of a perfect ellipse have a small, convergent nonzero score.
    The distance is fractional radial distance, not Euclidean normal distance.
    """
    xy = np.asarray(xy, dtype=float)
    if xy.ndim != 2 or xy.shape[1] != 2 or len(xy) < 3:
        raise ValueError('Expected an ordered two-dimensional polygon')
    moments = polygon_moments(xy, check_simple=check_simple)
    eigenvalues, axes = np.linalg.eigh(moments['covariance'])
    semiaxes = 2 * np.sqrt(eigenvalues)
    edges = np.roll(xy, -1, axis=0) - xy
    lengths = np.linalg.norm(edges, axis=1)
    if np.any(lengths <= 0):
        raise ValueError('Repeated contour vertices')
    samples = xy[:, None] + _GAUSS_T[None, :, None] * edges[:, None]
    local = (samples - moments['center']) @ axes / semiaxes
    residual = np.linalg.norm(local, axis=-1) - 1
    mse = np.sum(lengths[:, None] * _GAUSS_W[None] * residual**2) / lengths.sum()
    return dict(rms=float(np.sqrt(mse)), center=moments['center'], axes=axes,
                semiaxes=semiaxes, perimeter=float(lengths.sum()), area=moments['area'])


def section_ellipse_deviation(section):
    """Measure a valid embedded-mesh section and retain 2D plotting geometry."""
    normal = section['normal']
    axis = np.eye(3)[np.argmin(abs(normal))]
    u = np.cross(normal, axis)
    u /= np.linalg.norm(u)
    w = np.cross(normal, u)
    relative = section['vertices'] - section['center']
    xy = np.column_stack([relative @ u, relative @ w])
    # A single loop cut from an embedded surface is a simple planar polygon.
    fit = contour_ellipse_deviation(xy, check_simple=False)
    phi = np.linspace(0, 2*np.pi, 257)
    ellipse = (np.column_stack([np.cos(phi), np.sin(phi)]) * fit['semiaxes']) @ fit['axes'].T + fit['center']
    return fit, dict(contour=xy, ellipse=ellipse)


def mesh_elliptical_unevenness(vertices, faces, boundary, *, config=None,
                              topology=None, return_contours=False):
    """Measure open membrane sections; report exclusions and weighted coverage.

    Each section has prior weight sin(pi*s)^2 on a uniform s=0.1..0.9 grid.
    Within a section, edges are weighted by physical arclength. Section scores
    are combined as RMS, not an average of RMS values. Failed/open/multiple
    contours are excluded, never closed or replaced by their largest component.
    A finite score requires both configured coverage and section count.
    """
    start = perf_counter()
    config = UnevennessConfig() if config is None else config
    v, f, boundary = np.asarray(vertices, float), np.asarray(faces, int), np.asarray(boundary, int)
    patch = SurfacePatch(v, f, np.arange(len(v)), np.arange(len(f)), boundary, np.array([], int))
    frame = opening_frame(patch)
    inward = -frame.normal
    depth = float(np.max((v - frame.center) @ inward))
    if depth <= 0 or not np.isfinite(depth):
        raise ValueError('No finite inward depth')
    topology = SectionTopology(f) if topology is None else topology
    s_values = np.linspace(.1, .9, config.section_steps)
    weights = np.sin(np.pi * s_values)**2
    rows, contours = [], []
    residual_ms = 0.
    for s, weight in zip(s_values, weights):
        row = dict(s=float(s), weight=float(weight), score=np.nan, status='excluded', reason='')
        try:
            section = topology.section(v, frame.center + inward * ((1-s)*depth), inward, depth)
            if section['closure_fraction'] > 0:
                raise ValueError('Section contains an artificial closure')
            tick = perf_counter()
            fit, contour = section_ellipse_deviation(section)
            residual_ms += (perf_counter() - tick) * 1000
            row.update(score=fit['rms'], status='ok', perimeter=fit['perimeter'])
            if return_contours:
                contours.append(dict(s=float(s), score=fit['rms'], **contour))
        except ValueError as exc:
            row['reason'] = str(exc)
        rows.append(row)
    valid = np.array([r['status'] == 'ok' for r in rows])
    coverage = float(weights[valid].sum() / weights.sum())
    accepted = coverage >= config.minimum_weight_coverage and valid.sum() >= config.minimum_sections
    score = np.nan
    if accepted:
        score = float(np.sqrt(sum(r['weight'] * r['score']**2 for r in rows if r['status'] == 'ok') / weights[valid].sum()))
    metrics = dict(elliptical_unevenness=score, weight_coverage=coverage,
                   n_valid_sections=int(valid.sum()), n_sections=len(rows),
                   status=('complete' if valid.all() else 'partial') if accepted else 'insufficient_coverage',
                   projected_depth=depth, ellipse_residual_ms=residual_ms,
                   measurement_ms=(perf_counter()-start)*1000)
    return metrics, rows, contours


class RadialUnevennessMeasurements:
    """Cache mesh connectivity and body basis for serial radial-fit measurement."""
    def __init__(self, degree=16, opening_order=8, config=None):
        self.config = UnevennessConfig() if config is None else config
        self.degree, self.opening_order = degree, opening_order
        basis = CapBasis.build(degree)
        self.q, self.faces = basis.reference_mesh(self.config.rings, self.config.sectors)
        self.matrix = basis.evaluate(self.q)
        self.boundary = np.arange(len(self.q)-self.config.sectors, len(self.q))
        self.topology = SectionTopology(self.faces)

    def vertices(self, rep):
        if rep.degree != self.degree or len(rep.opening_coefficients) != 2*self.opening_order+1:
            raise ValueError('Representation basis differs from measurement operator')
        return rep.frame.scale * np.exp(self.matrix @ rep.coefficients)[:, None] * directions_from_cap(self.q, rep.opening_coefficients)

    def measure(self, rep, *, return_contours=False):
        start = perf_counter()
        vertices = self.vertices(rep)
        decode_ms = (perf_counter()-start)*1000
        metrics, rows, contours = mesh_elliptical_unevenness(
            vertices, self.faces, self.boundary, config=self.config,
            topology=self.topology, return_contours=return_contours)
        metrics.update(decode_ms=decode_ms, compute_ms=(perf_counter()-start)*1000)
        return metrics, rows, contours
