"""Smooth opening contours on the original membrane, without flattening them.

An area-weighted finite-element screened diffusion smooths the cutting field in
a fixed collar. A scalar level correction preserves each raw cut's surface area.
New rim vertices interpolate source triangles; the source surface is not moved.
"""
from dataclasses import dataclass
import numpy as np
from scipy.optimize import brentq
from scipy.sparse import diags, csr_matrix, vstack
from scipy.sparse.linalg import splu

from .boundaries import clip_level_set
from .patches import triangle_areas, vertex_areas


def resample_loop(points, n=256):
    """Periodic equal-arclength samples, independent of original vertex spacing."""
    points = np.asarray(points, float)
    ends = np.roll(points, -1, axis=0)
    lengths = np.linalg.norm(ends-points, axis=1)
    if len(points) < 3 or np.any(lengths <= 0):
        raise ValueError('A nondegenerate closed polygon is required')
    cumulative = np.r_[0., np.cumsum(lengths)]
    s = np.arange(n)*cumulative[-1]/n
    index = np.minimum(np.searchsorted(cumulative, s, side='right')-1, len(points)-1)
    t = (s-cumulative[index])/lengths[index]
    return points[index]+t[:, None]*(ends[index]-points[index])


def rim_metrics(points, radius=1.):
    """Physical perimeter and high-frequency (>8 cycles) arclength residual."""
    points = np.asarray(points)
    samples = resample_loop(points)
    spectrum = np.fft.rfft(samples, axis=0)
    spectrum[:9] = 0
    residual = np.fft.irfft(spectrum, n=len(samples), axis=0)
    return dict(perimeter=float(np.linalg.norm(np.roll(points, -1, axis=0)-points, axis=1).sum()),
                high_frequency_rms_relative=float(np.sqrt(np.mean(np.sum(residual**2, axis=1)))/radius))


def _distance_to_loop(points, loop):
    a, b = loop, np.roll(loop, -1, axis=0)
    edges = b-a
    relative = points[:, None]-a[None]
    t = np.clip(np.einsum('nkd,kd->nk', relative, edges)/np.sum(edges**2, axis=1), 0, 1)
    return np.sqrt(np.sum((relative-t[..., None]*edges[None])**2, axis=2).min(axis=1))


def clipped_surface_area(level, faces, areas):
    """Exact retained area for a piecewise-linear triangle field, without meshing."""
    d = np.sort(np.asarray(level)[faces], axis=1)
    fractions = np.zeros(len(faces))
    fractions[d[:, 2] <= 0] = 1.
    one = (d[:, 0] < 0) & (d[:, 1] >= 0) & (d[:, 2] > 0)
    fractions[one] = d[one, 0]**2/((d[one, 1]-d[one, 0])*(d[one, 2]-d[one, 0]))
    two = (d[:, 1] < 0) & (d[:, 2] > 0)
    fractions[two] = 1-d[two, 2]**2/((d[two, 2]-d[two, 0])*(d[two, 2]-d[two, 1]))
    return float(areas @ fractions)


@dataclass
class BoundarySmoother:
    family: object
    sigma: float
    max_movement: float
    radius: float

    def __post_init__(self):
        import igl
        if not np.isfinite([self.sigma, self.max_movement, self.radius]).all() or min(self.sigma, self.max_movement, self.radius) <= 0:
            raise ValueError('Smoothing length, movement bound and radius must be positive')
        family = self.family
        if family.max_displacement+self.max_movement >= family.collar_width:
            raise ValueError('Smoothing and augmentation bounds must fit inside the collar')
        # A triangle whose three vertices lie on the rim has a zero field
        # everywhere despite having interior area. Add its barycenter as a
        # genuine interior observation, without changing the source surface.
        flat = np.flatnonzero((family.signed_distance[family.faces] == 0).all(axis=1))
        n = len(family.vertices)
        self.interpolation = vstack([diags(np.ones(n), format='csr'),
            csr_matrix((np.full(3*len(flat), 1/3), (np.repeat(np.arange(len(flat)), 3),
                       family.faces[flat].ravel())), shape=(len(flat), n))], format='csr')
        self.vertices = self.interpolation @ family.vertices
        keep = np.ones(len(family.faces), bool); keep[flat] = False
        centers = n+np.arange(len(flat))
        extra = np.concatenate([np.column_stack([family.faces[flat, j], family.faces[flat, (j+1)%3], centers]) for j in range(3)])
        self.faces = np.vstack([family.faces[keep], extra])
        self.parents = np.r_[np.flatnonzero(keep), np.tile(flat, 3)]
        self.free = np.flatnonzero(np.abs(self.interpolation @ family.signed_distance) < family.collar_width)
        stiffness = -igl.cotmatrix(self.vertices, self.faces).tocsr()
        self.mass = vertex_areas(self.vertices, self.faces)
        self.fixed = np.setdiff1d(np.unique(stiffness[self.free].indices), self.free)
        self.cross = stiffness[self.free][:, self.fixed]
        self.stiffness = stiffness[self.free][:, self.free]
        self.solvers = {}
        self.areas = triangle_areas(self.vertices, self.faces)
        self.protected = np.zeros(len(self.vertices), bool)
        self.protected[np.unique(self.faces[family.forbidden_faces[self.parents]])] = True

    def smooth(self, level, raw_cut, *, return_field=False):
        """Return a bounded cut; optionally return its field on this refined mesh.

        The extra field permits a complementary villus cut using exactly the
        same contour. Existing callers retain their two-value return contract.
        """
        errors = []
        for factor in [1., 2**-.5, .5, 2**-1.5, .25]:
            try:
                cut, info, final = self._smooth(level, raw_cut, factor)
                info.update(strength_factor=factor, previous_attempt_errors=errors)
                return (cut, info, final) if return_field else (cut, info)
            except ValueError as error:
                errors.append(str(error))
        raise ValueError('Smoothing failed at every bounded strength: '+errors[-1])

    def _smooth(self, level, raw_cut, factor):
        family = self.family
        level = np.asarray(level, float)
        if level.shape != (len(family.vertices),):
            raise ValueError('One cutting-field value per parent vertex required')
        level = self.interpolation @ level
        extra = np.arange(len(family.vertices), len(self.vertices))
        zero = extra[level[extra] == 0]
        if len(zero):
            rim = raw_cut.patch.vertices[raw_cut.patch.boundary]
            level[zero] = -_distance_to_loop(self.vertices[zero], rim)
        time = .5*(self.sigma*factor)**2
        if factor not in self.solvers:
            self.solvers[factor] = splu((diags(self.mass[self.free])+time*self.stiffness).tocsc())
        rhs = self.mass[self.free]*level[self.free]-time*(self.cross @ level[self.fixed])
        smooth = level.copy()
        smooth[self.free] = self.solvers[factor].solve(rhs)
        target_area = float(triangle_areas(raw_cut.patch.vertices, raw_cut.patch.faces).sum())
        # Only collar triangles can change their signs within the correction range.
        active = (np.abs(smooth[self.faces]) <= self.max_movement*2).any(axis=1)
        active |= (smooth[self.faces].min(axis=1) < 0) & (smooth[self.faces].max(axis=1) > 0)
        active |= self.protected[self.faces].any(axis=1)
        fixed_area = self.areas[(~active) & (smooth[self.faces].max(axis=1) <= 0)].sum()
        f, areas = self.faces[active], self.areas[active]
        def shifted(shift):
            values = smooth-shift
            # Keep true zero boundary vertices at zero when a neighboring face
            # protects them. Lifting all such vertices creates isolated islands
            # around interior samples of thin boundary triangles.
            lower = np.minimum(np.maximum(level[self.protected], 0.), 1e-5*self.radius)
            values[self.protected] = np.maximum(values[self.protected], lower)
            return values
        def residual(shift):
            return fixed_area+clipped_surface_area(shifted(shift), f, areas)-target_area
        limit = self.max_movement*2
        if residual(-limit) > 0 or residual(limit) < 0:
            raise ValueError('Area-preserving smoothing correction exceeds its bracket')
        correction = brentq(residual, -limit, limit, xtol=1e-12*self.radius)
        final = shifted(correction)
        total_bound = family.max_displacement+self.max_movement
        original_final = final[:len(family.vertices)]
        if np.any(original_final[family.signed_distance < -total_bound] >= 0) or np.any(original_final[family.signed_distance > total_bound] <= 0):
            raise ValueError('Smoothed opening exceeds the combined displacement band')
        cut = clip_level_set(self.vertices, self.faces, final)
        cut.interpolation = cut.interpolation @ self.interpolation
        cut.patch.source_face_ids = self.parents[cut.patch.source_face_ids]
        cut.patch.source_vertex_ids[cut.patch.source_vertex_ids >= len(family.vertices)] = -1
        rim_distance = (cut.interpolation @ family.signed_distance)[cut.patch.boundary]
        if np.max(np.abs(rim_distance)) > total_bound*(1+1e-8):
            raise ValueError('Interpolated smoothed rim exceeds the combined displacement band')
        if family.forbidden_faces[cut.patch.source_face_ids].any():
            raise ValueError('Smoothed opening enters a triangle protected for a neighboring crypt')
        before = raw_cut.patch.vertices[raw_cut.patch.boundary]
        after = cut.patch.vertices[cut.patch.boundary]
        distances = np.r_[_distance_to_loop(resample_loop(before), after),
                          _distance_to_loop(resample_loop(after), before)]
        if distances.max() > self.max_movement*(1+1e-8):
            raise ValueError('Smoothed rim exceeds its permitted movement from the raw rim')
        old, new = rim_metrics(before, self.radius), rim_metrics(after, self.radius)
        final_area = float(triangle_areas(cut.patch.vertices, cut.patch.faces).sum())
        if abs(final_area/target_area-1) > 1e-7:
            raise ValueError('Smoothed cut did not preserve the requested surface area')
        info = dict(method='area_preserving_screened_surface_diffusion_v1', sigma=self.sigma*factor,
            requested_sigma=self.sigma, refined_zero_field_faces=len(extra),
            protected_vertex_constraints=int(self.protected.sum()),
            max_movement=self.max_movement, level_correction=correction,
            area_relative_change=final_area/target_area-1,
            rim_movement_rms_relative=float(np.sqrt(np.mean(distances**2))/self.radius),
            rim_movement_max_relative=float(distances.max()/self.radius),
            perimeter_ratio=new['perimeter']/old['perimeter'],
            roughness_before=old['high_frequency_rms_relative'], roughness_after=new['high_frequency_rms_relative'])
        return cut, info, final
