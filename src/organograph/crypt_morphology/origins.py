"""Mesh-derived radial origins with one serializable rule for an entire cohort.

The body anchor is the exact surface-area centroid, not a detector landmark.
Neither family identities nor other members of a boundary family enter a rule.
Choosing a rule is separate from applying it to a new mesh.
"""
from dataclasses import asdict, dataclass, replace
import numpy as np
from scipy.optimize import minimize
from scipy.spatial import ConvexHull

from .patches import surface_moments
from .radial import _planes, _linprog, radial_overlap_pairs
from .radial_representation import make_radial_frame
from .tilts import opening_frame


@dataclass(frozen=True)
class OriginPolicy:
    name: str = 'rim'
    body_fraction: float = 0.
    kind: str = 'blend'
    clearance: float = .02

    def __post_init__(self):
        if self.kind not in ('blend', 'maximum_clearance'):
            raise ValueError('Unknown origin policy')
        if not np.isfinite(self.body_fraction) or not 0 <= self.body_fraction <= 1:
            raise ValueError('body_fraction must lie in [0, 1]')
        if not np.isfinite(self.clearance) or self.clearance <= 0:
            raise ValueError('clearance must be positive')

    def to_dict(self):
        return asdict(self)


def candidate_policies():
    return [OriginPolicy('rim' if a == 0 else f'body_{a:.2f}', a)
            for a in (0., .1, .25, .5, .75, 1.)] + [
                OriginPolicy('maximum_clearance', kind='maximum_clearance')]


class OriginWorkspace:
    """Reuse geometry across policies, without sharing it across source cuts."""

    def __init__(self, patch, *, clearance=.02):
        self.patch = patch
        self.clearance = clearance
        _, self.center, self.scale = surface_moments(patch.vertices, patch.faces)
        self.vertices = (patch.vertices-self.center)/self.scale
        # Exactly reproduce the previous opening-centred reference policy.
        self.reference = make_radial_frame(patch, clearance=clearance, check_overlaps=False)
        self.opening = opening_frame(replace(patch, vertices=self.vertices))
        self.normals, self.offsets, area = _planes(self.vertices, patch.faces)
        ref_origin = (self.reference.origin-self.center)/self.scale
        self.sign = 1 if area @ (self.offsets-self.normals @ ref_origin) >= 0 else -1
        self.hull = ConvexHull(self.vertices).equations
        self.maximum = None

    def _maximum_clearance(self):
        if self.maximum is None:
            a = np.vstack([np.column_stack([self.sign*self.normals, np.ones(len(self.normals))]),
                           np.column_stack([self.hull[:, :3], np.zeros(len(self.hull))])])
            rhs = np.r_[self.sign*self.offsets, -self.hull[:, 3]]
            result = _linprog([0, 0, 0, -1], A_ub=a, b_ub=rhs, bounds=[(None, None)]*4)
            if not result.success:
                raise ValueError('Maximum-clearance optimization failed: '+result.message)
            point = result.x[:3]
            margin = float(np.min(self.sign*(self.offsets-self.normals @ point)))
            if margin <= 1e-6:
                raise ValueError('No non-marginal origin in the selected face-plane kernel')
            self.maximum = point, margin
        return self.maximum

    def _project(self, target, margin, start):
        a = np.vstack([self.sign*self.normals, self.hull[:, :3]])
        rhs = np.r_[self.sign*self.offsets-margin, -self.hull[:, 3]]
        if np.min(rhs-a @ target) >= -1e-12:
            return target.copy()
        result = minimize(lambda x: .5*np.sum((x-target)**2), start,
            jac=lambda x: x-target, method='SLSQP',
            constraints={'type': 'ineq', 'fun': lambda x: rhs-a @ x, 'jac': lambda x: -a},
            options={'ftol': 1e-11, 'maxiter': 200})
        if not result.success or np.min(rhs-a @ result.x) < -1e-8:
            raise ValueError('Origin projection failed: '+result.message)
        return result.x

    def frame(self, policy, *, check_overlaps=True):
        if policy.clearance != self.clearance:
            raise ValueError('Workspace clearance differs from the policy')
        # Surface centroid is zero in these normalized coordinates.
        target = (1-policy.body_fraction)*self.opening.center
        if policy.kind == 'blend' and policy.body_fraction == 0:
            origin = (self.reference.origin-self.center)/self.scale
        elif policy.kind == 'maximum_clearance':
            best, maximum = self._maximum_clearance()
            # A unique Euclidean projection breaks LP ties equivariantly. The
            # relative 1e-6 relaxation only prevents solver roundoff infeasibility.
            target = np.zeros(3)
            origin = self._project(target, maximum*(1-1e-6), best)
        else:
            margin = np.min(self.sign*(self.offsets-self.normals @ target))
            if margin >= self.clearance:
                origin = target.copy()
            else:
                best, maximum = self._maximum_clearance()
                origin = self._project(target, min(self.clearance, .5*maximum), best)
        if check_overlaps and len(radial_overlap_pairs(self.vertices, self.patch.faces, origin)):
            raise ValueError('Source radial projection overlaps at the selected origin')
        info = dict(origin_policy=policy.to_dict(), origin_method=policy.name,
            min_clearance_relative=float(np.min(self.sign*(self.offsets-self.normals @ origin))),
            origin_adjustment_relative=float(np.linalg.norm(origin-self.opening.center)),
            anchor_projection_relative=float(np.linalg.norm(origin-target)),
            origin_from_surface_center_relative=origin.tolist(), checked_overlaps=check_overlaps)
        return replace(self.reference, origin=origin*self.scale+self.center, diagnostics=info)


def make_policy_frame(patch, policy, *, check_overlaps=True):
    """Apply one frozen policy to a standalone crypt, retaining the rim axes/size."""
    return OriginWorkspace(patch, clearance=policy.clearance).frame(policy, check_overlaps=check_overlaps)
