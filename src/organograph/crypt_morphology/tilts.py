"""Physical opening tilts that preserve the original, possibly nonplanar rim."""
from dataclasses import dataclass
import numpy as np

from .boundaries import clip_level_set
from .patches import surface_moments


@dataclass(frozen=True)
class OpeningFrame:
    center: np.ndarray
    normal: np.ndarray
    u: np.ndarray
    v: np.ndarray
    plane_rms: float


def opening_frame(patch):
    """Fit a plane to the rim with exact arclength moments, without a tip/axis.

    The normal points away from the surface centroid. The first projected rim
    vertex anchors an arbitrary in-plane direction; all requested directions
    are sampled symmetrically. That direction is not an anatomical landmark.
    """
    a = patch.vertices[patch.boundary]
    b = np.roll(a, -1, axis=0)
    lengths = np.linalg.norm(b-a, axis=1)
    w = lengths/lengths.sum()
    center = np.sum(w[:, None]*(a+b)/2, axis=0)
    x, y = a-center, b-center
    covariance = np.einsum('i,ij,ik->jk', w/3, x, x) + np.einsum('i,ij,ik->jk', w/3, y, y)
    covariance += np.einsum('i,ij,ik->jk', w/6, x, y) + np.einsum('i,ij,ik->jk', w/6, y, x)
    values, vectors = np.linalg.eigh(covariance)
    if values[1] <= 1e-10*max(values[2], 1e-30):
        raise ValueError('Opening is too nearly collinear to define a plane')
    normal = vectors[:, 0]
    away = center-surface_moments(patch.vertices, patch.faces)[1]
    if abs(normal @ away) <= 1e-10*np.sqrt(values[2]):
        raise ValueError('Opening plane has no reliable inward/outward orientation')
    if normal @ away < 0:
        normal = -normal
    projected = x-(x @ normal)[:, None]*normal
    candidates = np.flatnonzero(np.linalg.norm(projected, axis=1) > 1e-8*np.sqrt(values[2]))
    u = projected[candidates[0]]/np.linalg.norm(projected[candidates[0]])
    return OpeningFrame(center, normal, u, np.cross(normal, u), float(np.sqrt(max(values[0], 0))))


def cut_geometric_tilt(family, angle_degrees, direction_degrees=0., *, frame=None, offset=0., return_level=False):
    """Tilt d(x)=0 by d(x)+tan(angle)*(x-center).direction=0 near the rim.

    d is signed edge-graph distance from the ORIGINAL rim. On a straight neck,
    where d is axial distance, this is a rotated cutting plane. On a curved or
    nonplanar neck it carries the original rim residual, so zero tilt recovers
    the original cut exactly. Angles describe this field, not a guaranteed angle
    between best-fit planes of arbitrary curved openings. A positive physical
    offset additionally moves the contour outwards: d-offset+tilt=0. Displacements are
    measured and bounded; tilts are rejected instead of clipped/saturated.
    """
    if not np.isfinite([angle_degrees, direction_degrees, offset]).all() or abs(angle_degrees) >= 45:
        raise ValueError('Tilt must be finite and less than 45 degrees')
    frame = opening_frame(family.original) if frame is None else frame
    direction = np.cos(np.deg2rad(direction_degrees))*frame.u + np.sin(np.deg2rad(direction_degrees))*frame.v
    distance = family.signed_distance
    field = np.tan(np.deg2rad(angle_degrees))*((family.vertices-frame.center) @ direction)
    # Local support avoids accidentally cutting other sides of the organoid.
    level = distance-offset
    band = np.abs(distance) <= family.collar_width
    level[band] += field[band]
    protected_core = distance < -family.max_displacement
    far_outside = distance > family.max_displacement
    if np.any(level[protected_core] >= 0) or np.any(level[far_outside] <= 0):
        raise ValueError('Geometric tilt exceeds the permitted displacement band')
    cut = clip_level_set(family.vertices, family.faces, level)
    if np.any(family.forbidden_faces[cut.patch.source_face_ids]):
        raise ValueError('Tilt enters a triangle protected for a neighboring crypt')
    rim_distance = (cut.interpolation @ distance)[cut.patch.boundary]
    maximum = float(np.max(np.abs(rim_distance)))
    if maximum > family.max_displacement*(1+1e-8):
        raise ValueError('Interpolated tilted opening exceeds displacement band')
    measured = opening_frame(cut.patch)
    angle = float(np.degrees(np.arccos(np.clip(frame.normal @ measured.normal, -1, 1))))
    info = dict(kind='geometric_tilt', angle_degrees=float(angle_degrees),
                     direction_degrees=float(direction_degrees), measured_plane_angle_degrees=angle,
                     max_rim_displacement=maximum, original_plane_rms=frame.plane_rms,
                     frame_center=frame.center.tolist(), frame_normal=frame.normal.tolist(),
                     tilt_direction=direction.tolist(), definition='signed_rim_distance_plus_physical_linear_tilt_v1')
    if offset:
        info['offset'] = float(offset)
    return (cut, info, level) if return_level else (cut, info)
